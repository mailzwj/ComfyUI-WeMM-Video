from types import SimpleNamespace
import logging

import torch

import comfy.model_management
import comfy.sd
import comfy.sd1_clip
import comfy.text_encoders.qwen35
import comfy.text_encoders.qwen_vl
import comfy.utils

try:
    import comfy.model_state
except ImportError:  # ComfyUI before 0.48.0 keeps the decode cache without a ModelState
    comfy.model_state = None

from .wemm_audio import QFORMER_OUT, WemmAudioTower
from .wemm_tokenizer import WemmTokenizer

PREFIXES = {
    "model.language_model.": "model.",
    "model.visual.": "visual.",
    "model.audio.": "audio.",
    "lm_head.": "model.lm_head.",
}
STOP_TOKENS = [248044, 248046]


class WemmQwen35(comfy.text_encoders.qwen35.Qwen35):
    model_type = "qwen35_9b"

    def __init__(self, config_dict, dtype, device, operations):
        self.model_type = config_dict.get("model_type", self.model_type)
        audio_output_size = config_dict.get("audio_output_size", QFORMER_OUT)
        qwen_config = {key: value for key, value in config_dict.items() if key not in ("model_type", "audio_output_size")}
        super().__init__(qwen_config, dtype, device, operations)
        self.audio = WemmAudioTower(
            dtype=dtype,
            device=device,
            operations=operations,
            output_dim=audio_output_size,
        )

    def preprocess_embed(self, embed, device):
        if embed["type"] == "audio":
            clip = embed["data"]
            tokens = self.audio.encode(clip, device=device, dtype=self.dtype)
            group = embed["group"]
            start = sum(clip.groups[:group])
            group_tokens = tokens[start:start + clip.groups[group]]
            return group_tokens.view(1, -1, group_tokens.shape[-1]), None
        return super().preprocess_embed(embed, device)


class WemmClipModel(comfy.sd1_clip.SDClipModel):
    def __init__(self, device="cpu", layer="hidden", layer_idx=-2, dtype=None, attention_mask=True, model_options={}):
        super().__init__(device=device, layer=layer, layer_idx=layer_idx, textmodel_json_config={}, dtype=dtype,
                         special_tokens={}, layer_norm_hidden_state=False, model_class=WemmQwen35,
                         enable_attention_masks=attention_mask, return_attention_masks=attention_mask,
                         model_options=model_options)
        self.special_tokens = {"pad": self.transformer.model.config.stop_tokens[0]}

    def generate(self, tokens, do_sample, max_length, temperature, top_k, top_p, min_p, repetition_penalty,
                 seed, presence_penalty=0.0, mtp=True):
        if isinstance(tokens, dict):
            tokens = next(iter(tokens.values()))
        tokens_only = [[t[0] for t in batch] for batch in tokens]
        # ComfyUI 0.48.0 keeps the decode cache in a ModelState, so the base generate path needs one
        # even though WeMM checkpoints have no MTP head. Older versions have neither the state nor
        # the model_state argument, and must keep working unchanged.
        kwargs = {"mtp": False}
        state = getattr(self, "model_state", None)
        if comfy.model_state is not None:
            if state is None:
                state = comfy.model_state.ModelState()
                register = getattr(comfy.model_management, "register_ephemeral_model", None)
                if register is not None:
                    register(state)
            kwargs["model_state"] = state
            metadata = state.metadata
            if "pending" in metadata:
                if len(tokens_only) != 1:
                    raise ValueError("Continuing a saved generation supports one sequence")
                tokens_only[0] = metadata["pending"] + tokens_only[0]
        else:
            metadata = {}
        embeds, _, _, embeds_info = self.process_tokens(tokens_only, self.execution_device)
        position_ids = comfy.text_encoders.qwen_vl.qwen2vl_mrope_position_ids(embeds_info, embeds.shape[1], embeds.device)
        if "pending" in metadata:
            if position_ids is None:
                position_ids = torch.arange(metadata["position"], metadata["position"] + embeds.shape[1],
                                            device=embeds.device).unsqueeze(0)
            else:
                position_ids += metadata["position"]
        return self.transformer.generate(embeds, do_sample, max_length, temperature, top_k, top_p, min_p,
                                         repetition_penalty, seed, presence_penalty=presence_penalty,
                                         position_ids=position_ids, **kwargs)


class WemmTEModel(comfy.sd1_clip.SD1ClipModel):
    def __init__(self, device="cpu", dtype=None, model_options={}):
        super().__init__(device=device, dtype=dtype, name="wemm", clip_model=WemmClipModel, model_options=model_options)


def _restore_audio_quantized(audio):
    """Dequantize audio-tower Linears that NVFP4 cannot execute.

    The Q-Former hidden size is 4104 (4096 + 8) upstream, so ComfyUI's NVFP4
    layout pads the weight/block scales to 4112 while the bias keeps 4104.
    ComfyUI before 0.48 hits ``ValueError: Bias must be size 4112 but got 4104``
    inside the kernel; 0.48 silently dequantizes on every forward instead.
    Both are avoided by keeping those layers in bf16.
    """
    restored = []
    named_modules = getattr(audio, "named_modules", None)
    if named_modules is None:  # test doubles / non-module audio towers
        return restored
    for name, module in named_modules():
        weight = getattr(module, "weight", None)
        if weight is None or getattr(module, "quant_format", None) is None:
            continue
        if not hasattr(weight, "dequantize") or weight.dim() != 2:
            continue
        out_features, in_features = weight.shape
        if out_features % 16 == 0 and in_features % 16 == 0:
            continue
        module.weight = torch.nn.Parameter(weight.dequantize().to(torch.bfloat16), requires_grad=False)
        module.quant_format = None
        module.layout_type = None
        restored.append(name or "<root>")
    if restored:
        logging.warning(
            "WeMM-Video: %d audio-tower Linear layers are 16-unaligned for NVFP4 and were "
            "dequantized to bf16 (+~0.6 GiB). Re-export the checkpoint without the audio "
            "Q-Former to avoid the runtime fallback (see issue #1).", len(restored))
    return restored


def load_wemm_clip(path):
    sd = comfy.utils.load_torch_file(path, safe_load=True)
    if "model.audio.q_tokens" not in sd or "model.language_model.embed_tokens.weight" not in sd:
        raise ValueError("{} is not a WeMM-Video checkpoint".format(path))
    sd = comfy.utils.state_dict_prefix_replace(sd, PREFIXES)

    model_options = {"dtype": torch.bfloat16}
    quant = comfy.utils.detect_layer_quantization(sd, "")
    if quant is not None:
        model_options["quantization_metadata"] = quant
    hidden_size = sd["model.embed_tokens.weight"].shape[1]
    if hidden_size not in (2560, 4096):
        raise ValueError("Unsupported WeMM-Video hidden size {}".format(hidden_size))
    wemm_model_config = {
        "vocab_size": sd["model.embed_tokens.weight"].shape[0],
        "stop_tokens": STOP_TOKENS,
    }
    if hidden_size == 2560:
        audio_output_size = sd["audio.audio_proj.weight"].shape[0]
        if audio_output_size != hidden_size:
            raise ValueError("WeMM-Video-4B audio projection has output size {}, expected {}".format(
                audio_output_size, hidden_size
            ))
        wemm_model_config.update({
            "model_type": "qwen35_4b",
            "audio_output_size": audio_output_size,
        })
    model_options["wemm_model_config"] = wemm_model_config

    target = SimpleNamespace(params={}, clip=WemmTEModel, tokenizer=WemmTokenizer)
    parameters = sum(tensor.numel() for tensor in sd.values() if tensor.dim() > 0)
    clip = comfy.sd.CLIP(target, state_dict=[sd], model_options=model_options, parameters=parameters)

    audio_tokens = clip.cond_stage_model.wemm.transformer.audio.q_tokens.detach().to("cpu")
    if not torch.equal(audio_tokens, sd["audio.q_tokens"]):
        raise RuntimeError("WeMM audio tower weights did not load from {}".format(path))
    restored = _restore_audio_quantized(clip.cond_stage_model.wemm.transformer.audio)
    if restored:
        clip.audio_quant_restored = restored
    return clip
