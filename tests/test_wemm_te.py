import importlib
import importlib.util
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import torch

ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = ROOT.parents[1]
sys.path.insert(0, str(COMFY_ROOT))

import comfy.ops  # noqa: E402
import comfy.quant_ops  # noqa: E402

PACKAGE_NAME = "custom_nodes_ComfyUI_WeMM_Video_test"
spec = importlib.util.spec_from_file_location(
    PACKAGE_NAME,
    ROOT / "__init__.py",
    submodule_search_locations=[str(ROOT)],
)
package = importlib.util.module_from_spec(spec)
sys.modules[PACKAGE_NAME] = package
spec.loader.exec_module(package)
wemm_te = importlib.import_module(f"{PACKAGE_NAME}.wemm_te")
wemm_audio = importlib.import_module(f"{PACKAGE_NAME}.wemm_audio")


class WemmClipLoadingTests(unittest.TestCase):
    def _load(self, hidden_size, filename, quantization_format=None):
        sd = {
            "model.audio.q_tokens": torch.zeros(1, 1, 4104, dtype=torch.bfloat16),
            "model.language_model.embed_tokens.weight": torch.zeros(32, hidden_size, dtype=torch.bfloat16),
            "model.audio.audio_proj.weight": torch.zeros(hidden_size, 4104, dtype=torch.bfloat16),
        }
        if quantization_format is not None:
            quant_config = {"format": quantization_format}
            if quantization_format == "int8_tensorwise":
                quant_config.update({"convrot": True, "convrot_groupsize": 256})
            encoded = json.dumps(quant_config).encode("utf-8")
            sd["model.language_model.layers.0.linear_attn.in_proj_qkv.comfy_quant"] = torch.tensor(
                list(encoded), dtype=torch.uint8
            )

        def fake_clip(target, state_dict, model_options, parameters):
            transformed = state_dict[0]
            audio = SimpleNamespace(q_tokens=transformed["audio.q_tokens"])
            transformer = SimpleNamespace(audio=audio)
            return SimpleNamespace(cond_stage_model=SimpleNamespace(wemm=SimpleNamespace(transformer=transformer)))

        with patch.object(wemm_te.comfy.utils, "load_torch_file", return_value=sd), patch.object(
            wemm_te.comfy.sd, "CLIP", side_effect=fake_clip
        ) as clip_factory:
            wemm_te.load_wemm_clip(filename)
        return clip_factory.call_args

    def test_4b_bf16_selects_4b_config_and_audio_dimension(self):
        loaded = self._load(2560, "renamed.safetensors")
        config = loaded.kwargs["model_options"]["wemm_model_config"]
        self.assertEqual(config["model_type"], "qwen35_4b")
        self.assertEqual(config["audio_output_size"], 2560)
        self.assertNotIn("quantization_metadata", loaded.kwargs["model_options"])

    def test_4b_quantized_checkpoints_keep_native_quantization_metadata(self):
        formats = {
            "WeMM-Video-4B-int8_convrot.safetensors": "int8_tensorwise",
            "WeMM-Video-4B-nvfp4.safetensors": "nvfp4",
        }
        for filename, quantization_format in formats.items():
            with self.subTest(filename=filename):
                loaded = self._load(2560, filename, quantization_format=quantization_format)
                options = loaded.kwargs["model_options"]
                self.assertEqual(options["quantization_metadata"], {"mixed_ops": True})
                self.assertEqual(options["wemm_model_config"]["model_type"], "qwen35_4b")
                self.assertEqual(options["wemm_model_config"]["audio_output_size"], 2560)

    def test_9b_keeps_existing_default_config(self):
        loaded = self._load(4096, "WeMM-Video-9B-bf16.safetensors")
        self.assertEqual(
            loaded.kwargs["model_options"]["wemm_model_config"],
            {"vocab_size": 32, "stop_tokens": wemm_te.STOP_TOKENS},
        )

    def test_unknown_hidden_size_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported WeMM-Video hidden size 3072"):
            self._load(3072, "WeMM-Video-unknown.safetensors")


class WemmModelConfigTests(unittest.TestCase):
    def _construct(self, config):
        captured = {}

        def fake_qwen_init(self, config_dict, dtype, device, operations):
            torch.nn.Module.__init__(self)
            captured["model_type"] = self.model_type
            captured["config"] = config_dict
            self.dtype = dtype

        operations = object()
        with patch.object(wemm_te.comfy.text_encoders.qwen35.Qwen35, "__init__", fake_qwen_init), patch.object(
            wemm_te, "WemmAudioTower"
        ) as audio_tower:
            model = wemm_te.WemmQwen35(config, torch.bfloat16, "cpu", operations)
        audio_tower.assert_called_once_with(
            dtype=torch.bfloat16,
            device="cpu",
            operations=operations,
            output_dim=config.get("audio_output_size", 4096),
        )
        return model, captured

    def test_4b_config_overrides_model_type_before_qwen_initialization(self):
        model, captured = self._construct({
            "model_type": "qwen35_4b",
            "audio_output_size": 2560,
            "vocab_size": 32,
            "stop_tokens": [248044, 248046],
        })
        self.assertEqual(model.model_type, "qwen35_4b")
        self.assertEqual(captured["model_type"], "qwen35_4b")
        self.assertEqual(captured["config"], {"vocab_size": 32, "stop_tokens": [248044, 248046]})

    def test_empty_config_keeps_9b_defaults(self):
        model, captured = self._construct({})
        self.assertEqual(model.model_type, "qwen35_9b")
        self.assertEqual(captured["model_type"], "qwen35_9b")


class WemmQuantizationLoadingTests(unittest.TestCase):
    def _quant_config(self, config):
        encoded = json.dumps(config).encode("utf-8")
        return torch.tensor(list(encoded), dtype=torch.uint8)

    def test_int8_convrot_weights_load_through_mixed_precision_ops(self):
        operations = comfy.ops.mixed_precision_ops({"mixed_ops": True}, compute_dtype=torch.bfloat16)
        weight = torch.linspace(-1, 1, 16 * 256).reshape(16, 256)
        qdata, params = comfy.quant_ops.TensorWiseINT8Layout.quantize(
            weight,
            convrot=True,
            per_channel=True,
            convrot_groupsize=256,
        )
        state_dict = {
            "weight": qdata,
            "weight_scale": params.scale,
            "comfy_quant": self._quant_config({
                "format": "int8_tensorwise",
                "convrot": True,
                "convrot_groupsize": 256,
            }),
            "bias": torch.zeros(16),
        }
        layer = operations.Linear(256, 16, device="cpu", dtype=torch.bfloat16)

        incompatible = layer.load_state_dict(state_dict, strict=True)

        self.assertEqual(incompatible.missing_keys, [])
        self.assertEqual(incompatible.unexpected_keys, [])
        self.assertIsInstance(layer.weight, comfy.quant_ops.QuantizedTensor)
        self.assertEqual(layer.quant_format, "int8_tensorwise")
        self.assertEqual(layer.weight.shape, (16, 256))
        self.assertEqual(layer.weight.storage_dtype, torch.int8)
        self.assertTrue(layer.weight.params.convrot)
        self.assertEqual(layer.weight.params.convrot_groupsize, 256)
        self.assertTrue(torch.equal(layer.weight._qdata, qdata))
        self.assertTrue(torch.equal(layer.weight.params.scale, params.scale))

    def test_nvfp4_weights_and_both_scales_load_through_mixed_precision_ops(self):
        operations = comfy.ops.mixed_precision_ops({"mixed_ops": True}, compute_dtype=torch.bfloat16)
        weight = torch.linspace(-1, 1, 16 * 32).reshape(16, 32)
        qdata, params = comfy.quant_ops.TensorCoreNVFP4Layout.quantize(weight, scale=torch.tensor(1.0))
        state_dict = {
            "weight": qdata,
            "weight_scale": params.block_scale,
            "weight_scale_2": params.scale,
            "comfy_quant": self._quant_config({"format": "nvfp4"}),
            "bias": torch.zeros(16),
        }
        layer = operations.Linear(32, 16, device="cpu", dtype=torch.bfloat16)

        incompatible = layer.load_state_dict(state_dict, strict=True)

        self.assertEqual(incompatible.missing_keys, [])
        self.assertEqual(incompatible.unexpected_keys, [])
        self.assertIsInstance(layer.weight, comfy.quant_ops.QuantizedTensor)
        self.assertEqual(layer.quant_format, "nvfp4")
        self.assertEqual(layer.weight.shape, (16, 32))
        self.assertEqual(layer.weight.storage_shape, (16, 16))
        self.assertEqual(layer.weight.storage_dtype, torch.uint8)
        self.assertTrue(torch.equal(layer.weight._qdata, qdata))
        self.assertTrue(torch.equal(layer.weight.params.block_scale, params.block_scale))
        self.assertTrue(torch.equal(layer.weight.params.scale, params.scale))


class WemmAudioOutputTests(unittest.TestCase):
    def test_audio_tower_forward_uses_requested_output_dimension(self):
        class ExpandMel(torch.nn.Module):
            def forward(self, mel):
                return mel[:, :1].expand(-1, wemm_audio.AUDIO_DIM, -1)

        class Downsample(torch.nn.Module):
            def forward(self, x):
                return x[..., ::2]

        class IdentityQFormer(torch.nn.Module):
            def forward(self, query_embeds, encoder_hidden_states):
                return query_embeds

        tower = wemm_te.WemmAudioTower(
            dtype=torch.float32,
            device="meta",
            operations=torch.nn,
            output_dim=2560,
        )
        tower.conv1 = ExpandMel()
        tower.conv2 = Downsample()
        tower.embed_positions = torch.nn.Embedding(wemm_audio.AUDIO_POSITIONS, wemm_audio.AUDIO_DIM)
        tower.layers = torch.nn.ModuleList()
        tower.layer_norm = torch.nn.Identity()
        tower.qformer = IdentityQFormer()
        tower.q_tokens = torch.nn.Parameter(torch.zeros(1, 1, wemm_audio.QFORMER_DIM))
        tower.audio_proj = torch.nn.Linear(wemm_audio.QFORMER_DIM, 2560)

        output = tower(torch.zeros(1, 128, wemm_audio.AUDIO_POSITIONS * 2))

        self.assertEqual(output.shape, (1, 300, 2560))

    def test_audio_tower_uses_requested_projection_and_token_dimension(self):
        operations = MagicMock()
        tower = wemm_te.WemmAudioTower(
            dtype=torch.bfloat16,
            device="meta",
            operations=operations,
            output_dim=2560,
        )
        self.assertEqual(
            operations.Linear.call_args_list[-1],
            call(4104, 2560, dtype=torch.bfloat16, device="meta"),
        )
        tower.forward = MagicMock(return_value=torch.zeros(1, 2, 2560))
        clip = wemm_audio.WemmAudioClip(torch.zeros(1, 1, 1), [1])
        tokens = tower.encode(clip, device="cpu", dtype=torch.bfloat16)
        self.assertEqual(tokens.shape, (2, 2560))


class WemmGenerateModelStateTests(unittest.TestCase):
    """Regression: ComfyUI keeps the decode cache in a ModelState, so generate must forward one."""

    def _clip_model(self, model_state):
        clip = object.__new__(wemm_te.WemmClipModel)
        clip.model_state = model_state
        clip.execution_device = "cpu"
        clip.process_tokens = MagicMock(return_value=(torch.zeros(1, 4, 8), None, None, []))
        clip.transformer = MagicMock()
        clip.transformer.generate = MagicMock(return_value=[7, 8])
        return clip

    def _generate(self, clip, tokens=[[(5, 1.0), (6, 1.0)]]):
        with patch.object(
            wemm_te.comfy.text_encoders.qwen_vl,
            "qwen2vl_mrope_position_ids",
            return_value=torch.arange(4).unsqueeze(0),
        ):
            return wemm_te.WemmClipModel.generate(
                clip, tokens, True, 8, 1.0, 20, 0.95, 0.0, 1.0, 42, presence_penalty=1.5,
            )

    def test_supplied_model_state_is_forwarded_to_the_transformer(self):
        state = wemm_te.comfy.model_state.ModelState()
        clip = self._clip_model(state)

        self._generate(clip)

        self.assertIs(clip.transformer.generate.call_args.kwargs["model_state"], state)
        self.assertFalse(clip.transformer.generate.call_args.kwargs["mtp"])

    def test_missing_model_state_is_created_and_registered(self):
        clip = self._clip_model(None)

        with patch.object(wemm_te.comfy.model_management, "register_ephemeral_model") as register:
            self._generate(clip)

        state = clip.transformer.generate.call_args.kwargs["model_state"]
        self.assertIsInstance(state, wemm_te.comfy.model_state.ModelState)
        register.assert_called_once_with(state)

    def test_saved_generation_state_resumes_from_the_pending_token(self):
        state = wemm_te.comfy.model_state.ModelState(metadata={"pending": [99], "position": 40})
        clip = self._clip_model(state)

        self._generate(clip)

        tokens = clip.process_tokens.call_args.args[0]
        self.assertEqual(tokens, [[99, 5, 6]])
        self.assertEqual(clip.transformer.generate.call_args.kwargs["position_ids"][0, 0].item(), 40)

    def test_resume_rejects_more_than_one_sequence(self):
        state = wemm_te.comfy.model_state.ModelState(metadata={"pending": [99], "position": 40})
        clip = self._clip_model(state)

        with self.assertRaises(ValueError):
            self._generate(clip, tokens=[[(5, 1.0)], [(6, 1.0)]])


class WemmGenerateLegacyComfyTests(unittest.TestCase):
    """ComfyUI before 0.48.0 has no ModelState: generate must not reference it at all."""

    def _legacy_clip(self):
        clip = object.__new__(wemm_te.WemmClipModel)
        # Pre-0.48 SDClipModel has no model_state attribute at all.
        self.assertFalse(hasattr(clip, "model_state"))
        clip.execution_device = "cpu"
        clip.process_tokens = MagicMock(return_value=(torch.zeros(1, 4, 8), None, None, []))
        clip.transformer = MagicMock()
        clip.transformer.generate = MagicMock(return_value=[7, 8])
        return clip

    def _generate(self, clip):
        with patch.object(wemm_te.comfy, "model_state", None), patch.object(
            wemm_te.comfy.text_encoders.qwen_vl,
            "qwen2vl_mrope_position_ids",
            return_value=torch.arange(4).unsqueeze(0),
        ):
            return wemm_te.WemmClipModel.generate(
                clip, [[(5, 1.0), (6, 1.0)]], True, 8, 1.0, 20, 0.95, 0.0, 1.0, 42, presence_penalty=1.5,
            )

    def test_legacy_generate_omits_model_state_argument(self):
        clip = self._legacy_clip()

        self._generate(clip)

        kwargs = clip.transformer.generate.call_args.kwargs
        self.assertNotIn("model_state", kwargs)
        self.assertFalse(kwargs["mtp"])

    def test_legacy_generate_does_not_touch_missing_state_apis(self):
        clip = self._legacy_clip()

        with patch.object(wemm_te.comfy.model_management, "register_ephemeral_model", create=True) as register:
            self._generate(clip)

        register.assert_not_called()


if __name__ == "__main__":
    unittest.main()
