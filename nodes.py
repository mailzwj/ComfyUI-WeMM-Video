import folder_paths
from comfy_api.latest import ComfyExtension, io
from typing_extensions import override

from . import wemm_policy
from .wemm_te import load_wemm_clip

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."
VIDEO_TOOLTIP = "Video input; frames are subsampled to the target fps and pairs are fed as one temporal patch."


def _model_files():
    files = [name for name in folder_paths.get_filename_list("LLM") if name.lower().endswith(".safetensors")]
    files.sort(key=lambda name: (0 if "wemm" in name.lower() else 1, name))
    return files


class WemmVideoModelLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        files = _model_files()
        return io.Schema(
            node_id="WemmVideoModelLoader",
            display_name="L7 · WeMM Video Model Loader",
            category="L7/WeMM",
            search_aliases=["wemm", "video understanding"],
            inputs=[
                io.Combo.Input("model_name", options=files if files else [""],
                               tooltip="WeMM-Video checkpoint from models/LLM."),
            ],
            outputs=[
                io.Clip.Output(display_name="clip"),
            ],
        )

    @classmethod
    def execute(cls, model_name) -> io.NodeOutput:
        path = folder_paths.get_full_path("LLM", model_name) if model_name else None
        if path is None:
            raise ValueError("Select a WeMM-Video checkpoint from models/LLM")
        return io.NodeOutput(load_wemm_clip(path))


class WemmVideoGenerate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        sampling_options = [
            io.DynamicCombo.Option(
                key="on",
                inputs=[
                    io.Float.Input("temperature", default=1.0, min=0.01, max=2.0, step=0.01),
                    io.Int.Input("top_k", default=20, min=0, max=1000),
                    io.Float.Input("top_p", default=0.95, min=0.0, max=1.0, step=0.01),
                    io.Float.Input("min_p", default=0.0, min=0.0, max=1.0, step=0.01),
                    io.Float.Input("repetition_penalty", default=1.0, min=0.0, max=5.0, step=0.01),
                    io.Float.Input("presence_penalty", default=1.5, min=0.0, max=5.0, step=0.01),
                    io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff),
                ],
            ),
            io.DynamicCombo.Option(key="off", inputs=[]),
        ]
        return io.Schema(
            node_id="WemmVideoGenerate",
            display_name="L7 · WeMM Video Generate",
            category="L7/WeMM",
            search_aliases=["wemm", "video caption", "video qa"],
            inputs=[
                io.Clip.Input("clip"),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True, default=""),
                io.Autogrow.Input("images", optional=True, template=io.Autogrow.TemplateNames(
                    io.Image.Input("image"), names=[f"image{i}" for i in range(1, 11)], min=0)),
                io.Autogrow.Input("videos", optional=True, template=io.Autogrow.TemplateNames(
                    io.Video.Input("video", tooltip=VIDEO_TOOLTIP), names=[f"video{i}" for i in range(1, 5)], min=0)),
                io.Autogrow.Input("audios", optional=True, template=io.Autogrow.TemplateNames(
                    io.Audio.Input("audio"), names=[f"audio{i}" for i in range(1, 5)], min=0)),
                io.Int.Input("max_length", default=2048, min=1, max=32768),
                io.DynamicCombo.Input("sampling_mode", options=sampling_options, display_name="Sampling Mode"),
                io.Boolean.Input("thinking", default=False),
                io.String.Input("system_prompt", default=DEFAULT_SYSTEM_PROMPT, multiline=True, advanced=True),
                io.Boolean.Input("use_video_audio", default=True, advanced=True,
                                 tooltip="Feed the video's embedded audio track to the model."),
                io.Float.Input("fps", default=wemm_policy.DEFAULT_FPS, min=0.01, max=120.0, step=0.01, advanced=True,
                               tooltip="Video sampling rate in frames per second."),
                io.Int.Input("num_frames", default=0, min=0, max=1024, advanced=True,
                             tooltip="Sampled frame count; 0 derives it from fps and duration."),
                io.Int.Input("min_frames", default=wemm_policy.DEFAULT_MIN_FRAMES, min=2, max=1024, advanced=True),
                io.Int.Input("max_frames", default=wemm_policy.DEFAULT_MAX_FRAMES, min=2, max=1024, advanced=True),
                io.Int.Input("total_pixels", default=wemm_policy.DEFAULT_TOTAL_PIXELS, min=4096, max=0x7fffffff,
                             advanced=True),
                io.Int.Input("min_pixels", default=wemm_policy.DEFAULT_MIN_PIXELS, min=0, max=16777216, advanced=True),
                io.Float.Input("timestamp_interval", default=1.0, min=0.1, max=60.0, step=0.1, advanced=True,
                               tooltip="Seconds between audio timestamp markers."),
            ],
            outputs=[
                io.String.Output(display_name="text"),
                io.String.Output(display_name="reasoning"),
            ],
        )

    @classmethod
    def execute(cls, clip, prompt, max_length, sampling_mode, thinking=False,
                system_prompt=DEFAULT_SYSTEM_PROMPT, use_video_audio=True,
                fps=wemm_policy.DEFAULT_FPS, num_frames=0,
                min_frames=wemm_policy.DEFAULT_MIN_FRAMES, max_frames=wemm_policy.DEFAULT_MAX_FRAMES,
                total_pixels=wemm_policy.DEFAULT_TOTAL_PIXELS, min_pixels=wemm_policy.DEFAULT_MIN_PIXELS,
                timestamp_interval=1.0, images=None, videos=None, audios=None) -> io.NodeOutput:
        images = [batch[i:i + 1] for batch in (images or {}).values() if batch is not None for i in range(batch.shape[0])]
        videos = [video for video in (videos or {}).values() if video is not None]
        audios = [audio for audio in (audios or {}).values() if audio is not None]

        tokens = clip.tokenize(prompt, images=images, videos=videos, audios=audios, thinking=thinking,
                               system_prompt=system_prompt, use_video_audio=use_video_audio, fps=fps,
                               num_frames=num_frames, min_frames=min_frames, max_frames=max_frames,
                               total_pixels=total_pixels, min_pixels=min_pixels,
                               timestamp_interval=timestamp_interval)

        do_sample = sampling_mode.get("sampling_mode") == "on"
        generated_ids = clip.generate(
            tokens,
            do_sample=do_sample,
            max_length=max_length,
            temperature=sampling_mode.get("temperature", 1.0),
            top_k=sampling_mode.get("top_k", 20),
            top_p=sampling_mode.get("top_p", 0.95),
            min_p=sampling_mode.get("min_p", 0.0),
            repetition_penalty=sampling_mode.get("repetition_penalty", 1.0),
            presence_penalty=sampling_mode.get("presence_penalty", 1.5),
            seed=sampling_mode.get("seed", 0),
        )

        generated_text = clip.decode(generated_ids)

        # </think> ends reasoning; without one, reasoning opened by the output or prompt was cut off by max_length
        reasoning, sep, text = generated_text.partition("</think>")
        if not sep and not reasoning.lstrip().startswith("<think>"):
            if isinstance(tokens, dict):
                tokens = next(iter(tokens.values()))
            prompt_ids = [t[0] for t in tokens[-1] if isinstance(t, tuple) and isinstance(t[0], int)]
            if not prompt.rstrip().endswith("<think>") and not clip.decode(prompt_ids[-4:]).rstrip().endswith("<think>"):
                reasoning, text = "", generated_text

        return io.NodeOutput(text.strip(), reasoning.replace("<think>", "", 1).strip())


class WemmVideoExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [WemmVideoModelLoader, WemmVideoGenerate]


async def comfy_entrypoint() -> WemmVideoExtension:
    return WemmVideoExtension()
