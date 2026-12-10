"""End-to-end check: load a real WeMM checkpoint and generate, exactly as WemmVideoGenerate does.

Run from the custom node directory with the ComfyUI interpreter:

    python tests/e2e_generate_check.py [--model PATH] [--max-length N]

This exercises the ModelState path that ComfyUI 0.4.8 requires, so it fails with
"AttributeError: 'NoneType' object has no attribute 'load'" before the fix.
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = ROOT.parents[1]
sys.path.insert(0, str(COMFY_ROOT))

PACKAGE_NAME = "wemm_e2e_package"
spec = importlib.util.spec_from_file_location(
    PACKAGE_NAME, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
)
package = importlib.util.module_from_spec(spec)
sys.modules[PACKAGE_NAME] = package
spec.loader.exec_module(package)

import importlib  # noqa: E402

wemm_te = importlib.import_module(f"{PACKAGE_NAME}.wemm_te")

DEFAULT_MODELS = [
    Path(r"E:\Workspace\ComfyUI\models\LLM\WeMM-Video\WeMM-Video-4B-bf16.safetensors"),
    Path(r"D:\Workspace\ComfyUI\models\LLM\WeMM-Video\WeMM-Video-4B-bf16.safetensors"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-length", type=int, default=32)
    parser.add_argument("--prompt", default="Describe this image in one sentence.")
    parser.add_argument("--with-image", action="store_true")
    args = parser.parse_args()

    model = Path(args.model) if args.model else next((p for p in DEFAULT_MODELS if p.exists()), None)
    if model is None or not model.exists():
        print("SKIP: no WeMM checkpoint found")
        return 2

    print(f"Loading {model} ...")
    clip = wemm_te.load_wemm_clip(str(model))
    print("Loaded. Building tokens ...")

    images = None
    if args.with_image:
        # A synthetic image still drives the vision tower path (vision_start/pad/vision_end + MRoPE).
        images = [torch.rand(1, 256, 256, 3)]
        print("Including one 256x256 image input.")

    tokens = clip.tokenize(args.prompt, images=images)
    print("Generating (this exercises ModelState / KV cache setup) ...")

    generated = clip.generate(
        tokens,
        do_sample=False,
        max_length=args.max_length,
        temperature=1.0,
        top_k=20,
        top_p=0.95,
        min_p=0.0,
        repetition_penalty=1.0,
        presence_penalty=1.5,
        seed=0,
    )

    print(f"PASS: generated {len(generated)} token ids: {generated}")
    print("Decoded:", clip.decode(generated))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
