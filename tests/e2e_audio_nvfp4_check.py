"""Load a real WeMM checkpoint through the node loader and exercise the audio tower.

    python tests/e2e_audio_nvfp4_check.py --model <path> [--restored 21]

Checks that no audio-tower Linear is left in a quantization format NVFP4 cannot
execute, then runs one Q-Former forward on CPU to prove the bf16 path works
(this is the computation that raised ``Bias must be size 4112`` on ComfyUI 0.46).
"""

import argparse
import importlib.util
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY_ROOT = os.path.dirname(os.path.dirname(ROOT))
sys.path.insert(0, COMFY_ROOT)

PACKAGE_NAME = "wemm_e2e_audio_package"
spec = importlib.util.spec_from_file_location(
    PACKAGE_NAME, os.path.join(ROOT, "__init__.py"), submodule_search_locations=[ROOT])
package = importlib.util.module_from_spec(spec)
sys.modules[PACKAGE_NAME] = package
spec.loader.exec_module(package)

import importlib  # noqa: E402

wemm_te = importlib.import_module(f"{PACKAGE_NAME}.wemm_te")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--restored", type=int, default=21,
                        help="expected number of dequantized audio Linears")
    args = parser.parse_args()

    clip = wemm_te.load_wemm_clip(args.model)
    audio = clip.cond_stage_model.wemm.transformer.audio

    quantized = []
    for name, module in audio.named_modules():
        if getattr(module, "quant_format", None) is None:
            continue
        quantized.append(name)
        out_features, in_features = module.weight.shape
        if out_features % 16 or in_features % 16:
            raise SystemExit(f"FAIL: {name or '<root>'} still unaligned ({out_features}x{in_features})")

    restored = getattr(clip, "audio_quant_restored", [])
    print(f"audio tower: {len(quantized)} layers still quantized (all 16-aligned), "
          f"{len(restored)} layers dequantized by the plugin fallback")

    if len(restored) != args.restored:
        raise SystemExit(f"FAIL: expected {args.restored} fallback dequantizations, got {len(restored)}")

    qformer = audio.qformer
    dim = audio.q_tokens.shape[-1]
    device = audio.q_tokens.device
    qformer = qformer.to(device)
    query = audio.q_tokens.detach().to(device=device, dtype=torch.bfloat16)
    encoder = torch.randn(1, 5, 1280, dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        out = qformer(query, encoder)
    print(f"qformer forward: {tuple(out.shape)} (expected (1, 1, {dim}))")
    if tuple(out.shape) != (1, 1, dim):
        raise SystemExit("FAIL: unexpected qformer output shape")
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
