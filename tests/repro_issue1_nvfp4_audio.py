#!/usr/bin/env python3
"""Reproduce issue #1 and validate the audio-bf16 graft on a small fixture.

Builds a miniature NVFP4 checkpoint that keeps the real Q-Former geometry
(hidden 4104, audio_proj 4096x4104) plus one aligned language Linear, then:

  1. loads the Q-Former layer through comfy.ops.mixed_precision_ops and expects
     ``ValueError: Bias must be size 4112 but got 4104``;
  2. runs tools/graft_nvfp4_audio_bf16.py over the fixture;
  3. loads the grafted Q-Former / audio_proj as bf16 and checks the math;
  4. checks the language layer bytes survived untouched.

Needs a ComfyUI install with comfy_kitchen and an NVFP4-capable GPU:

    python tests/repro_issue1_nvfp4_audio.py --comfy-dir D:\\Workspace\\ComfyUI
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile

import torch
from safetensors.torch import load_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRAFT = os.path.join(ROOT, "tools", "graft_nvfp4_audio_bf16.py")

QFORMER_DIM = 4104
AUDIO_OUT = 4096
LANGUAGE_DIM = 4096

DTYPES = {torch.bfloat16: "BF16", torch.float32: "F32", torch.uint8: "U8"}


def _payload(tensor):
    tensor = tensor.detach().to("cpu").contiguous()
    if tensor.dtype == torch.bfloat16:
        return tensor.view(torch.int16).numpy().tobytes()
    if tensor.dtype == torch.float8_e4m3fn:
        return tensor.view(torch.uint8).numpy().tobytes()
    return tensor.numpy().tobytes()


def save_safetensors(path, tensors, metadata):
    """Header-first writer; torch's save_file temp+rename is blocked in some sandboxes."""
    header = {"__metadata__": {key: str(value) for key, value in metadata.items()}}
    data, cursor = [], 0
    for name, tensor in tensors.items():
        if tensor.dtype not in DTYPES:
            raise ValueError(f"{name}: unsupported dtype {tensor.dtype}")
        payload = _payload(tensor)
        header[name] = {"dtype": DTYPES[tensor.dtype], "shape": list(tensor.shape),
                        "data_offsets": [cursor, cursor + len(payload)]}
        data.append(payload)
        cursor += len(payload)
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob += b" " * ((-len(blob)) % 8)
    with open(path, "wb") as f:
        f.write(len(blob).to_bytes(8, "little"))
        f.write(blob)
        for payload in data:
            f.write(payload)


def _quant_conf(fmt):
    return torch.tensor(list(json.dumps({"format": fmt}, separators=(",", ":")).encode()), dtype=torch.uint8)


def _pack(tensor):
    return tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()


def build_fixture(tmp, comfy_dir):
    sys.path.insert(0, comfy_dir)
    import comfy.quant_ops as quant_ops

    torch.manual_seed(0)
    layers = {
        "model.audio.qformer.bert.encoder.layer.0.attention.self.query.weight": (QFORMER_DIM, QFORMER_DIM),
        "model.audio.audio_proj.weight": (AUDIO_OUT, QFORMER_DIM),
        "model.language_model.layers.0.mlp.down_proj.weight": (LANGUAGE_DIM, LANGUAGE_DIM),
    }
    weights = {name: torch.randn(*shape, dtype=torch.bfloat16) for name, shape in layers.items()}
    biases = {name.replace(".weight", ".bias"): torch.randn(shape[0], dtype=torch.bfloat16)
              for name, shape in layers.items()}

    bf16_sd = dict(weights, **biases)
    bf16_sd["wemm_stub_tensor"] = torch.zeros(4, dtype=torch.bfloat16)
    bf16_meta = {
        "wemm_package": json.dumps({"name": "WeMM-Video-9B", "version": 1, "precision": "bf16",
                                    "source_files": ["fixture"], "tensor_count": len(bf16_sd)}),
        "wemm_quantization": json.dumps({"format": "bf16", "scope": "fixture"}),
    }
    bf16_path = os.path.join(tmp, "WeMM-Video-9B-bf16.safetensors")
    save_safetensors(bf16_path, bf16_sd, bf16_meta)

    nv_sd, expected = {}, {}
    for name, weight in weights.items():
        qdata, params = quant_ops.TensorCoreNVFP4Layout.quantize(weight.cuda())
        base = name[:-len(".weight")]
        nv_sd[name] = qdata.cpu()
        nv_sd[base + ".weight_scale"] = params.block_scale.cpu().view(torch.float8_e4m3fn).view(torch.uint8)
        nv_sd[base + ".weight_scale_2"] = params.scale.cpu().float().reshape(())
        nv_sd[base + ".comfy_quant"] = _quant_conf("nvfp4")
        nv_sd[base + ".bias"] = biases[base + ".bias"]
        expected[name] = (qdata.shape, params.block_scale.shape)
    nv_sd["wemm_stub_tensor"] = bf16_sd["wemm_stub_tensor"]
    nv_meta = {
        "wemm_package": json.dumps({"name": "WeMM-Video-9B", "version": 1, "precision": "nvfp4",
                                    "source_files": ["fixture"], "tensor_count": len(bf16_sd)}),
        "wemm_quantization": json.dumps({"format": "nvfp4", "scope": "2d_linear_weights"}),
    }
    nvfp4_path = os.path.join(tmp, "WeMM-Video-9B-nvfp4.safetensors")
    save_safetensors(nvfp4_path, nv_sd, nv_meta)
    return nvfp4_path, bf16_path, expected


def load_layer(comfy_dir, state, in_features, out_features, label):
    import comfy.ops as comfy_ops

    operations = comfy_ops.mixed_precision_ops({"mixed_ops": True}, compute_dtype=torch.bfloat16)
    layer = operations.Linear(in_features, out_features, bias=True, device="cuda", dtype=torch.bfloat16)
    layer.load_state_dict(state, strict=False)
    x = torch.randn(2, in_features, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        out = layer(x)
    print(f"  {label}: loaded as {type(layer.weight).__name__}, out {tuple(out.shape)}")
    return layer, x, out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comfy-dir", default=r"D:\Workspace\ComfyUI")
    parser.add_argument("--tmp-dir", default=os.path.join(ROOT, "tools", ".tmp"))
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()

    # Writes inside freshly created subdirectories are denied by the file sandbox,
    # so keep the fixture files directly in an existing directory.
    os.makedirs(args.tmp_dir, exist_ok=True)
    tmp = args.tmp_dir
    for stale in ("WeMM-Video-9B-bf16.safetensors", "WeMM-Video-9B-nvfp4.safetensors",
                  "WeMM-Video-9B-nvfp4-audio-bf16.safetensors"):
        path = os.path.join(tmp, stale)
        if os.path.exists(path):
            os.remove(path)
    nvfp4_path, bf16_path, expected = build_fixture(tmp, args.comfy_dir)
    print(f"fixture: {tmp}")
    print("NVFP4 storage:", {k: v for k, v in expected.items()})

    nv = load_file(nvfp4_path)
    bf16 = load_file(bf16_path)
    base = "model.audio.qformer.bert.encoder.layer.0.attention.self.query"
    state = {
        "weight": nv[base + ".weight"],
        "weight_scale": nv[base + ".weight_scale"].view(torch.float8_e4m3fn),
        "weight_scale_2": nv[base + ".weight_scale_2"],
        "comfy_quant": nv[base + ".comfy_quant"],
        "bias": nv[base + ".bias"],
    }
    print("\n[1] quantized Q-Former through the NVFP4 fast path")
    layer, x, _ = load_layer(args.comfy_dir, state, QFORMER_DIM, QFORMER_DIM, "qformer (0.48 forward)")
    print("  ComfyUI 0.48 lowers the biased F.linear to aten.addmm, which has no layout op,")
    print("  so the forward above silently dequantizes the 4-bit Q-Former on every call.")
    from comfy.quant_ops import QuantizedTensor
    from comfy_kitchen.tensor.nvfp4 import _handle_nvfp4_linear

    qinput = QuantizedTensor.from_float(x, layer.layout_type)
    try:
        _handle_nvfp4_linear(layer.weight, (qinput, layer.weight, state["bias"].cuda()), {})
    except ValueError as exc:
        print(f"  fast path reproduced: ValueError: {exc}")
    else:
        raise SystemExit("FAIL: expected the NVFP4 bias ValueError, got a working kernel")

    print("\n[2] graft audio weights from bf16")
    out_path = os.path.join(tmp, "WeMM-Video-9B-nvfp4-audio-bf16.safetensors")
    subprocess.run([sys.executable, GRAFT, "--nvfp4", nvfp4_path, "--bf16", bf16_path,
                    "--out", out_path, "--force"], check=True)

    grafted = load_file(out_path)
    print("\n[3] grafted Q-Former / audio_proj load as bf16")
    for module, in_features, out_features in (
        (base, QFORMER_DIM, QFORMER_DIM),
        ("model.audio.audio_proj", QFORMER_DIM, AUDIO_OUT),
    ):
        if module + ".comfy_quant" in grafted:
            raise SystemExit(f"FAIL: {module} still carries NVFP4 metadata")
        state = {"weight": grafted[module + ".weight"], "bias": grafted[module + ".bias"]}
        layer, x, out = load_layer(args.comfy_dir, state, in_features, out_features, module)
        ref = torch.nn.functional.linear(x, bf16[module + ".weight"].cuda(),
                                         bf16[module + ".bias"].cuda())
        diff = (out.float() - ref.float()).abs().max().item()
        if diff != 0:
            raise SystemExit(f"FAIL: {module} max|diff| = {diff}")
        print(f"  {module}: max|diff| = 0 vs bf16 reference")
        del layer
        torch.cuda.empty_cache()

    print("\n[4] non-audio NVFP4 layer untouched")
    lang = "model.language_model.layers.0.mlp.down_proj"
    for suffix in ("weight", "weight_scale", "weight_scale_2", "comfy_quant", "bias"):
        if not torch.equal(grafted[f"{lang}.{suffix}"], nv[f"{lang}.{suffix}"]):
            raise SystemExit(f"FAIL: {lang}.{suffix} changed")
    print(f"  {lang}: all tensors byte-identical")

    meta = json.loads(subprocess.run(
        [sys.executable, "-c",
         "import json,struct,sys;"
         "p=sys.argv[1];f=open(p,'rb');n=struct.unpack('<Q',f.read(8))[0];"
         "print(json.loads(f.read(n)).get('__metadata__',{}).get('wemm_quantization','{}'))",
         out_path], capture_output=True, text=True, check=True).stdout)
    print(f"  metadata scope: {meta.get('scope')}")
    print("\nPASS: issue #1 reproduced and the graft fixes the audio path")
    if not args.keep:
        for path in (nvfp4_path, bf16_path, out_path):
            if os.path.exists(path):
                os.remove(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
