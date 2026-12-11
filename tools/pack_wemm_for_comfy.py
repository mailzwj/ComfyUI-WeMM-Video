#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Package WeMM-Video HF shards (or a packaged single file) into ComfyUI checkpoints.

Modes
  merge       stream-merge a directory of HF shards into one bf16 .safetensors
  quantize    write an int8_convrot / nvfp4 checkpoint in ComfyUI quant format
  verify      structural + numeric + ComfyUI-loader checks on produced files
  all         merge + quantize int8_convrot + quantize nvfp4 + verify

Quant layout follows ComfyUI QUANTIZATION.md and the comfy_kitchen layouts:
  int8_convrot  format "int8_tensorwise" + convrot (grouped Hadamard rotation,
                per-row scales); groups that do not divide in_features fall back
                to the largest power-of-4 divisor, capped at 256
  nvfp4         format "nvfp4" (E2M1 packed uint8 + e4m3 block scales in the
                Comfy Kitchen swizzled layout + global fp32 scale)

[patched] Differences from the copy published on ModelScope:

  * ``--src`` may be a directory of HF shards (with model.safetensors.index.json)
    or an already-packaged single .safetensors file.  The single-file path emits
    the same bytes as ``merge`` would, so a packaged bf16 checkpoint is enough
    to re-export the quantized variants; the original HF shards are not needed.
  * NVFP4 skips every Linear whose out_features or in_features is not a multiple
    of 16 (see tools/audit_wemm_quant_alignment.py).  ComfyUI pads the NVFP4
    weight/block scales to 16 but keeps the bias at its original width and
    cuBLASLt rejects those GEMMs, so the WeMM audio Q-Former (hidden 4104) must
    stay bf16.  Upstream WeMM-Video NVFP4 exports leave both media towers in
    bf16 for the same reason.
  * The ComfyUI loader self-check now builds the representative Linear with a
    bias (the published version used bias=False, which hides exactly the
    bias-size mismatch above).

Runs on the conda cu130 env without installing anything; writes only out-dir.
"""
import argparse
import json
import mmap
import os
import sys
from dataclasses import dataclass

sys.dont_write_bytecode = True

import torch
from safetensors import safe_open

ST_ITEMSIZE = {
    "BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I8": 1, "U8": 1,
    "I16": 2, "I32": 4, "I64": 8, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1,
}

# 2-D parameters that are lookup tables, not Linear weights
NON_LINEAR_2D = {
    "model.language_model.embed_tokens.weight",
    "lm_head.weight",
    "model.audio.embed_positions.weight",
    "model.visual.pos_embed.weight",
}

DEFAULT_COMFY_DIR = r"D:\Workspace\ComfyUI"

# [patch] NVFP4 TensorCore GEMM needs both operand dimensions 16-aligned.
NVFP4_ALIGN = 16


def roundup(value, multiple):
    return (value + multiple - 1) // multiple * multiple


def _read_header(path):
    with open(path, "rb") as f:
        header_len = int.from_bytes(f.read(8), "little")
        raw = f.read(header_len)
    header = json.loads(raw)
    metadata = header.pop("__metadata__", {}) or {}
    return header, metadata, 8 + header_len


def _nbytes(dtype, shape):
    count = 1
    for dim in shape:
        count *= dim
    return count * ST_ITEMSIZE[dtype]


def tensor_bytes(t):
    t = t.detach().contiguous().cpu()
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16).numpy().tobytes()
    if t.dtype == torch.float8_e4m3fn:
        return t.view(torch.uint8).numpy().tobytes()
    return t.numpy().tobytes()


def _is_linear_weight(name, shape):
    return name.endswith(".weight") and len(shape) == 2 and name not in NON_LINEAR_2D


def _convrot_group(in_features):
    for group in (256, 64, 16, 4):
        if in_features % group == 0:
            return group
    return None


def nvfp4_representable(shape):
    """[patch] Whether ComfyUI's NVFP4 layout can run this Linear shape."""
    return all(dim % NVFP4_ALIGN == 0 for dim in shape)


@dataclass
class QItem:
    name: str
    base: str
    fmt: str
    group: int | None
    n: int
    k: int
    conf_bytes: bytes


class SafetensorsWriter:
    """Header-first writer: all sizes are known before data, so the header is
    written once and tensors are placed at precomputed offsets."""

    def __init__(self, path, entries, metadata=None):
        header = {}
        if metadata:
            header["__metadata__"] = {k: str(v) for k, v in metadata.items()}
        offsets = {}
        cursor = 0
        for name, dtype, shape in entries:
            # safetensors requires contiguous, gap-free data offsets
            size = _nbytes(dtype, shape)
            offsets[name] = (cursor, cursor + size)
            header[name] = {"dtype": dtype, "shape": list(shape),
                            "data_offsets": [cursor, cursor + size]}
            cursor += size
        blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
        blob += b" " * ((-len(blob)) % 8)
        self.path = path
        self.offsets = offsets
        self.total = cursor
        self.written = set()
        self.f = open(path, "wb")
        self.f.write(len(blob).to_bytes(8, "little"))
        self.f.write(blob)
        self.data_start = 8 + len(blob)

    def put(self, name, data):
        if name in self.written:
            raise RuntimeError(f"duplicate tensor write: {name}")
        begin, end = self.offsets[name]
        if len(data) != end - begin:
            raise RuntimeError(
                f"{name}: wrote {len(data)} bytes, planned {end - begin}")
        self.f.seek(self.data_start + begin)
        self.f.write(data)
        self.written.add(name)

    def close(self):
        if len(self.written) != len(self.offsets):
            missing = sorted(set(self.offsets) - self.written)[:5]
            raise RuntimeError(f"{len(self.offsets) - len(self.written)} tensors unwritten, e.g. {missing}")
        self.f.truncate(self.data_start + self.total)
        self.f.close()


class Source:
    """Weights from either an HF shard directory or a packaged single file."""

    def __init__(self, src):
        self.path = os.path.abspath(src)
        self.is_file = os.path.isfile(self.path)
        self.meta = {}
        self.loc = {}
        self._mm = {}
        self._safe = {}

        if self.is_file:
            header, metadata, data_start = _read_header(self.path)
            self.order = list(header)
            for name, info in header.items():
                begin, end = info["data_offsets"]
                self.loc[name] = (self.path, data_start + begin, data_start + end)
                self.meta[name] = (info["dtype"], tuple(info["shape"]))
            self.source_files = [os.path.basename(self.path)]
            self.config = json.loads(metadata.get("wemm_hf_config") or "{}")
            self.generation = json.loads(metadata.get("wemm_generation_config") or "{}")
            self.chat_template = metadata.get("wemm_chat_template", "")
        else:
            index = json.load(open(os.path.join(self.path, "model.safetensors.index.json"),
                                   encoding="utf-8"))
            self.order = list(index["weight_map"])
            self.source_files = sorted(set(index["weight_map"].values()))
            for shard in self.source_files:
                path = os.path.join(self.path, shard)
                header, _, data_start = _read_header(path)
                for name, info in header.items():
                    begin, end = info["data_offsets"]
                    self.loc[name] = (path, data_start + begin, data_start + end)
                    self.meta[name] = (info["dtype"], tuple(info["shape"]))
            if set(self.order) != set(self.meta):
                raise RuntimeError("index and shard headers disagree")
            self.config, self.generation, self.chat_template = _load_config(self.path)

    def _mmap(self, path):
        if path not in self._mm:
            f = open(path, "rb")
            self._mm[path] = (f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
        return self._mm[path][1]

    def raw(self, name):
        path, begin, end = self.loc[name]
        return self._mmap(path)[begin:end]

    def tensor(self, name):
        path = self.loc[name][0]
        if path not in self._safe:
            self._safe[path] = safe_open(path, framework="pt", device="cpu")
        return self._safe[path].get_tensor(name)

    def has_tensor(self, name):
        return name in self.meta

    def close(self):
        for handle in self._safe.values():
            del handle
        for f, mm in self._mm.values():
            mm.close()
            f.close()


def _load_config(src_dir):
    cfg_path = os.path.join(src_dir, "config.json")
    gen_path = os.path.join(src_dir, "generation_config.json")
    tpl_path = os.path.join(src_dir, "chat_template.jinja")
    config = {}
    generation = {}
    template = ""
    if os.path.exists(cfg_path):
        config = json.load(open(cfg_path, encoding="utf-8"))
    if os.path.exists(gen_path):
        generation = json.load(open(gen_path, encoding="utf-8"))
    if os.path.exists(tpl_path):
        template = open(tpl_path, encoding="utf-8").read()
    return config, generation, template


def base_metadata(src, precision, extra=None):
    meta = {
        "format": "pt",
        "wemm_package": json.dumps({
            "name": "WeMM-Video-9B",
            "version": 1,
            "precision": precision,
            "source_files": src.source_files,
            "tensor_count": len(src.order),
        }),
        "wemm_architecture": "WeMMVideoForConditionalGeneration",
        "wemm_hf_config": json.dumps(src.config, ensure_ascii=True),
        "wemm_generation_config": json.dumps(src.generation, ensure_ascii=True),
        "wemm_chat_template": src.chat_template,
    }
    if extra:
        meta.update({k: v for k, v in extra.items() if v is not None})
    return meta


def build_plan(src, precision):
    entries = []
    items = []
    skipped = []
    for name in src.order:
        st_dtype, shape = src.meta[name]
        if precision == "bf16" or not _is_linear_weight(name, shape):
            entries.append((name, st_dtype, shape))
            continue
        n, k = shape
        if precision == "nvfp4" and not nvfp4_representable(shape):
            # [patch] unaligned N/K cannot run through the NVFP4 kernel; keep bf16
            entries.append((name, st_dtype, shape))
            skipped.append(f"{name} ({n}x{k})")
            continue
        base = name[: -len(".weight")]
        if precision == "int8_convrot":
            group = _convrot_group(k)
            if group is None:
                entries.append((name, st_dtype, shape))
                continue
            conf = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": group}
        else:
            group = None
            conf = {"format": "nvfp4"}
        conf_bytes = json.dumps(conf, separators=(",", ":")).encode("utf-8")
        if precision == "int8_convrot":
            entries.append((name, "I8", (n, k)))
            entries.append((base + ".weight_scale", "F32", (n, 1)))
            entries.append((base + ".comfy_quant", "U8", (len(conf_bytes),)))
        else:
            n_pad, k_pad = roundup(n, 16), roundup(k, 16)
            entries.append((name, "U8", (n_pad, k_pad // 2)))
            entries.append((base + ".weight_scale", "F8_E4M3",
                            (roundup(n, 128), roundup(k_pad // 16, 4))))
            entries.append((base + ".weight_scale_2", "F32", ()))
            entries.append((base + ".comfy_quant", "U8", (len(conf_bytes),)))
        items.append(QItem(name, base, precision, group, n, k, conf_bytes))
    return entries, items, skipped


def quantize_metadata(precision, items, skipped):
    quantized = len(items)
    groups = {}
    for item in items:
        if item.group is not None:
            groups[item.group] = groups.get(item.group, 0) + 1
    note = ("2d_linear_weights (text + vision + audio)"
            if not skipped else
            "2d_linear_weights (text + vision + audio) except 16-unaligned Linears kept in bf16")
    return "wemm_quantization", json.dumps({
        "format": precision,
        "scope": note + "; embeddings, lm_head, norms, biases, conv1d, patch_embed stay bf16",
        "quantized_modules": quantized,
        "int8_convrot_groups": {str(k): v for k, v in sorted(groups.items())},
        "bf16_unaligned_modules": len(skipped),
    })


def cmd_merge(args, src):
    out_path = args.out or os.path.join(args.out_dir, "WeMM-Video-9B-bf16.safetensors")
    entries = [(name, *src.meta[name]) for name in src.order]
    writer = SafetensorsWriter(out_path, entries, base_metadata(src, "bf16"))
    for i, name in enumerate(src.order, 1):
        writer.put(name, src.raw(name))
        if i % 200 == 0:
            print(f"  merge {i}/{len(src.order)}", flush=True)
    writer.close()
    print(f"[merge] wrote {out_path} ({os.path.getsize(out_path) / 2**30:.2f} GiB)", flush=True)
    return out_path


def cmd_quantize(args, src, precision):
    suffix = "int8_convrot" if precision == "int8_convrot" else "nvfp4"
    out_path = os.path.join(args.out_dir, f"WeMM-Video-9B-{suffix}.safetensors")
    entries, items, skipped = build_plan(src, precision)
    key, value = quantize_metadata(precision, items, skipped)
    writer = SafetensorsWriter(out_path, entries, base_metadata(src, suffix, {key: value}))
    by_name = {item.name: item for item in items}

    from comfy_kitchen.tensor import (QuantizedTensor, TensorCoreNVFP4Layout,
                                      TensorWiseINT8Layout)
    layouts = {"nvfp4": TensorCoreNVFP4Layout, "int8_convrot": TensorWiseINT8Layout}

    if skipped:
        print(f"[quantize:{suffix}] keeping {len(skipped)} unaligned Linears in bf16:", flush=True)
        for line in skipped:
            print(f"  {line}", flush=True)

    for i, name in enumerate(src.order, 1):
        item = by_name.get(name)
        if item is None:
            writer.put(name, src.raw(name))
            continue
        weight = src.tensor(name).cuda()
        if precision == "int8_convrot":
            qdata, params = layouts[precision].quantize(
                weight, is_weight=True, per_channel=True, convrot=True,
                convrot_groupsize=item.group)
            writer.put(name, tensor_bytes(qdata))
            writer.put(item.base + ".weight_scale", tensor_bytes(params.scale))
        else:
            qdata, params = layouts[precision].quantize(weight)
            writer.put(name, tensor_bytes(qdata))
            writer.put(item.base + ".weight_scale", tensor_bytes(params.block_scale))
            writer.put(item.base + ".weight_scale_2", tensor_bytes(params.scale))
        writer.put(item.base + ".comfy_quant",
                   tensor_bytes(torch.tensor(list(item.conf_bytes), dtype=torch.uint8)))
        del weight, qdata
        if i % 100 == 0:
            torch.cuda.empty_cache()
            print(f"  quantize {i}/{len(src.order)}", flush=True)
    writer.close()
    print(f"[quantize:{suffix}] {len(items)} modules quantized, {len(skipped)} kept bf16, "
          f"wrote {out_path} ({os.path.getsize(out_path) / 2**30:.2f} GiB)", flush=True)
    return out_path


def verify_file_bytes(src, path):
    header, _, data_start = _read_header(path)
    if set(header) != set(src.order):
        raise RuntimeError(f"tensor set mismatch: {len(header)} vs {len(src.order)}")
    out_file = open(path, "rb")
    out_mm = mmap.mmap(out_file.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        for name in src.order:
            st_dtype, shape = src.meta[name]
            info = header[name]
            if info["dtype"] != st_dtype or tuple(info["shape"]) != shape:
                raise RuntimeError(f"{name}: header {info['dtype']}{tuple(info['shape'])} "
                                   f"!= source {st_dtype}{shape}")
            begin, end = info["data_offsets"]
            if out_mm[data_start + begin:data_start + end] != src.raw(name):
                raise RuntimeError(f"{name}: byte content differs")
    finally:
        out_mm.close()
        out_file.close()
    print(f"[verify] {os.path.basename(path)}: {len(header)} tensors byte-identical", flush=True)


def verify_quantized(src, path):
    from comfy_kitchen.tensor import (QuantizedTensor, TensorCoreNVFP4Layout,
                                      TensorWiseINT8Layout)
    header, meta, data_start = _read_header(path)
    package = json.loads(meta["wemm_package"])
    precision = package["precision"]
    entries, items, skipped = build_plan(src, precision)
    by_name = {item.name: item for item in items}

    expected = {name: (dtype, tuple(shape)) for name, dtype, shape in entries}
    if set(header) != set(expected):
        extra = sorted(set(header) - set(expected))[:5]
        missing = sorted(set(expected) - set(header))[:5]
        raise RuntimeError(f"tensor set mismatch, extra={extra}, missing={missing}")
    for name, (dtype, shape) in expected.items():
        info = header[name]
        if info["dtype"] != dtype or tuple(info["shape"]) != shape:
            raise RuntimeError(f"{name}: header {info['dtype']}{tuple(info['shape'])} "
                               f"!= planned {dtype}{shape}")
    print(f"[verify] {os.path.basename(path)}: structure ok "
          f"({len(header)} tensors, {len(items)} quantized modules, "
          f"{len(skipped)} bf16 unaligned)", flush=True)

    handle = safe_open(path, framework="pt", device="cpu")

    def get(key):
        return handle.get_tensor(key)

    stats = {}
    worst = []
    for item in items:
        q = get(item.name).cuda()
        w = src.tensor(item.name).cuda()
        if precision == "int8_convrot":
            scale = get(item.base + ".weight_scale").cuda()
            params = TensorWiseINT8Layout.Params(
                scale=scale, orig_dtype=torch.bfloat16,
                orig_shape=(item.n, item.k), is_weight=True,
                convrot=True, convrot_groupsize=item.group)
            qt = QuantizedTensor(q, "TensorWiseINT8Layout", params)
        else:
            block = get(item.base + ".weight_scale").view(torch.float8_e4m3fn).cuda()
            ts = get(item.base + ".weight_scale_2").cuda()
            params = TensorCoreNVFP4Layout.Params(
                scale=ts, block_scale=block, orig_dtype=torch.bfloat16,
                orig_shape=(item.n, item.k))
            qt = QuantizedTensor(q, "TensorCoreNVFP4Layout", params)
        dequant = qt.dequantize().float()
        ref = w.float()
        rel = ((dequant - ref).norm() / ref.norm()).item()
        cos = torch.nn.functional.cosine_similarity(
            dequant.flatten(), ref.flatten(), dim=0).item()
        key = precision
        entry = stats.setdefault(key, [0, 0.0, 1.0, 0.0])
        entry[0] += 1
        entry[1] += rel
        entry[2] = min(entry[2], cos)
        entry[3] = max(entry[3], rel)
        worst.append((rel, item.name))
        del q, w, dequant, ref
    torch.cuda.empty_cache()
    count, rel_sum, cos_min, rel_max = stats[precision]
    worst.sort(reverse=True)
    print(f"[verify] {precision}: {count} modules, mean rel err {rel_sum / count:.4%}, "
          f"max {rel_max:.4%}, min cos {cos_min:.6f}", flush=True)
    for rel, name in worst[:3]:
        print(f"           worst: {name} rel={rel:.4%}", flush=True)

    _comfy_loader_test(src, path, precision, items, get)
    del handle


def _comfy_loader_test(src, path, precision, items, get):
    comfy_dir = os.environ.get("COMFY_DIR", DEFAULT_COMFY_DIR)
    if comfy_dir not in sys.path:
        sys.path.insert(0, comfy_dir)
    try:
        import comfy.ops as comfy_ops
    except Exception as exc:  # pragma: no cover - depends on local ComfyUI install
        print(f"[verify] SKIP ComfyUI loader test ({type(exc).__name__}: {exc})", flush=True)
        return

    # one representative module per (format, group, k) combination
    picks, seen = [], set()
    for item in items:
        key = (precision, item.group, item.k)
        if key in seen:
            continue
        seen.add(key)
        picks.append(item)
    picks = picks[:16]

    ops_cls = comfy_ops.mixed_precision_ops(compute_dtype=torch.bfloat16)
    torch.manual_seed(0)
    results = []
    for item in picks:
        has_bias = src.has_tensor(item.base + ".bias")
        # [patch] bias=True: the published check used bias=False and therefore
        # never exercised the bias-width/kernel shape mismatch behind issue #1.
        module = ops_cls.Linear(item.k, item.n, bias=has_bias, device="cuda",
                                dtype=torch.bfloat16)
        sd = {}
        if precision == "int8_convrot":
            sd["weight"] = get(item.name)
            sd["weight_scale"] = get(item.base + ".weight_scale")
        else:
            sd["weight"] = get(item.name)
            sd["weight_scale"] = get(item.base + ".weight_scale").view(torch.float8_e4m3fn)
            sd["weight_scale_2"] = get(item.base + ".weight_scale_2")
        sd["comfy_quant"] = get(item.base + ".comfy_quant")
        if has_bias:
            bias = src.tensor(item.base + ".bias")
            if bias.numel() != item.n:
                raise RuntimeError(f"{item.name}: bias {bias.numel()} != out_features {item.n}")
            sd["bias"] = bias
        module.load_state_dict(sd, strict=False)
        if not isinstance(module.weight, comfy_ops.QuantizedTensor):
            raise RuntimeError(f"{item.name}: loader did not build a QuantizedTensor")
        if module.quant_format != ("nvfp4" if precision == "nvfp4" else "int8_tensorwise"):
            raise RuntimeError(f"{item.name}: quant_format {module.quant_format}")
        if precision == "int8_convrot" and not module.weight._params.convrot:
            raise RuntimeError(f"{item.name}: loader lost convrot flag")

        x = torch.randn(8, item.k, device="cuda", dtype=torch.bfloat16)
        bias = sd["bias"].cuda() if "bias" in sd else None
        if precision == "nvfp4":
            xq = comfy_ops.QuantizedTensor.from_float(x, module.layout_type)
            out = torch.nn.functional.linear(xq, module.weight, bias)
            ref = torch.nn.functional.linear(
                x, src.tensor(item.name).cuda(), bias)
        else:
            out = torch.nn.functional.linear(x, module.weight, bias)
            ref = torch.nn.functional.linear(
                x, src.tensor(item.name).cuda(), bias)
        rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
        results.append(rel)
        del module, sd, x, out, ref
        torch.cuda.empty_cache()
    print(f"[verify] ComfyUI loader+kernel: {len(results)} modules loaded through "
          f"comfy.ops.mixed_precision_ops (bias-aware), linear rel err "
          f"mean {sum(results) / len(results):.3%} max {max(results):.3%}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["merge", "quantize", "verify", "all"])
    parser.add_argument("--src", default=os.path.dirname(os.path.abspath(__file__)),
                        help="HF shard directory or packaged single-file checkpoint")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--out", default=None, help="explicit output path for merge")
    parser.add_argument("--precision", default="all",
                        choices=["bf16", "int8_convrot", "nvfp4", "all"])
    args = parser.parse_args()
    args.out_dir = args.out_dir or os.path.join(args.src if os.path.isdir(args.src)
                                                else os.path.dirname(args.src), "comfy_export")
    os.makedirs(args.out_dir, exist_ok=True)

    if not torch.cuda.is_available():
        raise SystemExit("CUDA device required for comfy_kitchen quantization kernels")

    src = Source(args.src)
    precisions = ["bf16", "int8_convrot", "nvfp4"] if args.precision == "all" else [args.precision]
    print(f"source: {len(src.order)} tensors ({'single file' if src.is_file else 'shard dir'})",
          flush=True)
    try:
        if args.mode in ("merge", "all"):
            cmd_merge(args, src)
        if args.mode in ("quantize", "all"):
            for precision in precisions:
                if precision != "bf16":
                    cmd_quantize(args, src, precision)
        if args.mode in ("verify", "all"):
            for precision in precisions:
                path = (args.out if precision == "bf16" and args.out else
                        os.path.join(args.out_dir, f"WeMM-Video-9B-{precision}.safetensors"))
                if precision == "bf16":
                    verify_file_bytes(src, path)
                else:
                    verify_quantized(src, path)
    finally:
        src.close()


if __name__ == "__main__":
    main()
