#!/usr/bin/env python3
"""Graft bf16 audio weights into an NVFP4 WeMM-Video checkpoint.

The NVFP4 export quantizes every 2-D Linear weight, including the audio
Q-Former.  Its hidden size is 4104 (4096 + 8) upstream, which is not a multiple
of 16: ComfyUI pads the NVFP4 weight/block-scale storage to 4112 but keeps the
bias at 4104, and cuBLASLt cannot run that shape either.  The audio branch then
dies with ``ValueError: Bias must be size 4112 but got 4104``.

This tool rewrites an existing checkpoint in place-preserving fashion:

  * every quantized module under the selected prefixes gets its original bf16
    weight back from the bf16 single-file checkpoint;
  * that module's ``weight_scale`` / ``weight_scale_2`` / ``comfy_quant``
    sidecars are dropped, so ComfyUI's mixed-precision ops load it as a plain
    bf16 Linear;
  * every other tensor is copied byte for byte, so the language/vision/whisper
    NVFP4 layers keep the exact bytes of the published file.

No comfy_kitchen, no CUDA, no original HF shards needed.

    python tools/graft_nvfp4_audio_bf16.py \
        --nvfp4 models/LLM/WeMM-Video/WeMM-Video-9B-nvfp4.safetensors \
        --bf16  models/LLM/WeMM-Video/WeMM-Video-9B-bf16.safetensors \
        --out   models/LLM/WeMM-Video/WeMM-Video-9B-nvfp4-audio-bf16.safetensors

The file grows by roughly 0.6 GiB (0.44B parameters move from 4 to 16 bits).
"""

import argparse
import json
import mmap
import os
import struct
import sys

ST_ITEMSIZE = {
    "BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I8": 1, "U8": 1,
    "I16": 2, "I32": 4, "I64": 8, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1,
}

SIDECAR_SUFFIXES = (
    ".weight_scale",
    ".weight_scale_2",
    ".input_scale",
    ".pre_quant_scale",
    ".comfy_quant",
)

DEFAULT_PREFIXES = ("model.audio.qformer.", "model.audio.audio_proj.")

COPY_CHUNK = 8 << 20


def roundup(value, multiple):
    return (value + multiple - 1) // multiple * multiple


def read_header(path):
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    metadata = header.pop("__metadata__", {}) or {}
    return header, metadata, 8 + header_len


def nbytes(dtype, shape):
    count = 1
    for dim in shape:
        count *= dim
    return count * ST_ITEMSIZE[dtype]


class TensorFile:
    """Read-only mmap view of one safetensors file."""

    def __init__(self, path):
        self.path = path
        self.header, self.metadata, self.data_start = read_header(path)
        self._file = open(path, "rb")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)

    def raw(self, name):
        begin, end = self.header[name]["data_offsets"]
        return self._mm[self.data_start + begin:self.data_start + end]

    def close(self):
        self._mm.close()
        self._file.close()


def _under(base, prefixes):
    """Match a module name against prefixes such as ``model.audio.qformer.``."""
    dotted = base + "."
    return any(dotted.startswith(prefix) for prefix in prefixes)


def plan(nvfp4, bf16, prefixes):
    """Return (entries, replaced, dropped) for the rewritten checkpoint."""
    quantized = sorted(
        name[:-len(".comfy_quant")] for name in nvfp4.header if name.endswith(".comfy_quant")
    )
    selected = [base for base in quantized if _under(base, prefixes)]
    if not selected:
        raise SystemExit(
            "no quantized modules matched {}; this file does not need grafting".format(prefixes)
        )

    replaced, dropped = set(), set()
    for base in selected:
        weight = base + ".weight"
        if weight not in bf16.header:
            raise SystemExit(f"{weight}: missing from the bf16 checkpoint")
        if weight not in nvfp4.header:
            raise SystemExit(f"{weight}: missing from the NVFP4 checkpoint")
        bf16_dtype, bf16_shape = bf16.header[weight]["dtype"], bf16.header[weight]["shape"]
        nv_dtype, nv_shape = nvfp4.header[weight]["dtype"], nvfp4.header[weight]["shape"]
        if bf16_dtype != "BF16" or nv_dtype != "U8" or len(bf16_shape) != 2 or len(nv_shape) != 2:
            raise SystemExit(
                f"{weight}: unexpected dtypes {bf16_dtype}/{nv_dtype} or ranks {bf16_shape}/{nv_shape}"
            )
        out_features, in_features = bf16_shape
        expected = [roundup(out_features, 16), roundup(in_features, 16) // 2]
        if list(nv_shape) != expected:
            raise SystemExit(
                f"{weight}: NVFP4 storage {nv_shape} does not match padded bf16 {expected}; "
                "the two checkpoints are not the same model"
            )
        replaced.add(weight)
        dropped.update(base + suffix for suffix in SIDECAR_SUFFIXES if base + suffix in nvfp4.header)

    entries = []
    for name in nvfp4.header:
        if name in dropped:
            continue
        source = bf16 if name in replaced else nvfp4
        entries.append((name, source, name))
    return entries, sorted(replaced), sorted(dropped)


def updated_metadata(metadata, prefixes, replaced):
    meta = dict(metadata)
    if "wemm_package" in meta:
        package = json.loads(meta["wemm_package"])
        package["audio_quant_excluded"] = list(prefixes)
        package["audio_bf16_modules"] = len(replaced)
        meta["wemm_package"] = json.dumps(package)
    if "wemm_quantization" in meta:
        quant = json.loads(meta["wemm_quantization"])
        quant["scope"] = quant.get("scope", "") + "; audio Q-Former + audio_proj kept in bf16"
        quant["bf16_audio_modules"] = len(replaced)
        meta["wemm_quantization"] = json.dumps(quant)
    return meta


def write(output, entries, metadata):
    header = {}
    if metadata:
        header["__metadata__"] = {key: str(value) for key, value in metadata.items()}
    offsets = {}
    cursor = 0
    for name, source, source_name in entries:
        info = source.header[source_name]
        size = nbytes(info["dtype"], info["shape"])
        offsets[name] = (cursor, cursor + size)
        header[name] = {"dtype": info["dtype"], "shape": list(info["shape"]),
                        "data_offsets": [cursor, cursor + size]}
        cursor += size

    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob += b" " * ((-len(blob)) % 8)
    data_start = 8 + len(blob)

    with open(output, "wb") as out:
        out.write(len(blob).to_bytes(8, "little"))
        out.write(blob)
        for name, source, source_name in entries:
            begin, end = offsets[name]
            out.seek(data_start + begin)
            view = source.raw(source_name)
            if len(view) != end - begin:
                raise RuntimeError(f"{name}: {len(view)} bytes, planned {end - begin}")
            for start in range(0, len(view), COPY_CHUNK):
                out.write(view[start:start + COPY_CHUNK])
        out.truncate(data_start + cursor)
    return data_start, cursor


def verify(output, nvfp4, bf16, entries, data_start):
    header, _, _ = read_header(output)
    expected = {name for name, _, _ in entries}
    if set(header) != expected:
        extra = sorted(set(header) - expected)[:5]
        missing = sorted(expected - set(header))[:5]
        raise RuntimeError(f"tensor set mismatch: extra={extra} missing={missing}")

    out = TensorFile(output)
    try:
        for name, source, source_name in entries:
            want = source.raw(source_name)
            got = out.raw(name)
            if got != want:
                raise RuntimeError(f"{name}: bytes differ from {os.path.basename(source.path)}")
    finally:
        out.close()
    print(f"[verify] {len(entries)} tensors byte-identical to their sources")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--nvfp4", required=True, help="published NVFP4 checkpoint")
    parser.add_argument("--bf16", required=True, help="bf16 single-file checkpoint")
    parser.add_argument("--out", required=True, help="output checkpoint")
    parser.add_argument("--prefix", action="append", default=None,
                        help="quantized module prefix to restore (repeatable)")
    parser.add_argument("--all-audio", action="store_true",
                        help="restore every model.audio.* quantized weight, not just Q-Former/proj")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    parser.add_argument("--no-verify", action="store_true", help="skip the byte comparison pass")
    parser.add_argument("--force", action="store_true", help="overwrite --out if it exists")
    args = parser.parse_args(argv)

    prefixes = tuple(args.prefix) if args.prefix else (
        ("model.audio.",) if args.all_audio else DEFAULT_PREFIXES
    )
    if os.path.exists(args.out) and not args.force and not args.dry_run:
        raise SystemExit(f"{args.out} exists; pass --force to overwrite")

    nvfp4, bf16 = TensorFile(args.nvfp4), TensorFile(args.bf16)
    try:
        entries, replaced, dropped = plan(nvfp4, bf16, prefixes)
        new_bytes = sum(nbytes(s.header[n]["dtype"], s.header[n]["shape"]) for _, s, n in entries)
        old_bytes = os.path.getsize(args.nvfp4)
        print(f"prefixes      : {', '.join(prefixes)}")
        print(f"modules moved to bf16: {len(replaced)}")
        print(f"sidecar keys dropped : {len(dropped)}")
        print(f"size: {old_bytes / 2**30:.2f} GiB -> {(8 + new_bytes) / 2**30:.2f} GiB "
              f"({(new_bytes - (old_bytes - 8)) / 2**20:+.0f} MiB of tensor data)")
        if args.dry_run:
            for name in replaced:
                print(f"  restore {name}")
            return 0

        metadata = updated_metadata(nvfp4.metadata, prefixes, replaced)
        data_start, total = write(args.out, entries, metadata)
        print(f"[write] {args.out}: {len(entries)} tensors, "
              f"{os.path.getsize(args.out) / 2**30:.2f} GiB")
        if not args.no_verify:
            verify(args.out, nvfp4, bf16, entries, data_start)
    finally:
        nvfp4.close()
        bf16.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
