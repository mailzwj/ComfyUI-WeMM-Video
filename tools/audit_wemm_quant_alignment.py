#!/usr/bin/env python3
"""List the 2-D Linear weights of a WeMM safetensors that ComfyUI's NVFP4
layout cannot represent safely.

ComfyUI pads NVFP4 weight/scale storage to a multiple of 16 but leaves the
bias at its original width, and the GEMM wants N/K aligned.  Any Linear whose
out_features or in_features is not a multiple of 16 therefore has to stay
bf16 (Q-Former hidden is 4104 upstream).

    python tools/audit_wemm_quant_alignment.py models/LLM/WeMM-Video/*.safetensors
"""

import json
import struct
import sys

NON_LINEAR_2D = {
    "model.language_model.embed_tokens.weight",
    "lm_head.weight",
    "model.audio.embed_positions.weight",
    "model.visual.pos_embed.weight",
}


def read_header(path):
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(header_len))


def audit(path):
    header = read_header(path)
    header.pop("__metadata__", None)
    bad = []
    for name, info in header.items():
        if not name.endswith(".weight") or len(info["shape"]) != 2 or name in NON_LINEAR_2D:
            continue
        n, k = info["shape"]
        if n % 16 or k % 16:
            bad.append((name, n, k, info["dtype"]))
    bad.sort()
    print(f"== {path}")
    print(f"   2-D Linear weights needing bf16 for NVFP4: {len(bad)}")
    for name, n, k, dtype in bad:
        print(f"   {name:<78} {dtype:<6} out={n:<6} in={k:<6}")
    return bad


def main(paths):
    results = {}
    for path in paths:
        results[path] = audit(path)
    if len(paths) > 1:
        names = [{(n, s) for n, _, s, _ in rows} for rows in results.values()]
        same = all(rows == names[0] for rows in names)
        print(f"\nall files expose the same (module, out_features) set: {same}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
