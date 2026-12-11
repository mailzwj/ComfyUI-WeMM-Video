"""Offline tests for tools/graft_nvfp4_audio_bf16.py and tools/pack_wemm_for_comfy.py.

These do not need CUDA or comfy_kitchen: they exercise the safetensors plan /
rewrite logic with small fixtures.  The real-kernel reproduction lives in
tests/repro_issue1_nvfp4_audio.py.
"""

import importlib.util
import json
import os
import struct
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = os.path.join(ROOT, "tools", ".tmp", "unit")

DTYPES = {"BF16": 2, "F32": 4, "U8": 1, "F8_E4M3": 1}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


pack = load_module("wemm_pack", os.path.join(ROOT, "tools", "pack_wemm_for_comfy.py"))
graft = load_module("wemm_graft", os.path.join(ROOT, "tools", "graft_nvfp4_audio_bf16.py"))


def write_st(path, tensors, metadata=None):
    """tensors: name -> (dtype_str, shape, bytes)"""
    header = {}
    if metadata:
        header["__metadata__"] = {k: str(v) for k, v in metadata.items()}
    offsets = {}
    cursor = 0
    for name, (dtype, shape, payload) in tensors.items():
        size = DTYPES[dtype] * eval("*".join(str(d) for d in shape) or "1")
        if isinstance(shape, tuple) and len(shape) == 0:
            size = DTYPES[dtype]
        if size != len(payload):
            raise ValueError(f"{name}: {len(payload)} bytes, expected {size}")
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [cursor, cursor + size]}
        offsets[name] = (cursor, size)
        cursor += size
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * ((-len(blob)) % 8)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(len(blob).to_bytes(8, "little"))
        f.write(blob)
        for name, (dtype, shape, payload) in tensors.items():
            f.write(payload)
    return path


def read_st(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    meta = header.pop("__metadata__", {})
    with open(path, "rb") as f:
        f.seek(8 + n)
        data = f.read()
    return header, meta, data


def payload(header, data, name):
    begin, end = header[name]["data_offsets"]
    return data[begin:end]


class FakeSource:
    def __init__(self, order, meta):
        self.order = order
        self.meta = meta


class BuildPlanTests(unittest.TestCase):
    def test_nvfp4_skips_unaligned_qformer_and_keeps_aligned_language(self):
        src = FakeSource(
            order=[
                "model.language_model.layers.0.mlp.down_proj.weight",
                "model.audio.qformer.bert.encoder.layer.0.attention.self.query.weight",
                "model.audio.audio_proj.weight",
                "model.audio.qformer.bert.encoder.layer.0.attention.self.query.bias",
            ],
            meta={
                "model.language_model.layers.0.mlp.down_proj.weight": ("BF16", (4096, 4096)),
                "model.audio.qformer.bert.encoder.layer.0.attention.self.query.weight":
                    ("BF16", (4104, 4104)),
                "model.audio.audio_proj.weight": ("BF16", (4096, 4104)),
                "model.audio.qformer.bert.encoder.layer.0.attention.self.query.bias":
                    ("BF16", (4104,)),
            },
        )
        entries, items, skipped = pack.build_plan(src, "nvfp4")
        names = [name for name, _, _ in entries]
        self.assertEqual(names[0], "model.language_model.layers.0.mlp.down_proj.weight")
        self.assertEqual(entries[0][1], "U8")
        self.assertIn("model.audio.qformer.bert.encoder.layer.0.attention.self.query.weight", names)
        self.assertEqual(src.meta["model.audio.qformer.bert.encoder.layer.0.attention.self.query.weight"],
                         ("BF16", (4104, 4104)))
        self.assertEqual(len(skipped), 2)
        self.assertEqual(len(items), 1)
        conf = json.loads(items[0].conf_bytes)
        self.assertEqual(conf["format"], "nvfp4")

    def test_nvfp4_padded_storage_shapes(self):
        src = FakeSource(
            order=["model.language_model.layers.0.mlp.down_proj.weight"],
            meta={"model.language_model.layers.0.mlp.down_proj.weight": ("BF16", (4104, 4104))},
        )
        entries, _, _ = pack.build_plan(src, "nvfp4")
        self.assertEqual(entries, [("model.language_model.layers.0.mlp.down_proj.weight",
                                    "BF16", (4104, 4104))])

    def test_bf16_plan_never_quantizes(self):
        src = FakeSource(order=["model.audio.qformer.bert.encoder.layer.0.attention.self.query.weight"],
                         meta={"model.audio.qformer.bert.encoder.layer.0.attention.self.query.weight":
                               ("BF16", (4104, 4104))})
        entries, items, skipped = pack.build_plan(src, "bf16")
        self.assertEqual(items, [])
        self.assertEqual(skipped, [])
        self.assertEqual(entries[0][1], "BF16")


class SourceTests(unittest.TestCase):
    def test_single_file_source_exposes_metadata_and_bytes(self):
        path = os.path.join(TMP, "single-bf16.safetensors")
        write_st(path, {
            "model.audio.q_tokens": ("BF16", (1, 1, 4), b"\x00" * 8),
            "lm_head.weight": ("BF16", (2, 2), b"\x01" * 8),
        }, metadata={
            "wemm_hf_config": json.dumps({"audio_config": {"qformer_config": {"hidden_size": 4104}}}),
            "wemm_generation_config": json.dumps({"eos_token_id": [1, 2]}),
            "wemm_chat_template": "{{ hello }}",
            "wemm_package": json.dumps({"precision": "bf16"}),
        })
        src = pack.Source(path)
        try:
            self.assertTrue(src.is_file)
            self.assertEqual(src.order, ["model.audio.q_tokens", "lm_head.weight"])
            self.assertEqual(src.meta["model.audio.q_tokens"], ("BF16", (1, 1, 4)))
            self.assertEqual(src.config["audio_config"]["qformer_config"]["hidden_size"], 4104)
            self.assertEqual(src.generation["eos_token_id"], [1, 2])
            self.assertEqual(src.chat_template, "{{ hello }}")
            self.assertEqual(src.source_files, ["single-bf16.safetensors"])
            self.assertEqual(src.raw("lm_head.weight"), b"\x01" * 8)
        finally:
            src.close()
            os.remove(path)


class GraftTests(unittest.TestCase):
    def _fixture(self):
        bf16_path = os.path.join(TMP, "graft-bf16.safetensors")
        nv_path = os.path.join(TMP, "graft-nvfp4.safetensors")
        bf16_tensors = {
            "model.audio.qformer.bert.encoder.layer.0.attention.self.query.weight":
                ("BF16", (40, 40), b"\x11" * (40 * 40 * 2)),
            "model.audio.qformer.bert.encoder.layer.0.attention.self.query.bias":
                ("BF16", (40,), b"\x22" * (40 * 2)),
            "model.audio.audio_proj.weight": ("BF16", (32, 40), b"\x33" * (32 * 40 * 2)),
            "model.audio.audio_proj.bias": ("BF16", (32,), b"\x44" * (32 * 2)),
            "model.language_model.layers.0.mlp.down_proj.weight":
                ("BF16", (64, 64), b"\x55" * (64 * 64 * 2)),
        }
        nv_tensors = {
            "model.audio.qformer.bert.encoder.layer.0.attention.self.query.weight":
                ("U8", (48, 24), b"\xaa" * (48 * 24)),
            "model.audio.qformer.bert.encoder.layer.0.attention.self.query.weight_scale":
                ("F8_E4M3", (128, 4), b"\xbb" * (128 * 4)),
            "model.audio.qformer.bert.encoder.layer.0.attention.self.query.weight_scale_2":
                ("F32", (), b"\xcc" * 4),
            "model.audio.qformer.bert.encoder.layer.0.attention.self.query.comfy_quant":
                ("U8", (18,), b'{"format":"nvfp4"}'),
            "model.audio.qformer.bert.encoder.layer.0.attention.self.query.bias":
                ("BF16", (40,), b"\x22" * (40 * 2)),
            "model.audio.audio_proj.weight": ("U8", (32, 24), b"\xdd" * (32 * 24)),
            "model.audio.audio_proj.weight_scale": ("F8_E4M3", (32, 4), b"\xee" * (32 * 4)),
            "model.audio.audio_proj.weight_scale_2": ("F32", (), b"\xff" * 4),
            "model.audio.audio_proj.comfy_quant": ("U8", (18,), b'{"format":"nvfp4"}'),
            "model.audio.audio_proj.bias": ("BF16", (32,), b"\x44" * (32 * 2)),
            "model.language_model.layers.0.mlp.down_proj.weight":
                ("U8", (64, 32), b"\x55" * (64 * 32)),
            "model.language_model.layers.0.mlp.down_proj.weight_scale":
                ("F8_E4M3", (64, 4), b"\x66" * (64 * 4)),
            "model.language_model.layers.0.mlp.down_proj.weight_scale_2": ("F32", (), b"\x77" * 4),
            "model.language_model.layers.0.mlp.down_proj.comfy_quant":
                ("U8", (18,), b'{"format":"nvfp4"}'),
        }
        meta = {
            "wemm_package": json.dumps({"precision": "nvfp4", "tensor_count": len(bf16_tensors)}),
            "wemm_quantization": json.dumps({"format": "nvfp4", "scope": "2d_linear_weights"}),
        }
        write_st(bf16_path, bf16_tensors, metadata={"wemm_package": json.dumps({"precision": "bf16"})})
        write_st(nv_path, nv_tensors, metadata=meta)
        return bf16_path, nv_path

    def test_graft_drops_sidecars_and_copies_bf16_bytes(self):
        bf16_path, nv_path = self._fixture()
        out_path = os.path.join(TMP, "graft-out.safetensors")
        bf16_file, nv_file = graft.TensorFile(bf16_path), graft.TensorFile(nv_path)
        try:
            entries, replaced, dropped = graft.plan(nv_file, bf16_file, graft.DEFAULT_PREFIXES)
        finally:
            bf16_file.close()
            nv_file.close()

        self.assertEqual(len(replaced), 2)
        self.assertEqual(len(dropped), 6)
        names = {name for name, _, _ in entries}
        self.assertIn("model.audio.qformer.bert.encoder.layer.0.attention.self.query.weight", names)
        self.assertNotIn("model.audio.qformer.bert.encoder.layer.0.attention.self.query.comfy_quant", names)
        self.assertNotIn("model.audio.audio_proj.weight_scale", names)
        self.assertIn("model.language_model.layers.0.mlp.down_proj.weight_scale", names)

        self.assertEqual(graft.main(["--nvfp4", nv_path, "--bf16", bf16_path,
                                     "--out", out_path, "--force"]), 0)
        header, meta, data = read_st(out_path)
        bf16_header, _, bf16_data = read_st(bf16_path)
        nv_header, _, nv_data = read_st(nv_path)

        qformer = "model.audio.qformer.bert.encoder.layer.0.attention.self.query.weight"
        self.assertEqual(header[qformer]["dtype"], "BF16")
        self.assertEqual(payload(header, data, qformer), payload(bf16_header, bf16_data, qformer))
        lang = "model.language_model.layers.0.mlp.down_proj.weight"
        self.assertEqual(payload(header, data, lang), payload(nv_header, nv_data, lang))
        self.assertNotIn(".comfy_quant", "".join(k for k in header if k.startswith("model.audio.")))
        quant = json.loads(meta["wemm_quantization"])
        self.assertIn("bf16", quant["scope"])
        self.assertEqual(quant["bf16_audio_modules"], 2)
        os.remove(out_path)
        os.remove(bf16_path)
        os.remove(nv_path)

    def test_dry_run_writes_nothing(self):
        bf16_path, nv_path = self._fixture()
        out_path = os.path.join(TMP, "must-not-exist.safetensors")
        try:
            graft.main(["--nvfp4", nv_path, "--bf16", bf16_path, "--out", out_path, "--dry-run"])
            self.assertFalse(os.path.exists(out_path))
        finally:
            os.remove(bf16_path)
            os.remove(nv_path)


if __name__ == "__main__":
    unittest.main()
