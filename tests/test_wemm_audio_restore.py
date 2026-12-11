"""Unit tests for the audio-tower NVFP4 fallback in wemm_te.py."""

import importlib.util
import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY_ROOT = os.path.dirname(os.path.dirname(ROOT))
sys.path.insert(0, str(COMFY_ROOT))

PACKAGE_NAME = "custom_nodes_ComfyUI_WeMM_Video_restore_test"
spec = importlib.util.spec_from_file_location(
    PACKAGE_NAME, os.path.join(ROOT, "__init__.py"), submodule_search_locations=[ROOT])
package = importlib.util.module_from_spec(spec)
sys.modules[PACKAGE_NAME] = package
spec.loader.exec_module(package)
wemm_te = importlib.import_module(f"{PACKAGE_NAME}.wemm_te")


class FakeQuantTensor:
    """Stand-in for comfy.quant_ops.QuantizedTensor (logical shape + dequantize)."""

    def __init__(self, shape):
        self.shape = torch.Size(shape)

    def dim(self):
        return len(self.shape)

    def dequantize(self):
        return torch.ones(self.shape, dtype=torch.float16)


class FakeLinear(torch.nn.Module):
    def __init__(self, shape, quantized=True):
        super().__init__()
        self.weight = FakeQuantTensor(shape) if quantized else torch.nn.Parameter(
            torch.zeros(shape, dtype=torch.bfloat16), requires_grad=False)
        self.quant_format = "nvfp4" if quantized else None
        self.layout_type = "TensorCoreNVFP4Layout" if quantized else None


def _audio_tower():
    audio = torch.nn.Module()
    qformer = torch.nn.Module()
    qformer.query = FakeLinear((4104, 4104))
    qformer.aligned = FakeLinear((12288, 12288))
    audio.qformer = qformer
    audio.audio_proj = FakeLinear((4096, 4104))
    audio.layers = torch.nn.ModuleList([FakeLinear((1280, 1280))])
    audio.q_tokens = torch.nn.Parameter(torch.zeros(1, 1, 4104, dtype=torch.bfloat16))
    return audio


class RestoreAudioQuantizedTests(unittest.TestCase):
    def test_unaligned_audio_linears_are_dequantized_to_bf16(self):
        audio = _audio_tower()

        restored = wemm_te._restore_audio_quantized(audio)

        self.assertEqual(sorted(restored), ["audio_proj", "qformer.query"])
        for module in (audio.qformer.query, audio.audio_proj):
            self.assertIsInstance(module.weight, torch.nn.Parameter)
            self.assertEqual(module.weight.dtype, torch.bfloat16)
            self.assertEqual(tuple(module.weight.shape), (4096, 4104) if module is audio.audio_proj
                             else (4104, 4104))
            self.assertIsNone(module.quant_format)
            self.assertIsNone(module.layout_type)

    def test_aligned_audio_linears_keep_nvfp4(self):
        audio = _audio_tower()

        wemm_te._restore_audio_quantized(audio)

        self.assertEqual(audio.qformer.aligned.quant_format, "nvfp4")
        self.assertIsInstance(audio.qformer.aligned.weight, FakeQuantTensor)
        self.assertEqual(audio.layers[0].quant_format, "nvfp4")

    def test_bf16_tower_is_untouched(self):
        audio = _audio_tower()
        for module in audio.modules():
            if isinstance(module, FakeLinear):
                module.weight = torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.bfloat16))
                module.quant_format = None
                module.layout_type = None

        self.assertEqual(wemm_te._restore_audio_quantized(audio), [])
        for module in audio.modules():
            if isinstance(module, FakeLinear):
                self.assertIsNone(module.quant_format)


if __name__ == "__main__":
    unittest.main()
