"""The compiled-block prototype (docs/compiled.md), on the CPU and without compiling:
its block function is diffusers' block, its W8A8 Linear is the int8 arithmetic, its
wrapper hands every block's own tensors to one shared function, and the converter
quantizes exactly the seven Linears of the modulated blocks."""

from pathlib import Path
import sys
import tempfile
import unittest

import torch
from diffusers.models.transformers.transformer_z_image import ZImageTransformerBlock
from safetensors.torch import save_file

from zimage_consumer import compiled
from zimage_consumer.weights import read_header

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import convert_int8  # noqa: E402

DIM, HEADS = 64, 4


def block(seed=0):
    torch.manual_seed(seed)
    b = ZImageTransformerBlock(0, DIM, HEADS, HEADS, 1e-5, True, modulation=True).to(torch.bfloat16).eval()
    with torch.no_grad():
        for p in b.parameters():
            p.normal_(0, 0.1)
        for name in compiled.NORMS:
            getattr(*compiled._owner(b, name + ".weight")).add_(1.0)
    return b.requires_grad_(False)


def inputs(tokens=40, seed=1):
    torch.manual_seed(seed)
    x = torch.randn(1, tokens, DIM, dtype=torch.bfloat16)
    angles = torch.randn(1, tokens, DIM // HEADS // 2)
    freqs = torch.polar(torch.ones_like(angles), angles)
    adaln = torch.randn(1, min(DIM, 256), dtype=torch.bfloat16)
    return x, None, freqs, adaln


class BlockFunction(unittest.TestCase):
    def test_bf16_function_is_the_block(self):
        """Uncompiled, the bf16 function gives diffusers' block's output bit for bit."""
        b, (x, mask, freqs, adaln) = block(), inputs()
        blocks = compiled.CompiledBlocks("bf16")
        function = compiled.make_block_function(HEADS, b.attention_norm1.eps, b.attention.norm_q.eps, "bf16")
        with torch.no_grad():
            expected = b(x, mask, freqs, adaln)
            got = function(x, mask, freqs, adaln, *blocks.tensors(b))
        self.assertTrue(torch.equal(got.view(torch.int16), expected.view(torch.int16)))

    def test_real_rope_is_the_complex_rotation(self):
        torch.manual_seed(3)
        x = torch.randn(1, 40, HEADS, DIM // HEADS, dtype=torch.bfloat16)
        _, _, freqs, _ = inputs()
        expected = compiled._rope(x, freqs)
        got = compiled._rope_real(x, torch.view_as_real(freqs))
        self.assertLessEqual((got.float() - expected.float()).abs().max().item(),
                             expected.float().abs().max().item() * 2 ** -7)

    def test_w8a8_linear_is_int8_arithmetic(self):
        torch.manual_seed(2)
        x = torch.randn(3, 40, DIM, dtype=torch.bfloat16)
        w = torch.randn(48, DIM, dtype=torch.bfloat16)
        q, scale = compiled.quantize_rows(w)
        self.assertEqual((q.dtype, scale.dtype, tuple(scale.shape)), (torch.int8, torch.float32, (48,)))
        got = compiled._linear_w8a8(x, q, scale)
        x2 = x.reshape(-1, DIM).float()
        x_scale = (x2.abs().amax(dim=1, keepdim=True) / 127).clamp(min=2.0 ** -30)
        xq = (x2 / x_scale).round().clamp(-127, 127)
        expected = ((xq @ q.float().t()) * x_scale * scale.view(1, -1)).to(torch.bfloat16).reshape(3, 40, 48)
        self.assertTrue(torch.equal(got, expected))
        # Close to the bf16 product
        reference = (x.float() @ w.float().t())
        self.assertLess(((got.float() - reference).norm() / reference.norm()).item(), 0.03)

    def test_w8a8_pads_a_single_row(self):
        """The adaLN-sized input (one row) is padded to MIN_ROWS for _int_mm and cut back."""
        w = torch.randn(48, DIM, dtype=torch.bfloat16)
        q, scale = compiled.quantize_rows(w)
        x = torch.randn(1, DIM, dtype=torch.bfloat16)
        self.assertEqual(tuple(compiled._linear_w8a8(x, q, scale).shape), (1, 48))


class Wrapper(unittest.TestCase):
    def test_every_block_passes_its_own_tensors_to_one_function(self):
        blocks_ = [block(seed) for seed in (0, 1)]
        blocks = compiled.CompiledBlocks("bf16", real_rope=False)
        blocks.install(blocks_)
        b = blocks_[0]
        blocks.function = compiled.make_block_function(HEADS, b.attention_norm1.eps, b.attention.norm_q.eps, "bf16")
        x, mask, freqs, adaln = inputs()
        with torch.no_grad():
            for module in blocks_:
                expected = type(module).forward(module, x, mask, freqs, adaln)
                self.assertTrue(torch.equal(module(x, mask, freqs, adaln), expected))
        self.assertEqual((blocks.calls, blocks.eager_calls, blocks.shapes), (2, 0, {40: 2}))

    def test_unmodulated_function_is_the_context_refiner(self):
        torch.manual_seed(0)
        b = ZImageTransformerBlock(0, DIM, HEADS, HEADS, 1e-5, True, modulation=False).to(torch.bfloat16).eval()
        b.requires_grad_(False)
        x, mask, freqs, _ = inputs()
        blocks = compiled.CompiledBlocks("bf16")
        function = compiled.make_block_function(HEADS, b.attention_norm1.eps, b.attention.norm_q.eps, "bf16")
        with torch.no_grad():
            expected = b(x, mask, freqs)
            got = function(x, mask, freqs, None, *blocks.tensors(b))
        self.assertTrue(torch.equal(got.view(torch.int16), expected.view(torch.int16)))

    def test_w8a8_prepare_makes_int8_placeholders(self):
        with torch.device("meta"):
            b = ZImageTransformerBlock(0, DIM, HEADS, HEADS, 1e-5, True, modulation=True)
        compiled.CompiledBlocks("w8a8").prepare([b])
        names = dict(b.named_parameters())
        for linear in compiled.INT8_LINEARS:
            self.assertEqual(names[linear + ".weight"].dtype, torch.int8)
            self.assertEqual(names[linear + ".weight_scale"].dtype, torch.float32)
        self.assertEqual(names["adaLN_modulation.0.weight"].dtype, torch.float32)  # not quantized
        self.assertEqual(names["attention_norm1.weight"].dtype, torch.float32)

    def test_unknown_mode(self):
        with self.assertRaises(ValueError):
            compiled.CompiledBlocks("fp8")


class Converter(unittest.TestCase):
    def test_quantized_names(self):
        self.assertTrue(convert_int8.quantized("layers.3.attention.to_q.weight"))
        self.assertTrue(convert_int8.quantized("noise_refiner.1.feed_forward.w2.weight"))
        self.assertTrue(convert_int8.quantized("layers.29.attention.to_out.0.weight"))
        self.assertFalse(convert_int8.quantized("layers.3.adaLN_modulation.0.weight"))
        self.assertFalse(convert_int8.quantized("layers.3.attention.norm_q.weight"))
        self.assertTrue(convert_int8.quantized("context_refiner.0.attention.to_q.weight"))
        self.assertFalse(convert_int8.quantized("x_embedder.weight"))

    def test_int8_tensors_are_indexed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "a.safetensors"
            q, scale = compiled.quantize_rows(torch.randn(16, 8))
            save_file({"w": q, "w_scale": scale}, str(path))
            refs = read_header(path)
            self.assertEqual((refs["w"].dtype, refs["w"].shape), (torch.int8, (16, 8)))
            with open(path, "rb") as handle:
                self.assertTrue(torch.equal(convert_int8.read(handle, refs["w"]), q))


if __name__ == "__main__":
    unittest.main()
