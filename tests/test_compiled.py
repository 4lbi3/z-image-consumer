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


class Variants(unittest.TestCase):
    """Mixed precision and SmoothQuant (docs/w8a8-quality.md)."""

    def test_policy(self):
        policy = compiled.policy_from(compiled.parse_policy("linears=q,w2;layers=0-2,29;refiners=0"))
        self.assertTrue(policy("layers.1", "attention.to_q"))
        self.assertTrue(policy("layers.29", "feed_forward.w2"))
        self.assertFalse(policy("layers.3", "attention.to_q"))
        self.assertFalse(policy("layers.1", "attention.to_k"))
        self.assertFalse(policy("noise_refiner.0", "attention.to_q"))
        everything = compiled.policy_from(None)
        self.assertTrue(all(everything(n, l) for n in ("layers.0", "context_refiner.1") for l in compiled.INT8_LINEARS))
        with self.assertRaises(ValueError):
            compiled.parse_policy("depth=3")

    def test_block_names(self):
        with torch.device("meta"):
            layer = ZImageTransformerBlock(7, DIM, HEADS, HEADS, 1e-5, True, modulation=True)
            noise = ZImageTransformerBlock(1001, DIM, HEADS, HEADS, 1e-5, True, modulation=True)
            context = ZImageTransformerBlock(0, DIM, HEADS, HEADS, 1e-5, True, modulation=False)
        self.assertEqual([compiled.block_name(b) for b in (layer, noise, context)],
                         ["layers.7", "noise_refiner.1", "context_refiner.0"])

    def test_chunked_quantization_is_the_same(self):
        w = torch.randn(100, DIM, dtype=torch.bfloat16)
        q, s = compiled.quantize_rows(w)
        qc, sc = compiled.quantize_rows(w, chunk=32)
        self.assertTrue(torch.equal(q, qc) and torch.equal(s, sc))

    def test_smoothing_keeps_the_block(self):
        """Folded smoothing changes the bf16 block's output only by rounding."""
        b, (x, mask, freqs, adaln) = block(), inputs()
        blocks = compiled.CompiledBlocks("bf16")
        function = compiled.make_block_function(HEADS, b.attention_norm1.eps, b.attention.norm_q.eps, "bf16")
        names = compiled.NORMS + compiled.INT8_LINEARS
        raw = {n: getattr(*compiled._owner(b, n + ".weight")) for n in names}
        torch.manual_seed(5)
        act = {"qkv": torch.rand(DIM) * 4, "out": torch.rand(DIM) * 4, "ffn": torch.rand(DIM) * 4,
               "w2": torch.rand(b.feed_forward.w2.weight.shape[1]) * 4}
        scales = compiled.smoothing_scales(act, raw, 0.5)
        smoothed = {n: t.to(torch.bfloat16) for n, t in compiled.smooth(raw, scales).items()}
        tensors = blocks.tensors(b)
        for i, n in enumerate(compiled.NORMS):
            tensors[i] = smoothed[n]
        for i, n in enumerate(compiled.INT8_LINEARS):
            tensors[8 + 2 * i] = smoothed[n]
        with torch.no_grad():
            expected = function(x, mask, freqs, adaln, *blocks.tensors(b))
            got = function(x, mask, freqs, adaln, *tensors)
        update = (expected.float() - x.float()).norm()
        self.assertLess(((got.float() - expected.float()).norm() / update).item(), 0.05)

    def test_simulated_tensors_follow_the_policy(self):
        b = block()
        policy = compiled.policy_from(compiled.parse_policy("linears=q,w2"))
        blocks = compiled.CompiledBlocks("w8a8", simulate=True, policy=policy)
        tensors = blocks.tensors(b)
        weights, scales = tensors[8::2], tensors[9::2]
        for linear, w, s in zip(compiled.INT8_LINEARS, weights, scales):
            if linear in ("attention.to_q", "feed_forward.w2"):
                q, scale = compiled.quantize_rows(getattr(*compiled._owner(b, linear + ".weight")))
                self.assertTrue(torch.equal(w, q) and torch.equal(s, scale))
            else:
                self.assertIsNone(s)
                self.assertEqual(w.dtype, torch.bfloat16)

    def test_prepare_follows_the_policy(self):
        with torch.device("meta"):
            b = ZImageTransformerBlock(4, DIM, HEADS, HEADS, 1e-5, True, modulation=True)
        policy = compiled.policy_from(compiled.parse_policy("linears=v"))
        compiled.CompiledBlocks("w8a8", policy=policy).prepare([b])
        names = dict(b.named_parameters())
        self.assertEqual(names["attention.to_v.weight"].dtype, torch.int8)
        self.assertNotIn("attention.to_q.weight_scale", names)
        self.assertEqual(names["attention.to_q.weight"].dtype, torch.float32)  # stays as built


class Converter(unittest.TestCase):
    def test_quantized_names(self):
        self.assertTrue(convert_int8.quantized("layers.3.attention.to_q.weight"))
        self.assertTrue(convert_int8.quantized("noise_refiner.1.feed_forward.w2.weight"))
        self.assertTrue(convert_int8.quantized("layers.29.attention.to_out.0.weight"))
        self.assertFalse(convert_int8.quantized("layers.3.adaLN_modulation.0.weight"))
        self.assertFalse(convert_int8.quantized("layers.3.attention.norm_q.weight"))
        self.assertTrue(convert_int8.quantized("context_refiner.0.attention.to_q.weight"))
        self.assertFalse(convert_int8.quantized("x_embedder.weight"))
        policy = compiled.policy_from(compiled.parse_policy("linears=w2;layers=0"))
        self.assertTrue(convert_int8.quantized("layers.0.feed_forward.w2.weight", policy))
        self.assertFalse(convert_int8.quantized("layers.1.feed_forward.w2.weight", policy))
        self.assertFalse(convert_int8.quantized("layers.0.attention.to_q.weight", policy))

    def test_variant_conversion(self):
        """--policy and --alpha: kept Linears stay bf16 (smoothed), the others int8 of the
        smoothed weight, the norms carry 1/s, the marker records both."""
        import json
        from unittest import mock
        b = block()
        names = compiled.NORMS + compiled.INT8_LINEARS
        tensors = {f"layers.0.{n}.weight": getattr(*compiled._owner(b, n + ".weight")).contiguous() for n in names}
        tensors["x_embedder.weight"] = torch.ones(4, 4, dtype=torch.bfloat16)
        torch.manual_seed(9)
        act = {"qkv": torch.rand(DIM) + 0.1, "out": torch.rand(DIM) + 0.1, "ffn": torch.rand(DIM) + 0.1,
               "w2": torch.rand(b.feed_forward.w2.weight.shape[1]) + 0.1}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "src" / "transformer").mkdir(parents=True)
            save_file(tensors, str(root / "src" / "transformer" / "model.safetensors"))
            weights = {n: tensors[f"layers.0.{n}.weight"] for n in compiled.INT8_LINEARS}
            torch.save({"items": ["x"], "act": {"layers.0": act}, "weight": {"layers.0": weights}},
                       root / "cal.pt")
            argv = ["convert_int8.py", str(root / "src"), str(root / "out"), "--policy", "linears=q,w2",
                    "--calibration", str(root / "cal.pt"), "--alpha", "0.5"]
            with mock.patch.object(sys, "argv", argv), mock.patch("builtins.print"):
                convert_int8.main()
            out = root / "out" / "transformer"
            refs = read_header(out / "model.safetensors")
            marker = json.loads((out / "CONVERSION_INT8.json").read_text(encoding="utf-8"))
            scales = compiled.smoothing_scales(act, weights, 0.5)
            with open(out / "model.safetensors", "rb") as handle:
                def get(name):
                    return convert_int8.read(handle, refs[name])
                for n in names:
                    expected = compiled.smooth_one(n, tensors[f"layers.0.{n}.weight"], scales)
                    if n in ("attention.to_q", "feed_forward.w2"):
                        q, scale = compiled.quantize_rows(expected)
                        self.assertTrue(torch.equal(get(f"layers.0.{n}.weight"), q))
                        self.assertTrue(torch.equal(get(f"layers.0.{n}.weight_scale"), scale))
                    else:
                        self.assertTrue(torch.equal(get(f"layers.0.{n}.weight"), expected.to(torch.bfloat16)), n)
                self.assertTrue(torch.equal(get("x_embedder.weight"), tensors["x_embedder.weight"]))
        self.assertEqual(marker["policy"], {"linears": ["attention.to_q", "feed_forward.w2"]})
        self.assertEqual(marker["smoothing"]["alpha"], 0.5)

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
