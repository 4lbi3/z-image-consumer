"""The compiled-block prototype (docs/compiled.md), on the CPU and without compiling:
its block function is diffusers' block, its W8A8 Linear is the int8 arithmetic, its
wrapper hands every block's own tensors to one shared function, and the converter
quantizes exactly the seven Linears of the modulated blocks."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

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

    def test_split_linear_is_int8_rest_plus_bf16_outliers(self):
        """The decomposed w2: the int8 product of the input without its outlier channels
        (per-token scales over the other channels only, weight columns zero there) plus
        the bf16 product of the outlier channels."""
        torch.manual_seed(3)
        x = torch.randn(2, 40, DIM, dtype=torch.bfloat16)
        x[..., 5] *= 400  # an outlier channel
        w = torch.randn(48, DIM, dtype=torch.bfloat16)
        index = compiled.outlier_channels(x.float().abs().amax(dim=(0, 1)), 4)
        self.assertEqual((index.dtype, len(index)), (torch.int64, 4))
        self.assertIn(5, index.tolist())
        self.assertTrue(torch.equal(index, index.sort().values))
        q, scale, outlier = compiled.split_columns(w, index)
        self.assertTrue(torch.equal(q[:, index], torch.zeros_like(q[:, index])))
        self.assertTrue(torch.equal(outlier, w[:, index]))
        rest = w.float().clone()
        rest[:, index] = 0
        q2, scale2 = compiled.quantize_rows(rest)
        self.assertTrue(torch.equal(q, q2) and torch.equal(scale, scale2))
        got = compiled._linear(x, q, scale, index, outlier)
        masked = x.clone()
        masked[..., index] = 0
        x2 = masked.reshape(-1, DIM).float()
        x_scale = (x2.abs().amax(dim=1, keepdim=True) / 127).clamp(min=2.0 ** -30)
        xq = (x2 / x_scale).round().clamp(-127, 127)
        int8_part = (xq @ q.float().t()) * x_scale * scale.view(1, -1)
        bf16_part = torch.nn.functional.linear(x.reshape(-1, DIM)[:, index], outlier).float()
        expected = (int8_part + bf16_part).to(torch.bfloat16).reshape(2, 40, 48)
        self.assertTrue(torch.equal(got, expected))
        # The decomposition is closer to the bf16 product than plain W8A8
        reference = x.float() @ w.float().t()
        plain = compiled._linear_w8a8(x, *compiled.quantize_rows(w)).float()
        error = ((got.float() - reference).norm() / reference.norm()).item()
        self.assertLess(error, ((plain - reference).norm() / reference.norm()).item() / 3)
        # One row is padded as in _linear_w8a8
        self.assertEqual(tuple(compiled._linear(x[0, :1], q, scale, index, outlier).shape), (1, 48))

    def test_fake_diagnoses(self):
        """fake=: w8a8 is the W8A8 product in float32, weight is the dequantized weight
        with bf16 input, act the rounded input with bf16 weights, groups per channel."""
        torch.manual_seed(4)
        x = torch.randn(2, 40, DIM, dtype=torch.bfloat16)
        w = torch.randn(48, DIM, dtype=torch.bfloat16)
        q, scale = compiled.quantize_rows(w)
        deq = q.float() * scale.view(-1, 1)
        got = compiled._linear(x, *compiled.fake_tensors(w, "w8a8"))
        plain = compiled._linear_w8a8(x, q, scale)
        self.assertLess(((got.float() - plain.float()).norm() / plain.float().norm()).item(), 0.01)
        got = compiled._linear(x, *compiled.fake_tensors(w, "weight"))
        self.assertTrue(torch.equal(got, torch.nn.functional.linear(x.float(), deq).to(torch.bfloat16)))
        reference = x.float() @ w.float().t()

        def error(fake):
            y = compiled._linear(x, *compiled.fake_tensors(w, fake)).float()
            return ((y - reference).norm() / reference.norm()).item()
        self.assertLess(error("act-g16"), error("act"))
        self.assertLess(error("wgroup-g16"), error("w8a8"))
        self.assertLess(error("w8a8-g16"), error("w8a8"))
        self.assertEqual(compiled.parse_policy("linears=w2;fake=act-g128")["fake"], "act-g128")
        self.assertEqual(compiled.parse_policy("fake=w8a8-g128;fake_on=w2")["fake_on"], ["feed_forward.w2"])
        for bad in ("int4", "weight-g16", "act-gx"):
            with self.assertRaises(ValueError):
                compiled.parse_policy(f"fake={bad}")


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

    def test_outlier_policy(self):
        spec = compiled.parse_policy("linears=w2;outliers=32")
        self.assertEqual(spec["outliers"], 32)
        policy = compiled.policy_from(spec)
        self.assertTrue(policy("layers.0", "feed_forward.w2"))
        self.assertFalse(policy("layers.0", "attention.to_q"))

    def test_simulated_tensors_with_outliers(self):
        """simulate: w2 of a block with outlier channels is decomposed, of another not."""
        b = block()
        hidden = b.feed_forward.w2.weight.shape[1]
        index = torch.tensor([1, 7, 30], dtype=torch.int64)
        policy = compiled.policy_from(compiled.parse_policy("linears=q,w2"))
        blocks = compiled.CompiledBlocks("w8a8", simulate=True, policy=policy, outliers={"layers.0": index})
        tensors = blocks.tensors(b)
        self.assertEqual(len(tensors), 8 + 2 * 7 + 2)
        w2 = b.feed_forward.w2.weight
        q, scale, outlier = compiled.split_columns(w2, index)
        self.assertTrue(torch.equal(tensors[-4], q) and torch.equal(tensors[-3], scale))
        self.assertTrue(torch.equal(tensors[-2], index) and torch.equal(tensors[-1], outlier))
        self.assertEqual(tuple(tensors[-1].shape), (DIM, 3))
        self.assertLess(index.max().item(), hidden)
        other = compiled.CompiledBlocks("w8a8", simulate=True, policy=policy, outliers={"layers.5": index})
        self.assertEqual(other.tensors(b)[-2:], [None, None])

    def test_prepare_makes_outlier_placeholders(self):
        with torch.device("meta"):
            b = ZImageTransformerBlock(4, DIM, HEADS, HEADS, 1e-5, True, modulation=True)
        policy = compiled.policy_from(compiled.parse_policy("linears=w2"))
        compiled.CompiledBlocks("w8a8", policy=policy, outlier_k=6).prepare([b])
        names = dict(b.named_parameters()) | dict(b.named_buffers())
        self.assertEqual((names["feed_forward.w2.outlier_index"].dtype,
                          tuple(names["feed_forward.w2.outlier_index"].shape)), (torch.int64, (6,)))
        self.assertEqual((names["feed_forward.w2.weight_outlier"].dtype,
                          tuple(names["feed_forward.w2.weight_outlier"].shape)), (torch.bfloat16, (DIM, 6)))
        self.assertEqual(names["feed_forward.w2.weight"].dtype, torch.int8)
        plain = ZImageTransformerBlock(4, DIM, HEADS, HEADS, 1e-5, True, modulation=True).to("meta")
        compiled.CompiledBlocks("w8a8", policy=policy).prepare([plain])
        self.assertNotIn("feed_forward.w2.outlier_index", dict(plain.named_parameters()))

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

    def test_outlier_conversion(self):
        """--outliers: w2 is int8 with the outlier columns zero, plus the bf16 columns and
        their indices from the calibration maxima; the other Linears as without it."""
        import json
        from unittest import mock
        b = block()
        names = compiled.NORMS + compiled.INT8_LINEARS
        tensors = {f"layers.0.{n}.weight": getattr(*compiled._owner(b, n + ".weight")).contiguous() for n in names}
        hidden = b.feed_forward.w2.weight.shape[1]
        torch.manual_seed(9)
        act = {"qkv": torch.rand(DIM) + 0.1, "out": torch.rand(DIM) + 0.1, "ffn": torch.rand(DIM) + 0.1,
               "w2": torch.rand(hidden) + 0.1}
        act["w2"][[3, 17]] = 50.0
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "src" / "transformer").mkdir(parents=True)
            save_file(tensors, str(root / "src" / "transformer" / "model.safetensors"))
            weights = {n: tensors[f"layers.0.{n}.weight"] for n in compiled.INT8_LINEARS}
            torch.save({"items": ["x"], "act": {"layers.0": act}, "weight": {"layers.0": weights}},
                       root / "cal.pt")
            argv = ["convert_int8.py", str(root / "src"), str(root / "out"), "--policy", "linears=q,w2",
                    "--calibration", str(root / "cal.pt"), "--outliers", "4"]
            with mock.patch.object(sys, "argv", argv), mock.patch("builtins.print"):
                convert_int8.main()
            out = root / "out" / "transformer"
            refs = read_header(out / "model.safetensors")
            marker = json.loads((out / "CONVERSION_INT8.json").read_text(encoding="utf-8"))
            with open(out / "model.safetensors", "rb") as handle:
                def get(name):
                    return convert_int8.read(handle, refs[name])
                index = get("layers.0.feed_forward.w2.outlier_index")
                self.assertTrue(torch.equal(index, compiled.outlier_channels(act["w2"], 4)))
                self.assertTrue({3, 17} <= set(index.tolist()))
                q, scale, outlier = compiled.split_columns(tensors["layers.0.feed_forward.w2.weight"], index)
                self.assertTrue(torch.equal(get("layers.0.feed_forward.w2.weight"), q))
                self.assertTrue(torch.equal(get("layers.0.feed_forward.w2.weight_scale"), scale))
                self.assertTrue(torch.equal(get("layers.0.feed_forward.w2.weight_outlier"), outlier))
                self.assertEqual(refs["layers.0.feed_forward.w2.weight_outlier"].dtype, torch.bfloat16)
                q, scale = compiled.quantize_rows(tensors["layers.0.attention.to_q.weight"])
                self.assertTrue(torch.equal(get("layers.0.attention.to_q.weight"), q))
                self.assertNotIn("layers.0.attention.to_q.outlier_index", refs)
                self.assertTrue(torch.equal(get("layers.0.attention.to_k.weight"),
                                            tensors["layers.0.attention.to_k.weight"]))
        self.assertEqual(marker["policy"]["outliers"], 4)
        self.assertEqual(marker["outliers"]["channels"]["layers.0"], index.tolist())

    def test_int8_tensors_are_indexed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "a.safetensors"
            q, scale = compiled.quantize_rows(torch.randn(16, 8))
            save_file({"w": q, "w_scale": scale}, str(path))
            refs = read_header(path)
            self.assertEqual((refs["w"].dtype, refs["w"].shape), (torch.int8, (16, 8)))
            with open(path, "rb") as handle:
                self.assertTrue(torch.equal(convert_int8.read(handle, refs["w"]), q))


# ---- 0.2.0's prompt fix: one graph for every token count -----------------------------------


def int8_block(seed=0):
    """A modulated block with int8 weights (W8A8, as ConvRot's, without the rotation)."""
    b = block(seed)
    raw = {name: getattr(*compiled._owner(b, name + ".weight")).clone() for name in compiled.INT8_LINEARS}
    compiled.CompiledBlocks("w8a8").prepare([b])
    for name, weight in raw.items():
        linear = b.get_submodule(name)
        q, scale = compiled.quantize_rows(weight)
        linear._parameters["weight"] = torch.nn.Parameter(q, requires_grad=False)
        linear._parameters["weight_scale"] = torch.nn.Parameter(scale, requires_grad=False)
    return b


class StubbedInductor:
    """``torch.compile`` through dynamo, with inductor replaced by the traced graph run
    eagerly (no Triton, no C++ compiler): dynamo's guards and graphs are the real ones, so
    ``CompiledBlocks.compiles`` counts the graphs the GPU would compile."""

    def __enter__(self):
        import torch._dynamo
        torch._dynamo.reset()
        self.patch = mock.patch("torch._inductor.compile_fx.compile_fx", lambda graph, example_inputs: graph.forward)
        self.patch.start()
        return self

    def __exit__(self, *exc):
        import torch._dynamo
        self.patch.stop()
        torch._dynamo.reset()


def run_blocks(blocks, modules, tokens):
    # Inside inference mode, as the pipeline runs: dynamo guards the inputs' dispatch keys
    # too, and an input made outside it (a normal tensor) would be another graph.
    with torch.inference_mode():
        x, mask, freqs, adaln = inputs(tokens)
        for module in modules:
            x = module(x, mask, freqs, adaln)
    return x


class OneGraph(unittest.TestCase):
    """A new prompt never compiles (0.2.0's prompt fix, docs/performance.md): the compiled
    function's token dimension is dynamic, so one graph serves every caption length and
    every size, as the planner prices it (``budget.compile_keys``)."""

    def test_one_graph_serves_every_token_count(self):
        modules = [int8_block(seed) for seed in (0, 1)]
        blocks = compiled.CompiledBlocks("w8a8")
        self.assertTrue(blocks.dynamic)
        blocks.install(modules)
        counts = (64, 96, 160, 128, 544, 96, 1056)
        with StubbedInductor():
            for tokens in counts:
                run_blocks(blocks, modules, tokens)
        self.assertEqual(blocks.compiles, 1)
        self.assertEqual(blocks.calls, 2 * len(counts))
        self.assertEqual(set(blocks.shapes), set(counts))

    def test_the_dynamic_graph_computes_what_the_function_does(self):
        b = int8_block()
        blocks = compiled.CompiledBlocks("w8a8")
        blocks.install([b])
        function = compiled.make_block_function(HEADS, b.attention_norm1.eps, b.attention.norm_q.eps, "w8a8",
                                                real_rope=True)
        with torch.inference_mode():
            x, mask, freqs, adaln = inputs(96)
            expected = function(x, mask, torch.view_as_real(freqs), adaln, *blocks.tensors(b))
            with StubbedInductor():
                got = b(x, mask, freqs, adaln)
        self.assertTrue(torch.equal(got, expected))

    def test_static_graphs_compile_per_token_count(self):
        """``dynamic=False``, the graphs of 0.2.0 before the fix: one per token count."""
        modules = [int8_block()]
        blocks = compiled.CompiledBlocks("w8a8", dynamic=False)
        blocks.install(modules)
        with StubbedInductor():
            for tokens in (64, 96, 64, 160):
                run_blocks(blocks, modules, tokens)
        self.assertEqual(blocks.compiles, 3)

    def test_the_token_range_covers_every_image(self):
        from zimage_consumer import budget, engine
        largest = budget.dit_tokens(engine.MAX_SIDE, engine.MAX_SIDE, 512)
        smallest = budget._round_up((engine.MIN_SIDE // 16) ** 2, budget.SEQ_MULTI_OF)
        self.assertLessEqual(compiled.MIN_ROWS, smallest)
        self.assertGreaterEqual(compiled.MAX_TOKENS, largest)
        # The widest tensor (the feed forward's hidden width) still has 32-bit indices.
        self.assertLess(compiled.MAX_TOKENS * 4 * 3840 * 8 // 3, 2**31)
        x, _, freqs, _ = inputs(64)
        compiled.mark_tokens(x, torch.view_as_real(freqs))
        self.assertEqual(x._dynamo_dynamic_indices, {1})
        (dim_range,) = x._dynamo_dynamic_range
        self.assertEqual((dim_range.dim, dim_range.min, dim_range.max), (1, compiled.MIN_ROWS, compiled.MAX_TOKENS))

    def test_the_install_time_check_calls_the_same_graph_at_every_count(self):
        # zimage_consumer.precompile: after its one image, the graph is called at every
        # size's token counts with the image's own inputs' layout; none compiles again.
        from zimage_consumer import precompile
        modules = [int8_block(0)]
        blocks = compiled.CompiledBlocks("w8a8")
        blocks.install(modules)
        counts = precompile.token_counts([(256, 256), (512, 512), (720, 1280), (1184, 896)])
        with StubbedInductor():
            blocks.keep_inputs = True
            run_blocks(blocks, modules, 96)
            self.assertEqual(blocks.compiles, 1)
            self.assertIsNotNone(blocks.last_inputs)
            self.assertEqual(blocks.check_tokens(counts), 0)
            # Copied away from the runtime's buffers (as precompile does before the
            # largest counts): still the same graph.
            blocks.copy_kept_inputs()
            self.assertEqual(blocks.check_tokens(counts), 0)
        self.assertEqual(blocks.compiles, 1)

    def test_copies_that_lose_the_weights_parameter_type_are_another_graph(self):
        # Found on the VAST: plain clones of the bound weights (Tensors, not Parameters)
        # failed dynamo's type guard, so the check compiled a graph no image uses.
        modules = [int8_block(0)]
        blocks = compiled.CompiledBlocks("w8a8")
        blocks.install(modules)
        with StubbedInductor():
            blocks.keep_inputs = True
            run_blocks(blocks, modules, 96)
            x, mask, freqs, adaln, tensors = blocks.last_inputs
            self.assertTrue(any(isinstance(t, torch.nn.Parameter) for t in tensors))
            blocks.last_inputs = (x, mask, freqs, adaln, [None if t is None else t.detach().clone() for t in tensors])
            self.assertEqual(blocks.check_tokens([128]), 1)

    def test_the_check_finds_a_graph_that_serves_one_count(self):
        # Negative: with one graph per token count, the check compiles them, and says so.
        modules = [int8_block(0)]
        blocks = compiled.CompiledBlocks("w8a8", dynamic=False)
        blocks.install(modules)
        with StubbedInductor():
            blocks.keep_inputs = True
            run_blocks(blocks, modules, 96)
            self.assertEqual(blocks.check_tokens([96, 128, 160]), 2)

    def test_the_check_needs_an_image_first(self):
        with self.assertRaises(RuntimeError):
            compiled.CompiledBlocks("w8a8").check_tokens([64])


class WarmUp(unittest.TestCase):
    """The warm-up at start (docs/performance.md#the-warm-up-at-start): the graph called
    once with zero inputs laid out as an earlier process's first call (``spec``, kept in
    graphs.json); the first image of the new process then finds that graph."""

    def recorded(self, tokens=96):
        modules = [int8_block(0)]
        blocks = compiled.CompiledBlocks("w8a8")
        blocks.install(modules)
        with StubbedInductor():
            run_blocks(blocks, modules, tokens)
            run_blocks(blocks, modules, tokens + 32)
        return json.loads(json.dumps(blocks.spec))  # as graphs.json keeps it

    def new_process(self):
        modules = [int8_block(1)]
        blocks = compiled.CompiledBlocks("w8a8")
        blocks.install(modules)
        return blocks, modules

    def test_the_first_call_is_recorded(self):
        spec = self.recorded()
        self.assertEqual((spec["mode"], spec["dynamic"], spec["heads"]), ("w8a8", True, HEADS))
        x, mask, freqs, adaln, *tensors = spec["inputs"]
        self.assertEqual(x["shape"], [1, 96, DIM])  # the first call's, not a later one's
        self.assertTrue(x["inference"])
        self.assertIsNone(mask)
        self.assertEqual(freqs["dtype"], "float32")  # the rotation as real pairs, as the graph sees it
        self.assertEqual(len(tensors), len(compiled.CompiledBlocks("w8a8").tensors(int8_block())))
        self.assertTrue(any(t and t["parameter"] for t in tensors))
        self.assertTrue(any(t and t["dtype"] == "int8" for t in tensors))

    def test_made_inputs_are_described_as_recorded(self):
        for spec in self.recorded()["inputs"]:
            self.assertEqual(compiled.describe_input(compiled.make_input(spec)), spec)

    def test_after_the_warm_up_the_first_images_compile_nothing(self):
        spec = self.recorded()
        blocks, modules = self.new_process()
        with StubbedInductor():
            self.assertEqual(blocks.warm(spec), 1)
            for tokens in (4128, 160, 576, 96):  # other sizes and captions than the recorded call's
                run_blocks(blocks, modules, tokens)
        self.assertEqual(blocks.compiles, 1)
        self.assertEqual(blocks.calls, 4)  # the warm-up is not an image's call
        self.assertIsNotNone(blocks.spec)

    def test_weights_without_their_parameter_type_leave_the_image_its_own_graph(self):
        # Negative: a warm-up that misses one guard of the real call (here the weights'
        # type, as the install-time check once did) warms a graph no image uses.
        spec = self.recorded()
        for input_spec in spec["inputs"]:
            if input_spec is not None:
                input_spec["parameter"] = False
        blocks, modules = self.new_process()
        with StubbedInductor():
            blocks.warm(spec)
            run_blocks(blocks, modules, 160)
        self.assertEqual(blocks.compiles, 2)

    def test_inputs_made_outside_inference_mode_leave_the_image_its_own_graph(self):
        spec = self.recorded()
        spec["inputs"][0]["inference"] = False
        blocks, modules = self.new_process()
        with StubbedInductor():
            blocks.warm(spec)
            run_blocks(blocks, modules, 160)
        self.assertEqual(blocks.compiles, 2)

    def test_a_call_recorded_for_other_blocks_is_not_made(self):
        spec = self.recorded()
        for change in ({"mode": "bf16"}, {"dynamic": False}):
            with self.assertRaises(ValueError):
                compiled.CompiledBlocks("w8a8").warm({**spec, **change})


class PlannerAgrees(unittest.TestCase):
    """The runtime compiles exactly the graphs the planner priced: none unpredicted, none
    phantom, over a sequence of images of other sizes and caption lengths."""

    def test_the_planner_prices_every_graph_the_blocks_compile(self):
        from zimage_consumer import budget
        modules = [int8_block()]
        blocks = compiled.CompiledBlocks("w8a8")
        blocks.install(modules)
        requests = [(1024, 1024, 64), (1024, 1024, 96), (1024, 1024, 512), (1024, 1024, 32),
                    (512, 512, 160), (1344, 768, 288), (1024, 1024, 64)]
        priced = set()
        with StubbedInductor():
            for width, height, caption in requests:
                keys = budget.compile_keys(width, height, caption) - priced  # plan["compile"]
                before = blocks.compiles
                # The noise refiners see the image tokens, the main layers image and caption.
                image = budget._round_up((height // 16) * (width // 16), budget.SEQ_MULTI_OF)
                for tokens in (image, budget.dit_tokens(width, height, caption)):
                    run_blocks(blocks, modules, tokens)
                self.assertEqual(blocks.compiles - before, len(keys), (width, height, caption))
                priced |= keys
        self.assertEqual(len(priced), 1)


if __name__ == "__main__":
    unittest.main()
