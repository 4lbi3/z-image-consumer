"""ConvRot (docs/convrot.md): the regular Hadamard rotation, its use in the block function
and in the converter, on the CPU and without compiling."""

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


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


class Rotation(unittest.TestCase):
    def test_h256_is_orthonormal_regular_and_symmetric(self):
        h = compiled.hadamard_regular(256, dtype=torch.float64)
        self.assertTrue(torch.allclose(h @ h.t(), torch.eye(256, dtype=torch.float64), atol=1e-12))
        self.assertTrue(torch.equal(h, h.t()))
        self.assertTrue(torch.equal(h.abs(), torch.full_like(h, 1 / 16)))
        self.assertTrue(torch.allclose(h.sum(dim=1), torch.ones(256, dtype=torch.float64)))  # regular: equal row sums
        h4 = torch.tensor(compiled._HADAMARD_4, dtype=torch.float64) / 2
        self.assertTrue(torch.equal(compiled.hadamard_regular(4, dtype=torch.float64), h4))
        self.assertTrue(torch.equal(compiled.hadamard_regular(16, dtype=torch.float64), torch.kron(h4, h4)))
        for n in (4, 16, 256, 1024):
            self.assertTrue(torch.equal(compiled._hadamard_traced(n, "cpu", torch.float32),
                                        compiled.hadamard_regular(n)), n)
        with self.assertRaises(ValueError):
            compiled.hadamard_regular(128)

    def test_rotated_then_unrotated_is_the_product(self):
        torch.manual_seed(0)
        x = torch.randn(3, 17, 768, dtype=torch.float64)
        w = torch.randn(40, 768, dtype=torch.float64)
        h = compiled.hadamard_regular(256, dtype=torch.float64)
        xr, wr = compiled.rotate_groups(x, 256, h), compiled.rotate_groups(w, 256, h)
        self.assertTrue(torch.allclose(xr @ wr.t(), x @ w.t(), atol=1e-10))
        self.assertTrue(torch.allclose(compiled.rotate_groups(xr, 256, h), x, atol=1e-12))  # its own inverse
        # In bf16 as the run time does it: rotated input times rotated weight, against the bf16 product
        xb, wb = x.to(torch.bfloat16), w.to(torch.bfloat16)
        rotated = compiled.rotate_input(xb, 256) @ compiled.rotate_groups(wb.float(), 256).to(torch.bfloat16).t()
        self.assertLess(rel(rotated, xb @ wb.t()), 0.01)

    def test_rotation_spreads_an_outlier_channel(self):
        """W8A8 with the rotation is far closer to the bf16 product when a channel stands out."""
        torch.manual_seed(1)
        x = torch.randn(2, 30, 1024, dtype=torch.bfloat16)
        x[..., 7] *= 500
        w = torch.randn(64, 1024, dtype=torch.bfloat16)
        reference = x.float() @ w.float().t()
        plain = compiled._linear(x, *compiled.quantize_rows(w))
        q, scale = compiled.quantize_rows(compiled.rotate_groups(w.float(), 256))
        rotated = compiled._linear_w8a8(compiled.rotate_input(x, 256), q, scale)
        self.assertLess(rel(rotated, reference) * 3, rel(plain, reference))
        fake = compiled._linear(x, *compiled.fake_tensors(w, "w8a8-r256"))
        self.assertLess(rel(fake, rotated), 0.02)

    def test_fake_specs(self):
        self.assertEqual(compiled.parse_fake("w8a8-r256"), ("w8a8", None, 256))
        self.assertEqual(compiled.parse_fake("w8a8-g128-r256"), ("w8a8", 128, 256))
        self.assertEqual(compiled.parse_fake("act-g128"), ("act", 128, 0))
        for bad in ("act-r256", "w8a8-r128", "w8a8-r256-r256", "weight-g16", "w8a8-x"):
            with self.assertRaises(ValueError):
                compiled.parse_fake(bad)
        self.assertEqual(compiled.parse_policy("rotate=256")["rotate"], 256)


def block(dim=768, heads=6, seed=0):  # w2 width int(768 / 3 * 8) = 2048
    torch.manual_seed(seed)
    b = ZImageTransformerBlock(0, dim, heads, heads, 1e-5, True, modulation=True).to(torch.bfloat16).eval()
    with torch.no_grad():
        for p in b.parameters():
            p.normal_(0, 0.1)
        for name in compiled.NORMS:
            getattr(*compiled._owner(b, name + ".weight")).add_(1.0)
    return b.requires_grad_(False)


class BlockFunction(unittest.TestCase):
    def test_rotated_block_rotates_each_input_once(self):
        """rotate=256 with the rotated int8 weights is the W8A8 block of the rotated
        weights and inputs: close to the bf16 block; each shared input rotated once."""
        b = block()
        dim, heads, tokens = 768, 6, 24
        x = torch.randn(1, tokens, dim, dtype=torch.bfloat16)
        angles = torch.randn(1, tokens, dim // heads // 2)
        freqs = torch.polar(torch.ones_like(angles), angles)
        adaln = torch.randn(1, 256, dtype=torch.bfloat16)
        bf16 = compiled.CompiledBlocks("w8a8").tensors(b, bf16=True)
        tensors = list(bf16[:8])
        for linear in compiled.INT8_LINEARS:
            w = getattr(*compiled._owner(b, linear + ".weight"))
            tensors += list(compiled.quantize_rows(compiled.rotate_groups(w.float(), 256)))
        tensors += [None, None]
        calls = []
        original = compiled.rotate_input

        def spy(t, n):
            calls.append(tuple(t.shape))
            return original(t, n)
        compiled.rotate_input = spy
        try:
            with torch.no_grad():
                rotated = compiled.make_block_function(heads, 1e-5, 1e-5, "w8a8", rotate=256)(x, None, freqs, adaln,
                                                                                         *tensors)
        finally:
            compiled.rotate_input = original
        self.assertEqual(len(calls), 4)  # qkv, out, w1/w3, w2
        with torch.no_grad():
            reference = compiled.make_block_function(heads, 1e-5, 1e-5, "bf16")(x, None, freqs, adaln, *bf16)
            plain = compiled.make_block_function(heads, 1e-5, 1e-5, "w8a8")(
                x, None, freqs, adaln, *compiled.CompiledBlocks("w8a8", simulate=True).tensors(b))
        update = reference.float() - x.float()
        self.assertLess(rel(rotated.float() - x.float(), update), 0.1)
        self.assertLess(rel(plain.float() - x.float(), update), 0.1)
        # Without rotation the function is as before
        with torch.no_grad():
            again = compiled.make_block_function(heads, 1e-5, 1e-5, "w8a8", rotate=0)(
                x, None, freqs, adaln, *compiled.CompiledBlocks("w8a8", simulate=True).tensors(b))
        self.assertTrue(torch.equal(again, plain))


class Converter(unittest.TestCase):
    def test_rotated_conversion(self):
        import json
        from unittest import mock
        b = block()
        names = compiled.NORMS + compiled.INT8_LINEARS
        tensors = {f"layers.0.{n}.weight": getattr(*compiled._owner(b, n + ".weight")).contiguous() for n in names}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "src" / "transformer").mkdir(parents=True)
            save_file(tensors, str(root / "src" / "transformer" / "model.safetensors"))
            argv = ["convert_int8.py", str(root / "src"), str(root / "out"), "--rotate", "256"]
            with mock.patch.object(sys, "argv", argv), mock.patch("builtins.print"):
                convert_int8.main()
            out = root / "out" / "transformer"
            refs = read_header(out / "model.safetensors")
            marker = json.loads((out / "CONVERSION_INT8.json").read_text(encoding="utf-8"))
            with open(out / "model.safetensors", "rb") as handle:
                for n in compiled.INT8_LINEARS:
                    q, scale = compiled.quantize_rows(compiled.rotate_groups(tensors[f"layers.0.{n}.weight"].float(), 256))
                    self.assertTrue(torch.equal(convert_int8.read(handle, refs[f"layers.0.{n}.weight"]), q), n)
                    self.assertTrue(torch.equal(convert_int8.read(handle, refs[f"layers.0.{n}.weight_scale"]), scale))
                for n in compiled.NORMS:
                    self.assertTrue(torch.equal(convert_int8.read(handle, refs[f"layers.0.{n}.weight"]),
                                                tensors[f"layers.0.{n}.weight"]))
        self.assertEqual(marker["policy"]["rotate"], 256)
        for argv in (["--rotate", "128"], ["--policy", "rotate=256"]):
            with mock.patch.object(sys, "argv", ["convert_int8.py", "a", "b"] + argv), self.assertRaises(
                    (SystemExit, ValueError)):
                convert_int8.main()


def _has_kitchen():
    try:
        import comfy_kitchen  # noqa: F401
    except ImportError:
        return False
    return torch.cuda.is_available()


@unittest.skipUnless(_has_kitchen(), "needs comfy-kitchen and CUDA (optional, docs/convrot.md)")
class Kitchen(unittest.TestCase):
    def test_kitchen_linear_is_the_rotated_w8a8(self):
        from zimage_consumer import kitchen
        torch.manual_seed(2)
        x = torch.randn(2, 70, 1024, dtype=torch.bfloat16, device="cuda")
        x[..., 9] *= 300
        w = torch.randn(256, 1024, dtype=torch.bfloat16, device="cuda") * 0.05
        q, scale = compiled.quantize_rows(compiled.rotate_groups(w.float(), 256))
        ours = compiled._linear_w8a8(compiled.rotate_input(x, 256), q, scale)
        got = kitchen.linear(x, q, scale, 256)
        self.assertEqual(got.shape, ours.shape)
        self.assertLess(rel(got, ours), 0.02)
        f = torch.compile(lambda x: kitchen.linear(x, q, scale, 256), fullgraph=True)
        self.assertLess(rel(f(x), got), 1e-3)


if __name__ == "__main__":
    unittest.main()
