"""W8A8 with per-token, per-128-channel activation scales (docs/group-scales.md): the
arithmetic on the CPU, and the Triton kernel against it where CUDA and Triton exist."""

import unittest

import torch

from zimage_consumer import compiled, group_gemm

HAS_KERNEL = group_gemm.triton is not None and torch.cuda.is_available()


def operands(m=40, n=48, k=256, seed=0, device="cpu"):
    torch.manual_seed(seed)
    x = torch.randn(m, k, dtype=torch.bfloat16)
    x[:, 5] *= 400  # a channel far above the others
    w = torch.randn(n, k, dtype=torch.bfloat16) * 0.1
    q, scale = compiled.quantize_rows(w)
    return x.to(device), w.to(device), q.to(device), scale.to(device)


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


class Arithmetic(unittest.TestCase):
    def test_quantize_groups(self):
        x, *_ = operands()
        xq, xs = group_gemm.quantize_groups(x)
        self.assertEqual((xq.dtype, tuple(xq.shape), xs.dtype, tuple(xs.shape)),
                         (torch.int8, (40, 256), torch.float32, (40, 2)))
        g = x.float().unflatten(1, (2, 128))
        self.assertTrue(torch.equal(xs, (g.abs().amax(-1) / 127).clamp(min=2.0 ** -30)))
        self.assertEqual(xq.abs().amax().item(), 127)
        back = (xq.float().unflatten(1, (2, 128)) * xs.unsqueeze(-1)).flatten(1)
        self.assertLess(rel(back, x), 0.03)

    def test_reference_is_the_group_sum(self):
        """reference_mm: per group, the int8 dot times the token's group scale, summed,
        times the row scale."""
        x, _, q, scale = operands()
        xq, xs = group_gemm.quantize_groups(x)
        expected = sum((xq[:, g * 128:(g + 1) * 128].float() @ q[:, g * 128:(g + 1) * 128].float().t())
                       * xs[:, g:g + 1] for g in range(2)) * scale.view(1, -1)
        self.assertLess(rel(group_gemm.reference_mm(xq, xs, q, scale), expected.to(torch.bfloat16)), 1e-3)

    def test_linear_is_the_simulation(self):
        """On the CPU the group Linear is the float32 simulation fake=w8a8-g128 within
        rounding, and far closer to bf16 than per-token W8A8 when a channel stands out."""
        x, w, q, scale = operands(k=1280)
        x = x.reshape(2, 20, 1280)
        got = group_gemm.linear_w8a8_group(x, q, scale)
        self.assertEqual(tuple(got.shape), (2, 20, 48))
        fake = compiled._linear(x, *compiled.fake_tensors(w, "w8a8-g128"))
        self.assertLess(rel(got, fake), 2e-3)
        reference = x.float() @ w.float().t()
        self.assertLess(rel(got, reference) * 2, rel(compiled._linear_w8a8(x, q, scale), reference))
        with self.assertRaises(ValueError):
            group_gemm.linear_w8a8_group(torch.randn(4, 100, dtype=torch.bfloat16), q[:, :100], scale)

    def test_block_function_takes_the_group_linear(self):
        """act_group=128: the int8 Linears of the block function are the group ones; the
        bf16 Linears and the decomposed w2 are unchanged; another group size is refused."""
        from diffusers.models.transformers.transformer_z_image import ZImageTransformerBlock
        dim, heads, tokens = 384, 3, 40  # w2 width int(384 / 3 * 8) = 1024
        torch.manual_seed(1)
        b = ZImageTransformerBlock(0, dim, heads, heads, 1e-5, True, modulation=True).to(torch.bfloat16).eval()
        with torch.no_grad():
            for p in b.parameters():
                p.normal_(0, 0.1)
            for name in compiled.NORMS:
                getattr(*compiled._owner(b, name + ".weight")).add_(1.0)
        x = torch.randn(1, tokens, dim, dtype=torch.bfloat16)
        angles = torch.randn(1, tokens, dim // heads // 2)
        freqs = torch.polar(torch.ones_like(angles), angles)
        adaln = torch.randn(1, 256, dtype=torch.bfloat16)
        policy = compiled.policy_from(compiled.parse_policy("linears=q,w2"))
        tensors = compiled.CompiledBlocks("w8a8", simulate=True, policy=policy).tensors(b)
        seen = []
        original = group_gemm.linear_w8a8_group

        def spy(*args):
            seen.append(tuple(args[1].shape))
            return original(*args)
        group_gemm.linear_w8a8_group = spy
        try:
            with torch.no_grad():
                out = compiled.make_block_function(heads, 1e-5, 1e-5, "w8a8", act_group=128)(
                    x, None, freqs, adaln, *tensors)
                plain = compiled.make_block_function(heads, 1e-5, 1e-5, "w8a8")(x, None, freqs, adaln, *tensors)
        finally:
            group_gemm.linear_w8a8_group = original
        self.assertEqual(out.shape, x.shape)
        hidden = b.feed_forward.w2.weight.shape[1]
        self.assertEqual(seen, [(dim, dim), (dim, hidden)])  # q and w2 only
        self.assertFalse(torch.equal(out, plain))
        with self.assertRaises(ValueError):
            compiled.make_block_function(4, 1e-5, 1e-5, "w8a8", act_group=64)
        self.assertEqual(compiled.parse_policy("act_group=128")["act_group"], 128)


@unittest.skipUnless(HAS_KERNEL, "needs CUDA and Triton")
class Kernel(unittest.TestCase):
    def test_kernel_is_the_reference(self):
        for m, n, k in ((40, 48, 256), (1, 128, 384), (300, 256, 1280)):
            x, _, q, scale = operands(m, n, k, device="cuda")
            xq, xs = group_gemm.quantize_groups(x)
            got = group_gemm.group_mm(xq, xs, q, scale)
            self.assertLess(rel(got, group_gemm.reference_mm(xq, xs, q, scale)), 1e-3, (m, n, k))

    def test_kernel_compiles_in_one_graph(self):
        x, _, q, scale = operands(64, 128, 256, device="cuda")
        f = torch.compile(lambda x: group_gemm.linear_w8a8_group(x, q, scale), fullgraph=True)
        self.assertLess(rel(f(x), group_gemm.linear_w8a8_group(x, q, scale)), 5e-3)


if __name__ == "__main__":
    unittest.main()
