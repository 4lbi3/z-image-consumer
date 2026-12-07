"""W8A8 with one activation scale per token and per 128 input channels (docs/group-scales.md).

The weights are the all-int8 file's: int8 with one scale per output row. The input is
rounded to int8 per token and per group of ``GROUP`` channels (``quantize_groups``, plain
torch that inductor fuses). The product is a Triton kernel (``w8a8_group_mm``, a
``torch.library.triton_op``, so a compiled block stays one graph): per K tile of the
group's width, the int8 dot into int32, then times that tile's token scales, summed in
float32, times the row scales at the end, out in bf16. ``reference_mm`` is the same
arithmetic in float32, for the CPU and the tests.
"""

import torch

GROUP = 128

try:
    import triton
    import triton.language as tl
except ImportError:  # the CPU environment: reference_mm only
    triton = None


def quantize_groups(x2):
    """(M, K) -> (int8 (M, K), float32 scales (M, K / GROUP)): per token and group."""
    g = x2.float().unflatten(-1, (-1, GROUP))
    scale = (g.abs().amax(dim=-1) / 127).clamp(min=2.0 ** -30)
    q = (g / scale.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8).flatten(-2)
    return q, scale


def reference_mm(xq, xs, wq, ws):
    """The kernel's arithmetic in float32: sum over groups of (int8 dot) x token scale,
    times the row scale, in bf16."""
    parts = xq.float().unflatten(1, (-1, GROUP)).transpose(0, 1) @ wq.float().unflatten(1, (-1, GROUP)).permute(1, 2, 0)
    return ((parts * xs.t().unsqueeze(-1)).sum(0) * ws.view(1, -1)).to(torch.bfloat16)


if triton is not None:
    CONFIGS = [triton.Config({"BLOCK_M": m, "BLOCK_N": n, "BLOCK_K": k, "GROUP_M": 8}, num_warps=w, num_stages=s)
               for m, n, k, w, s in ((128, 128, 128, 8, 2), (128, 128, 128, 8, 3), (128, 128, 64, 8, 3),
                                     (64, 128, 128, 4, 3), (128, 64, 128, 4, 3), (64, 256, 128, 8, 2),
                                     (64, 64, 128, 4, 4))]

    @triton.autotune(configs=CONFIGS, key=["M_BUCKET", "N", "K"], cache_results=True)
    @triton.heuristics({"EVEN": lambda a: a["M"] % a["BLOCK_M"] == 0 and a["N"] % a["BLOCK_N"] == 0})
    @triton.jit
    def _group_mm_kernel(a_ptr, as_ptr, b_ptr, bs_ptr, c_ptr, M, N, K, stride_am, stride_asg, stride_bn, stride_cm,
                         M_BUCKET, GROUP_K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                         BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr, EVEN: tl.constexpr):
        pid = tl.program_id(0)
        num_m = tl.cdiv(M, BLOCK_M)
        num_n = tl.cdiv(N, BLOCK_N)
        width = GROUP_M * num_n
        first_m = (pid // width) * GROUP_M
        size_m = min(num_m - first_m, GROUP_M)
        pid_m = first_m + (pid % width) % size_m
        pid_n = (pid % width) // size_m
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mask_m = offs_m < M
        mask_n = offs_n < N
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :]
        b_ptrs = b_ptr + offs_n[None, :] * stride_bn + offs_k[:, None]
        s_ptrs = as_ptr + offs_m  # the scales are (K / GROUP, M): one row per group
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, K // BLOCK_K):
            if EVEN:
                a = tl.load(a_ptrs)
                b = tl.load(b_ptrs)
                s = tl.load(s_ptrs + ((k * BLOCK_K) // GROUP_K) * stride_asg)
            else:
                a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
                b = tl.load(b_ptrs, mask=mask_n[None, :], other=0)
                s = tl.load(s_ptrs + ((k * BLOCK_K) // GROUP_K) * stride_asg, mask=mask_m, other=0.0)
            acc += tl.dot(a, b, out_dtype=tl.int32).to(tl.float32) * s[:, None]
            a_ptrs += BLOCK_K
            b_ptrs += BLOCK_K
        ws = tl.load(bs_ptr + offs_n, mask=mask_n, other=0.0)
        c = (acc * ws[None, :]).to(tl.bfloat16)
        tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :], c, mask=mask_m[:, None] & mask_n[None, :])

    def _bucket(m):
        """The autotuning key for M: the next power of two (the context refiners' token
        count changes with every caption)."""
        return min(1 << max(m - 1, 1).bit_length(), 1 << 14)

    @torch.library.triton_op("zimage::w8a8_group_mm", mutates_args={})
    def w8a8_group_mm(xq: torch.Tensor, xs: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor) -> torch.Tensor:
        """int8 (M, K) with float32 scales (M, K / GROUP), times int8 (N, K) with float32
        row scales (N,): bf16 (M, N)."""
        M, K = xq.shape
        N = wq.shape[0]
        out = torch.empty((M, N), device=xq.device, dtype=torch.bfloat16)

        def grid(meta):
            return (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)

        xst = xs.t().contiguous()  # (K / GROUP, M): a tile's scales are contiguous
        torch.library.wrap_triton(_group_mm_kernel)[grid](xq, xst, wq, ws, out, M, N, K, xq.stride(0), xst.stride(0),
                                                          wq.stride(0), out.stride(0), _bucket(M), GROUP_K=GROUP)
        return out


def group_mm(xq, xs, wq, ws):
    """The Triton kernel on the GPU, ``reference_mm`` elsewhere."""
    if triton is not None and xq.is_cuda:
        return torch.ops.zimage.w8a8_group_mm(xq.contiguous(), xs.contiguous(), wq.contiguous(), ws.contiguous())
    return reference_mm(xq, xs, wq, ws)


def linear_w8a8_group(x, weight, scale):
    """``x`` (..., K) bf16 times the int8 ``weight`` (N, K) with row scales ``scale``."""
    if x.shape[-1] % GROUP:
        raise ValueError(f"input width {x.shape[-1]} is not a multiple of {GROUP}")
    shape = x.shape
    xq, xs = quantize_groups(x.reshape(-1, shape[-1]))
    return group_mm(xq, xs, weight, scale).reshape(*shape[:-1], weight.shape[0])
