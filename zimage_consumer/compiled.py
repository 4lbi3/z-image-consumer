"""Compiled transformer blocks for the performance mode (prototype, docs/compiled.md).

Not exact: ``torch.compile`` fuses and reorders the block's arithmetic, so its bits
differ from diffusers' eager block. The exact mode never uses this module.

The 30 main layers and the 2 noise refiners of the transformer are diffusers'
``ZImageTransformerBlock`` with modulation. Their weights are streamed as usual: the
runtime's hooks bind each block's parameters to views of a GPU slot (or a resident
buffer) just before the block runs, and release the slot after. Only the block's
computation changes. Its ``forward`` is replaced by a call of ONE compiled function,
shared by all the blocks, that takes the block's weights as explicit arguments, so
the compiled graph depends only on shapes and dtypes: one graph per token count
(about two per image size: the layers, and the noise refiners that see only the image
tokens), never one per block. The hooks, the loader thread and the slot events stay
eager and unchanged: the compiled kernels run on the compute stream between the
acquire (which waits for the slot's copy) and the release (which records when the
compute is done with the slot).

Two arithmetic modes:

- ``bf16``: the block's own arithmetic in bf16, compiled (inductor, Triton kernels).
- ``w8a8``: the seven large Linears (q, k, v, out, w1, w2, w3) with int8 weights, one
  float32 scale per output row, and int8 activations, one scale per token, multiplied
  by ``torch._int_mm`` (int8 x int8 -> int32) and rescaled. The weights are converted
  once, before any image, by ``tools/convert_int8.py``: the streamed bytes are those
  int8 weights and scales (half of bf16's). The adaLN Linear (one input row) and the
  norms stay bf16. Inductor fuses each token quantization and each rescale into the
  neighbouring kernels.

CUDA graphs are off (the default mode, not ``reduce-overhead``): a graph would fix
the addresses of the weights, and they change with every slot.
"""

import time

import torch
import torch.nn.functional as F

MODES = ("bf16", "w8a8")
# The Linears of a block that W8A8 quantizes, as named in the block.
INT8_LINEARS = ("attention.to_q", "attention.to_k", "attention.to_v", "attention.to_out.0",
                "feed_forward.w1", "feed_forward.w3", "feed_forward.w2")
# Every tensor the block's computation reads, in the compiled function's argument order.
NORMS = ("attention_norm1", "attention.norm_q", "attention.norm_k", "attention_norm2", "ffn_norm1", "ffn_norm2")
MIN_ROWS = 32  # torch._int_mm needs more than 16 rows


def _owner(module, dotted):
    *path, attribute = dotted.split(".")
    for element in path:
        module = getattr(module, element)
    return module, attribute


def quantize_rows(weight):
    """int8 weight and one float32 scale per output row (symmetric, amax / 127)."""
    w = weight.float()
    scale = (w.abs().amax(dim=1, keepdim=True) / 127).clamp(min=2.0 ** -30)
    q = (w / scale).round().clamp(-127, 127).to(torch.int8)
    return q, scale.reshape(-1)


def _rms(x, weight, eps):
    # diffusers' RMSNorm with a bf16 weight
    variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    return x.to(weight.dtype) * weight


def _rope(x_in, freqs_cis):
    """diffusers' rotary embedding: complex multiplication (inductor runs it eager)."""
    x = torch.view_as_complex(x_in.float().reshape(*x_in.shape[:-1], -1, 2))
    return torch.view_as_real(x * freqs_cis.unsqueeze(2)).flatten(3).type_as(x_in)


def _rope_real(x_in, freqs):
    """The same rotation with real arithmetic, which inductor fuses: ``freqs`` is
    ``view_as_real(freqs_cis)``, (batch, tokens, pairs, 2) float32."""
    x = x_in.float().reshape(*x_in.shape[:-1], -1, 2)
    a, b = x[..., 0], x[..., 1]
    c, s = freqs[..., 0].unsqueeze(2), freqs[..., 1].unsqueeze(2)
    return torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(3).type_as(x_in)


def _linear_bf16(x, weight, scale=None):
    return F.linear(x, weight)


def _linear_w8a8(x, weight, scale):
    """``x`` (..., k) bf16; ``weight`` (n, k) int8; ``scale`` (n,) float32."""
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    m = x2.shape[0]
    if m < MIN_ROWS:
        x2 = F.pad(x2, (0, 0, 0, MIN_ROWS - m))
    x_scale = (x2.abs().amax(dim=1, keepdim=True).float() / 127).clamp(min=2.0 ** -30)
    xq = (x2.float() / x_scale).round().clamp(-127, 127).to(torch.int8)
    y = (torch._int_mm(xq, weight.t()).float() * x_scale * scale.view(1, -1)).to(torch.bfloat16)
    if m < MIN_ROWS:
        y = y[:m]
    return y.reshape(*shape[:-1], weight.shape[0])


def make_block_function(heads, eps, qk_eps, mode, attention=None, real_rope=False):
    """The computation of one modulated ``ZImageTransformerBlock`` (diffusers 0.43, no
    per-token modulation) as a function of its inputs and weights.

    ``attention(q, k, v, mask)``: q, k, v of shape (batch, heads, tokens, head_dim);
    default ``F.scaled_dot_product_attention``, as diffusers' native backend calls it.
    ``real_rope``: ``freqs_cis`` is given as ``view_as_real(freqs_cis)`` and the rotation
    is computed with real numbers (``_rope_real``)."""
    rope = _rope_real if real_rope else _rope
    linear = _linear_w8a8 if mode == "w8a8" else _linear_bf16
    attend = attention or (lambda q, k, v, mask: F.scaled_dot_product_attention(q, k, v, attn_mask=mask))

    def block(x, attn_mask, freqs_cis, adaln_input,
              n_attn1, n_q, n_k, n_attn2, n_ffn1, n_ffn2, ada_w, ada_b,
              wq, sq, wk, sk, wv, sv, wo, so, w1, s1, w3, s3, w2, s2):
        modulated = adaln_input is not None  # the context refiner has no modulation
        if modulated:
            mod = F.linear(adaln_input, ada_w, ada_b)
            scale_msa, gate_msa, scale_mlp, gate_mlp = mod.unsqueeze(1).chunk(4, dim=2)
            gate_msa, gate_mlp = gate_msa.tanh(), gate_mlp.tanh()
            scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp

        h = _rms(x, n_attn1, eps)
        if modulated:
            h = h * scale_msa
        q = linear(h, wq, sq).unflatten(-1, (heads, -1))
        k = linear(h, wk, sk).unflatten(-1, (heads, -1))
        v = linear(h, wv, sv).unflatten(-1, (heads, -1))
        q, k = _rms(q, n_q, qk_eps), _rms(k, n_k, qk_eps)
        if freqs_cis is not None:
            q, k = rope(q, freqs_cis), rope(k, freqs_cis)
        dtype = q.dtype
        mask = attn_mask[:, None, None, :] if attn_mask is not None and attn_mask.ndim == 2 else attn_mask
        out = attend(q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3), mask)
        out = out.permute(0, 2, 1, 3).flatten(2, 3).to(dtype)
        attn_out = _rms(linear(out, wo, so), n_attn2, eps)
        x = x + gate_msa * attn_out if modulated else x + attn_out

        h = _rms(x, n_ffn1, eps)
        if modulated:
            h = h * scale_mlp
        ff = _rms(linear(F.silu(linear(h, w1, s1)) * linear(h, w3, s3), w2, s2), n_ffn2, eps)
        return x + gate_mlp * ff if modulated else x + ff

    return block


def sage_attention():
    """SageAttention's Triton kernels (INT8 QK, the sageattention package), as ``attention``."""
    from sageattention import sageattn

    def attend(q, k, v, mask):
        if mask is not None:
            raise NotImplementedError("SageAttention with an attention mask")
        return sageattn(q, k, v, tensor_layout="HND", is_causal=False)

    return attend


class CompiledBlocks:
    """One compiled block function for every modulated transformer block of a model.

    ``prepare(blocks)`` before the runtime builds its weight units: in ``w8a8`` mode the
    seven Linears of every block get an int8 weight and a float32 ``weight_scale``
    parameter (meta placeholders, as the runtime builds every parameter), so the units
    stream the converted file's tensors. ``install(blocks)`` after: each modulated
    block's ``forward`` becomes a call of the shared compiled function with that block's
    tensors, read at call time (the hooks have bound them by then).

    The context refiners (no modulation; they run once per image, on the caption
    tokens) are not compiled: their token count changes with every caption length. In
    ``w8a8`` mode they are quantized too, so that every streamed block, and so every
    slot, has the 8-bit size, and run the same function eagerly; in ``bf16`` mode they
    stay diffusers' own blocks.

    ``compiles`` counts the graphs inductor compiled; ``seconds`` the time spent in
    calls that compiled (dynamo and inductor, the first run included)."""

    def __init__(self, mode="bf16", sage=False, recompile_limit=64, real_rope=True):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode, self.sage, self.real_rope = mode, sage, real_rope
        self.recompile_limit = recompile_limit
        self.function = None
        self.eager_function = None  # the context refiners' (w8a8)
        self.compiles = 0
        self.seconds = 0.0
        self.calls = 0
        self.eager_calls = 0  # per-token modulation or no modulation: diffusers' own forward
        self.shapes = {}  # tokens -> calls

    def prepare(self, blocks):
        if self.mode != "w8a8":
            return
        for block in blocks:
            for name in INT8_LINEARS:
                linear, _ = _owner(block, name + ".weight")
                n, k = linear.weight.shape
                linear._parameters["weight"] = torch.nn.Parameter(
                    torch.empty(n, k, dtype=torch.int8, device="meta"), requires_grad=False)
                linear._parameters["weight_scale"] = torch.nn.Parameter(
                    torch.empty(n, dtype=torch.float32, device="meta"), requires_grad=False)

    def _compile(self, block):
        import torch._dynamo
        from torch._inductor.compile_fx import compile_fx

        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, self.recompile_limit)
        torch._dynamo.config.accumulated_recompile_limit = max(
            torch._dynamo.config.accumulated_recompile_limit, 8 * self.recompile_limit)
        attention = block.attention
        function = make_block_function(attention.heads, block.attention_norm1.eps, attention.norm_q.eps, self.mode,
                                       sage_attention() if self.sage else None, self.real_rope)

        def backend(graph, example_inputs):
            self.compiles += 1
            return compile_fx(graph, example_inputs)

        self.function = torch.compile(function, backend=backend, dynamic=False, fullgraph=False)

    def tensors(self, block):
        """The block's tensors in the function's argument order (bound by the hooks)."""
        values = [getattr(*_owner(block, name + ".weight")) for name in NORMS]
        if block.modulation:
            values += [block.adaLN_modulation[0].weight, block.adaLN_modulation[0].bias]
        else:
            values += [None, None]
        for name in INT8_LINEARS:
            linear, _ = _owner(block, name + ".weight")
            values += [linear.weight, linear.weight_scale if self.mode == "w8a8" else None]
        return values

    def install(self, blocks):
        for block in blocks:
            original = type(block).forward
            if not block.modulation:
                if self.mode == "w8a8":
                    block.forward = lambda x, attn_mask, freqs_cis, block=block: self.eager(block, x, attn_mask,
                                                                                             freqs_cis)
                continue

            def forward(x, attn_mask, freqs_cis, adaln_input=None, noise_mask=None, adaln_noisy=None,
                        adaln_clean=None, block=block, original=original):
                if noise_mask is not None or adaln_input is None:
                    if self.mode == "w8a8":
                        raise NotImplementedError("W8A8 blocks with per-token modulation")
                    self.eager_calls += 1
                    return original(block, x, attn_mask, freqs_cis, adaln_input, noise_mask, adaln_noisy,
                                    adaln_clean)
                return self(block, x, attn_mask, freqs_cis, adaln_input)

            block.forward = forward

    def __call__(self, block, x, attn_mask, freqs_cis, adaln_input):
        if self.function is None:
            self._compile(block)
        self.calls += 1
        self.shapes[x.shape[1]] = self.shapes.get(x.shape[1], 0) + 1
        before = self.compiles
        started = time.perf_counter()
        if self.real_rope and freqs_cis is not None and freqs_cis.is_complex():
            freqs_cis = torch.view_as_real(freqs_cis)  # a view, outside the graph: no complex input
        out = self.function(x, attn_mask, freqs_cis, adaln_input, *self.tensors(block))
        if self.compiles != before:
            torch.cuda.synchronize()
            self.seconds += time.perf_counter() - started
        return out

    def eager(self, block, x, attn_mask, freqs_cis):
        if self.eager_function is None:
            attention = block.attention
            self.eager_function = make_block_function(attention.heads, block.attention_norm1.eps,
                                                      attention.norm_q.eps, self.mode)
        self.eager_calls += 1
        return self.eager_function(x, attn_mask, freqs_cis, None, *self.tensors(block))

    def report(self):
        return {"mode": self.mode, "sage": self.sage, "real_rope": self.real_rope, "compiles": self.compiles,
                "compile_seconds": round(self.seconds, 2), "calls": self.calls, "eager_calls": self.eager_calls,
                "tokens": {str(k): v for k, v in sorted(self.shapes.items())}}
