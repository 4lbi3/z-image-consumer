"""Compiled transformer blocks for the performance mode (prototype, docs/compiled.md).

Not exact: ``torch.compile`` fuses and reorders the block's arithmetic, so its bits
differ from diffusers' eager block. The exact mode never uses this module.

The 30 main layers and the 2 noise refiners of the transformer are diffusers'
``ZImageTransformerBlock`` with modulation. Their weights are streamed as usual: the
runtime's hooks bind each block's parameters to views of a GPU slot (or a resident
buffer) just before the block runs, and release the slot after. Only the block's
computation changes. Its ``forward`` is replaced by a call of ONE compiled function,
shared by all the blocks, that takes the block's weights as explicit arguments, so
the compiled graph depends only on shapes and dtypes, never on the block. Its token
dimension is dynamic (``mark_tokens``): one graph serves the layers and the noise
refiners (which see only the image tokens) of every image size and caption length. The hooks, the loader thread and the slot events stay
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

Each Linear chooses its arithmetic by its weight: with a scale, W8A8; without, bf16. A
converted file may keep some Linears in bf16 (``policy``, docs/w8a8-quality.md); every
distinct pattern of int8 and bf16 Linears is one more graph per token count.

``w2`` may be decomposed (LLM.int8's split, with a fixed set of channels per block,
``outlier_channels``): its ``k`` largest input channels, chosen offline from the
calibration, go through a small bf16 product, and the rest through W8A8 with the
token scales and the weight's row scales computed without them (docs/w2-outliers.md).

SmoothQuant (``smoothing_scales``, ``smooth``) moves per-channel scales from the
activations to the weights, folded into the preceding RMSNorm weight (q, k, v and w1,
w3), the rows of v (out) and the rows of w3 (w2): free at run time.

``simulate`` (measurements only): the weights are the bf16 ones and are smoothed and
quantized on the GPU before every call, the same numbers ``tools/convert_int8.py``
writes, so that any policy and smoothing can be measured without a converted file.

CUDA graphs are off (the default mode, not ``reduce-overhead``): a graph would fix
the addresses of the weights, and they change with every slot.
"""

import logging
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
# The token counts one dynamic graph serves (``CompiledBlocks(dynamic=True)``): from
# MIN_ROWS to MAX_TOKENS (2048² is 16384 image tokens, plus 512 caption tokens). The bound
# lets inductor prove that every index fits in 32 bits (its widest tensor is the feed
# forward's, MAX_TOKENS x 10240), as it does for a static graph.
MAX_TOKENS = 32768


def _owner(module, dotted):
    *path, attribute = dotted.split(".")
    for element in path:
        module = getattr(module, element)
    return module, attribute


def quantize_rows(weight, chunk=None):
    """int8 weight and one float32 scale per output row (symmetric, amax / 127).
    ``chunk``: rows at a time (the same numbers, smaller temporaries)."""
    if chunk and weight.shape[0] > chunk:
        parts = [quantize_rows(weight[i:i + chunk]) for i in range(0, weight.shape[0], chunk)]
        return torch.cat([q for q, _ in parts]), torch.cat([s for _, s in parts])
    w = weight.float()
    amax = w.abs().amax(dim=1, keepdim=True)
    # A tensor divisor: CUDA divides by a Python scalar through its reciprocal, which
    # rounds differently from the CPU conversion.
    scale = (amax / torch.full_like(amax, 127.0)).clamp(min=2.0 ** -30)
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


def _linear(x, weight, scale, index=None, outlier=None):
    """W8A8 when the weight has a scale (int8), bf16 otherwise; decomposed when the
    outlier channels ``index`` and their bf16 columns ``outlier`` are given."""
    if scale is None:
        return F.linear(x, weight)
    if weight.dtype == torch.float32:
        return _linear_fake(x, weight, scale.shape[0], scale.shape[1] if scale.dim() == 2 else 0)
    if index is None:
        return _linear_w8a8(x, weight, scale)
    return _linear_w8a8_split(x, weight, scale, index, outlier)


def _linear_w8a8_split(x, weight, scale, index, outlier):
    """W8A8 over the channels not in ``index`` plus bf16 over those in it, summed in
    float32. ``weight`` (n, k) int8 has zeros in the ``index`` columns and its row
    scales were computed without them; ``outlier`` (n, len(index)) bf16 holds those
    columns. The token scales are taken over the other channels only."""
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    m = x2.shape[0]
    if m < MIN_ROWS:
        x2 = F.pad(x2, (0, 0, 0, MIN_ROWS - m))
    rest = x2.index_fill(1, index, 0)
    x_scale = (rest.abs().amax(dim=1, keepdim=True).float() / 127).clamp(min=2.0 ** -30)
    xq = (rest.float() / x_scale).round().clamp(-127, 127).to(torch.int8)
    y = torch._int_mm(xq, weight.t()).float() * x_scale * scale.view(1, -1)
    y = (y + F.linear(x2.index_select(1, index), outlier).float()).to(torch.bfloat16)
    if m < MIN_ROWS:
        y = y[:m]
    return y.reshape(*shape[:-1], weight.shape[0])


_HADAMARD_4 = ((1, 1, 1, -1), (1, 1, -1, 1), (1, -1, 1, 1), (-1, 1, 1, 1))


def hadamard_regular(n, device=None, dtype=torch.float32):
    """The orthonormal "regular" Hadamard matrix of order ``n`` = 4^k (ConvRot,
    docs/convrot.md): the k-fold Kronecker power of the 4x4 regular Hadamard matrix,
    divided by 2^k. Symmetric, so it is its own inverse. Unlike Sylvester's, its rows all
    have the same sum, so a token's common offset does not pile up in one channel."""
    h4 = torch.tensor(_HADAMARD_4, dtype=torch.float64)
    h = torch.ones(1, 1, dtype=torch.float64)
    k = 0
    while h.shape[0] < n:
        h = torch.kron(h, h4)
        k += 1
    if h.shape[0] != n:
        raise ValueError(f"rotation size {n} is not a power of 4")
    return (h / 2 ** k).to(device=device, dtype=dtype)


def _hadamard_traced(n, device, dtype):
    """``hadamard_regular(n)`` from ``arange``, so that a compiled graph builds it on
    the input's device (no captured tensor): entry (i, k) is the product over the
    base-4 digits of -1 where the two digits sum to 3, times 1 / sqrt(n)."""
    i = torch.arange(n, device=device)
    flips = torch.zeros(n, n, dtype=torch.int64, device=device)
    d = 1
    while d < n:
        a = (i // d) % 4
        flips = flips + ((a[:, None] + a[None, :]) == 3).to(torch.int64)
        d *= 4
    return ((1 - 2 * (flips % 2)).to(torch.float32) / n ** 0.5).to(dtype)


def rotate_input(x, n):
    """The run-time rotation of a Linear's input (bf16 in, bf16 out, the products
    accumulated in float32 by the matmul): ``rotate_groups`` with the traced matrix."""
    return (x.unflatten(-1, (-1, n)) @ _hadamard_traced(n, x.device, x.dtype)).flatten(-2)


def rotate_groups(t, n, h=None):
    """``t`` (..., K) times the block-diagonal rotation: each run of ``n`` channels times
    ``hadamard_regular(n)``. For a weight (N, K) this is W·H per group of columns, and
    (x·H)(W·H)ᵀ = x·Wᵀ."""
    h = hadamard_regular(n, t.device, t.dtype) if h is None else h
    return (t.unflatten(-1, (-1, n)) @ h).flatten(-2)


def _linear_fake(x, weight, group, rotate=0):
    """A diagnosis (``fake=`` of ``parse_policy``, simulate only): the input, rotated by
    ``rotate_groups`` when ``rotate``, rounded to int8 with one scale per token and per
    ``group`` consecutive channels (``group`` = the width: per token; 0: not rounded),
    times the float32 ``weight`` (bf16 or dequantized int8 values; rotated the same way),
    in float32."""
    x2 = x.float()
    if rotate:
        x2 = rotate_groups(x2, rotate)
    if group:
        g = x2.unflatten(-1, (-1, group))
        g_scale = (g.abs().amax(dim=-1, keepdim=True) / 127).clamp(min=2.0 ** -30)
        x2 = ((g / g_scale).round().clamp(-127, 127) * g_scale).flatten(-2)
    return F.linear(x2, weight).to(torch.bfloat16)


FAKES = ("weight", "act", "w8a8", "wgroup")


def parse_fake(fake):
    """``kind[-gN][-rN]`` -> (kind, group or None, rotation or 0)."""
    kind, *options = fake.split("-")
    group, rotate = None, 0
    for option in options:
        if option[:1] == "g" and option[1:].isdigit() and group is None:
            group = int(option[1:])
        elif option[:1] == "r" and option[1:].isdigit() and not rotate and kind == "w8a8":
            rotate = int(option[1:])
        else:
            raise ValueError(f"fake {fake!r}")
    if kind not in FAKES or (kind == "weight" and group):
        raise ValueError(f"fake {fake!r}")
    if rotate:
        hadamard_regular(rotate)  # a power of 4
    return kind, group, rotate


def fake_tensors(weight, fake):
    """The ``(weight, scale)`` arguments of the diagnosis ``fake`` for a bf16 weight:
    ``weight``: int8 weights (per row), bf16 activations; ``act``: int8 activations
    (per token), bf16 weights; ``act-gN``: per token and N channels, bf16 weights;
    ``w8a8-gN``: per token and N channels, int8 weights per row; ``wgroup-gN``: int8
    weights per row and N columns, activations per token. ``-rN`` (``w8a8`` only): both
    sides rotated per N channels first (ConvRot, docs/convrot.md). The scale only carries
    the activation group width and the rotation, as its shape (so the graph is
    specialized on them)."""
    kind, group, rotate = parse_fake(fake)
    width = weight.shape[1]
    group = group or width
    if rotate:
        q, scale = quantize_rows(rotate_groups(weight.float(), rotate), chunk=2048)
        return (q.float() * scale.view(-1, 1)).contiguous(), torch.empty(group, rotate, device=weight.device)
    if kind == "weight":
        q, scale = quantize_rows(weight, chunk=2048)
        return (q.float() * scale.view(-1, 1)).contiguous(), torch.empty(0, device=weight.device)
    if kind == "act":
        return weight.float(), torch.empty(group, device=weight.device)
    if kind == "w8a8":
        q, scale = quantize_rows(weight, chunk=2048)
        return (q.float() * scale.view(-1, 1)).contiguous(), torch.empty(group, device=weight.device)
    if kind == "wgroup":
        q, scale = quantize_rows(weight.reshape(-1, group), chunk=2048 * (width // group))
        return (q.float() * scale.view(-1, 1)).reshape(weight.shape), torch.empty(width, device=weight.device)
    raise ValueError(fake)


def outlier_channels(amax, k):
    """The ``k`` input channels with the largest calibration maxima, ascending, int64."""
    return torch.topk(amax.float(), k).indices.sort().values.to(torch.int64)


def split_columns(weight, index):
    """(int8 weight with zeros in the ``index`` columns, its row scales over the other
    columns, the ``index`` columns in bf16)."""
    w = weight.float().index_fill(1, index.to(weight.device), 0)
    q, scale = quantize_rows(w, chunk=2048)
    return q, scale, weight.index_select(1, index.to(weight.device)).to(torch.bfloat16).contiguous()


def block_name(block):
    """The block's name in the checkpoint, from diffusers' ``layer_id`` numbering."""
    if not block.modulation:
        return f"context_refiner.{block.layer_id}"
    if block.layer_id >= 1000:
        return f"noise_refiner.{block.layer_id - 1000}"
    return f"layers.{block.layer_id}"


# SmoothQuant groups: the Linears that read one activation, and where 1/s is folded.
GROUPS = {"qkv": ("attention.to_q", "attention.to_k", "attention.to_v"),
          "out": ("attention.to_out.0",),
          "ffn": ("feed_forward.w1", "feed_forward.w3"),
          "w2": ("feed_forward.w2",)}


SHORT = {"q": "attention.to_q", "k": "attention.to_k", "v": "attention.to_v", "out": "attention.to_out.0",
         "w1": "feed_forward.w1", "w3": "feed_forward.w3", "w2": "feed_forward.w2"}
LAYERS = 30


def parse_policy(text):
    """``linears=q,k;layers=0-4,29;refiners=0;outliers=32`` -> spec dict (every key
    optional: all seven Linears, all 30 layers, the refiners quantized, ``w2`` not
    decomposed)."""
    spec = {}
    for part in filter(None, (text or "").split(";")):
        key, _, value = part.partition("=")
        if key == "linears":
            spec["linears"] = [SHORT.get(v, v) for v in value.split(",") if v]
        elif key == "layers":
            layers = []
            for item in filter(None, value.split(",")):
                a, _, b = item.partition("-")
                layers += list(range(int(a), int(b or a) + 1))
            spec["layers"] = layers
        elif key == "refiners":
            spec["refiners"] = value not in ("0", "no", "false")
        elif key == "outliers":
            spec["outliers"] = int(value)
        elif key == "fake":
            parse_fake(value)
            spec["fake"] = value
        elif key == "act_group":  # a run-time choice (docs/group-scales.md), not the file's
            spec["act_group"] = int(value)
        elif key == "kitchen":  # a run-time choice: comfy-kitchen's fused Linear (docs/convrot.md)
            spec["kitchen"] = value not in ("0", "no", "false")
        elif key == "rotate":  # the file's (convert_int8.py --rotate, docs/convrot.md)
            spec["rotate"] = int(value)
            hadamard_regular(spec["rotate"])
        elif key == "fake_on":
            spec["fake_on"] = [SHORT.get(v, v) for v in value.split(",") if v]
        else:
            raise ValueError(f"policy key {key!r}")
    return spec


def policy_from(spec):
    """``policy(name, linear)`` of a spec dict (``parse_policy``); None: everything int8."""
    spec = spec or {}
    linears = set(spec["linears"]) if spec.get("linears") is not None else set(INT8_LINEARS)
    layers = set(spec["layers"]) if spec.get("layers") is not None else set(range(LAYERS))
    refiners = spec.get("refiners", True)

    def policy(name, linear):
        if linear not in linears:
            return False
        if name.startswith("layers."):
            return int(name.split(".")[1]) in layers
        return refiners

    return policy


def smoothing_scales(act_amax, weights, alpha):
    """Per group, s_j = max|X_j|^alpha / max|W_j|^(1 - alpha), W over the group's Linears.

    ``act_amax``: group -> (channels,) float32 activation maxima; ``weights``: inner name
    -> weight (rows, channels), or its column maxima (channels,). Channels never seen
    active keep s = 1."""
    scales = {}
    for group, amax in act_amax.items():
        columns = []
        for name in GROUPS[group]:
            w = weights[name].float().abs()
            columns.append(w.amax(dim=0) if w.dim() == 2 else w)
        w = torch.stack(columns).amax(dim=0)
        a = amax.float().to(w.device)
        s = (a.clamp(min=1e-5) ** alpha) / (w.clamp(min=1e-5) ** (1 - alpha))
        s = torch.where(a > 0, s, torch.ones_like(s)).clamp(1e-4, 1e4)
        scales[group] = s
    return scales


def smooth_one(name, tensor, scales):
    """One tensor of a block with the smoothing folded in, float32 (see ``smooth``)."""
    t = tensor.float()
    if name == "attention_norm1" and "qkv" in scales:
        return t / scales["qkv"]
    if name == "ffn_norm1" and "ffn" in scales:
        return t / scales["ffn"]
    for group, members in GROUPS.items():
        if name in members and group in scales:
            t = t * scales[group].view(1, -1)
    if name == "attention.to_v" and "out" in scales:
        t = t / scales["out"].view(-1, 1)
    if name == "feed_forward.w3" and "w2" in scales:
        t = t / scales["w2"].view(-1, 1)
    return t


def smooth(tensors, scales):
    """The block's tensors with the smoothing folded in, float32.

    ``tensors``: inner name -> tensor (the seven Linears' weights and the norms, e.g.
    ``attention.to_q`` and ``attention_norm1``); returns the same names. q, k, v read
    ``rms(x) * norm1 (* modulation)``: 1/s goes into ``attention_norm1``, s into their
    columns. ``to_out`` reads the attention output, linear in v: 1/s into v's rows.
    w1, w3: ``ffn_norm1``. w2 reads ``silu(w1 h) * w3 h``: 1/s into w3's rows."""
    return {name: smooth_one(name, value, scales) for name, value in tensors.items()}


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


def make_block_function(heads, eps, qk_eps, mode, attention=None, real_rope=False, observe=None, act_group=0,
                        rotate=0, kitchen=False):
    """The computation of one modulated ``ZImageTransformerBlock`` (diffusers 0.43, no
    per-token modulation) as a function of its inputs and weights. Each Linear is W8A8
    when its scale is given, bf16 when it is None (``mode`` is kept for the callers).
    ``observe(group, x)``, eager only: called with each Linear group's input.

    ``attention(q, k, v, mask)``: q, k, v of shape (batch, heads, tokens, head_dim);
    default ``F.scaled_dot_product_attention``, as diffusers' native backend calls it.
    ``real_rope``: ``freqs_cis`` is given as ``view_as_real(freqs_cis)`` and the rotation
    is computed with real numbers (``_rope_real``).
    ``act_group``: the int8 Linears take one activation scale per token and per that many
    input channels (``group_gemm``, docs/group-scales.md) instead of one per token.
    ``rotate``: the int8 Linears' weights were rotated per that many input channels
    (``convert_int8.py --rotate``, ConvRot, docs/convrot.md): their input is rotated the
    same way first (``rotate_input``). ``kitchen``: with ``rotate``, comfy-kitchen's fused
    rotate, quantize and int8 GEMM instead (``zimage_consumer.kitchen``, optional)."""
    rope = _rope_real if real_rope else _rope
    linear = _linear
    if act_group:
        from zimage_consumer import group_gemm
        if act_group != group_gemm.GROUP:
            raise ValueError(f"act_group {act_group}: only {group_gemm.GROUP}")

        def linear(x, weight, scale, index=None, outlier=None):
            if scale is not None and index is None and weight.dtype == torch.int8:
                return group_gemm.linear_w8a8_group(x, weight, scale)
            return _linear(x, weight, scale, index, outlier)
    if rotate:
        hadamard_regular(rotate)  # a power of 4
    if kitchen:
        if not rotate or act_group:
            raise ValueError("kitchen: with rotate, without act_group")
        from zimage_consumer import kitchen as _kitchen
        _kitchen.register()
        plain = linear

        def linear(x, weight, scale, index=None, outlier=None):
            if scale is not None and index is None and weight.dtype == torch.int8:
                return _kitchen.linear(x, weight, scale, rotate)
            return plain(x, weight, scale, index, outlier)
    base = linear

    def rotated(w, s, i=None):  # the input rotated here (comfy-kitchen rotates its own)
        return rotate and not kitchen and s is not None and i is None and w.dtype == torch.int8

    def prepare(x, *linears):
        """The input rotated once for the Linears that read it (None: none rotated)."""
        return rotate_input(x, rotate) if any(rotated(*args) for args in linears) else None

    def linear(x, xr, weight, scale, index=None, outlier=None):
        return base(xr if rotated(weight, scale, index) else x, weight, scale, index, outlier)
    see = observe or (lambda group, x: None)
    attend = attention or (lambda q, k, v, mask: F.scaled_dot_product_attention(q, k, v, attn_mask=mask))

    def block(x, attn_mask, freqs_cis, adaln_input,
              n_attn1, n_q, n_k, n_attn2, n_ffn1, n_ffn2, ada_w, ada_b,
              wq, sq, wk, sk, wv, sv, wo, so, w1, s1, w3, s3, w2, s2, i2=None, o2=None):
        modulated = adaln_input is not None  # the context refiner has no modulation
        if modulated:
            mod = F.linear(adaln_input, ada_w, ada_b)
            scale_msa, gate_msa, scale_mlp, gate_mlp = mod.unsqueeze(1).chunk(4, dim=2)
            gate_msa, gate_mlp = gate_msa.tanh(), gate_mlp.tanh()
            scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp

        h = _rms(x, n_attn1, eps)
        if modulated:
            h = h * scale_msa
        see("qkv", h)
        hr = prepare(h, (wq, sq), (wk, sk), (wv, sv))
        q = linear(h, hr, wq, sq).unflatten(-1, (heads, -1))
        k = linear(h, hr, wk, sk).unflatten(-1, (heads, -1))
        v = linear(h, hr, wv, sv).unflatten(-1, (heads, -1))
        q, k = _rms(q, n_q, qk_eps), _rms(k, n_k, qk_eps)
        if freqs_cis is not None:
            q, k = rope(q, freqs_cis), rope(k, freqs_cis)
        dtype = q.dtype
        mask = attn_mask[:, None, None, :] if attn_mask is not None and attn_mask.ndim == 2 else attn_mask
        out = attend(q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3), mask)
        out = out.permute(0, 2, 1, 3).flatten(2, 3).to(dtype)
        see("out", out)
        attn_out = _rms(linear(out, prepare(out, (wo, so)), wo, so), n_attn2, eps)
        x = x + gate_msa * attn_out if modulated else x + attn_out

        h = _rms(x, n_ffn1, eps)
        if modulated:
            h = h * scale_mlp
        see("ffn", h)
        hr = prepare(h, (w1, s1), (w3, s3))
        gated = F.silu(linear(h, hr, w1, s1)) * linear(h, hr, w3, s3)
        see("w2", gated)
        ff = _rms(linear(gated, prepare(gated, (w2, s2, i2)), w2, s2, i2, o2), n_ffn2, eps)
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


# Inductor's warnings that say nothing wrong about these blocks, kept out of the server's
# console (start.bat's window): on a GPU with fewer than 68 SMs (the laptop's has 30),
# inductor warns at every graph that max_autotune_gemm is off. It keeps cuBLAS for the
# bf16 GEMMs, and ConvRot's int8 products are torch._int_mm anyway.
QUIET_WARNINGS = ("Not enough SMs to use max_autotune_gemm",)


class _Quiet(logging.Filter):
    """Drops the warnings of ``QUIET_WARNINGS``, each logged once at INFO instead."""

    def __init__(self):
        super().__init__()
        self.seen = set()

    def filter(self, record):
        message = record.getMessage()
        for text in QUIET_WARNINGS:
            if text in message:
                if text not in self.seen:
                    self.seen.add(text)
                    logging.getLogger("zimage_consumer").info("inductor (harmless here): %s", message)
                return False
        return True


def quiet_inductor():
    """Installs the filter on inductor's logger (once)."""
    logger = logging.getLogger("torch._inductor.utils")
    if not any(isinstance(f, _Quiet) for f in logger.filters):
        logger.addFilter(_Quiet())


def mark_tokens(x, freqs):
    """The token dimension of a block's inputs marked dynamic for dynamo, from MIN_ROWS
    to MAX_TOKENS: the compiled graph then serves every token count in that range."""
    import torch._dynamo
    torch._dynamo.mark_dynamic(x, 1, min=MIN_ROWS, max=MAX_TOKENS)
    if freqs is not None:
        torch._dynamo.mark_dynamic(freqs, 1, min=MIN_ROWS, max=MAX_TOKENS)


def describe_input(t):
    """What dynamo guards of a compiled call's input, besides its values: shape, strides,
    dtype, device, whether it is a Parameter, needs a gradient, or is an inference
    tensor. None stays None. ``make_input`` builds a tensor that passes the same guards."""
    if t is None:
        return None
    return {"shape": list(t.shape), "stride": list(t.stride()), "dtype": str(t.dtype).removeprefix("torch."),
            "device": t.device.type, "parameter": isinstance(t, torch.nn.Parameter),
            "requires_grad": bool(t.requires_grad), "inference": bool(t.is_inference())}


def make_input(spec, device=None):
    """A zero-filled tensor as ``describe_input`` described it (None for None)."""
    if spec is None:
        return None
    dtype = getattr(torch, spec["dtype"])
    with torch.inference_mode(spec["inference"]):
        t = torch.empty_strided(spec["shape"], spec["stride"], dtype=dtype, device=device or spec["device"])
        t.zero_()
        if spec["parameter"]:
            t = torch.nn.Parameter(t, requires_grad=spec["requires_grad"])
    return t


class CompiledBlocks:
    """One compiled block function for every modulated transformer block of a model.

    ``prepare(blocks)`` before the runtime builds its weight units: in ``w8a8`` mode the
    Linears the ``policy`` quantizes get an int8 weight and a float32 ``weight_scale``
    parameter (meta placeholders, as the runtime builds every parameter), so the units
    stream the converted file's tensors. ``install(blocks)`` after: each modulated
    block's ``forward`` becomes a call of the shared compiled function with that block's
    tensors, read at call time (the hooks have bound them by then).

    The context refiners (no modulation; they run once per image, on the caption
    tokens) are not compiled: their token count changes with every caption length. In
    ``w8a8`` mode they are quantized too, so that every streamed block, and so every
    slot, has the 8-bit size, and run the same function eagerly; in ``bf16`` mode they
    stay diffusers' own blocks.

    ``policy(name, linear)``: whether the block ``name`` (``layers.3``) quantizes the
    Linear ``linear`` (``attention.to_q``); default all of them in ``w8a8``. Measurement
    options: ``simulate`` (bf16 weights, smoothed by ``smoothing[name][group]`` and
    quantized before each call), ``probe`` (each block also runs in bf16 on the same
    input: ``probes`` holds the error of the quantized update), ``calibrate`` (bf16,
    eager: ``amax[name][group]`` holds the per-channel maxima of each Linear group's
    input).

    ``compiles`` counts the graphs inductor compiled; ``cache_keys`` lists the keys its
    caches looked them up under (their files in the inductor's cache); ``seconds`` the
    time spent in calls that compiled (dynamo and inductor, the first run included).

    ``spec``: what the process's first compiled call was given (``describe_input`` of
    each input, the block's heads and norms' eps; False when it could not be read).
    ``warm(spec)`` calls the function once
    with zero inputs built from it, before any image: dynamo traces and inductor loads
    the graph from its cache, and the kernels load, then the first image finds them
    (docs/performance.md#the-warm-up-at-start)."""

    def __init__(self, mode="bf16", sage=False, recompile_limit=64, real_rope=True, policy=None,
                 simulate=False, smoothing=None, probe=False, calibrate=False, outliers=None, outlier_k=0,
                 act_group=0, rotate=0, kitchen=False, dynamic=True):
        if mode not in MODES:
            raise ValueError(mode)
        if (simulate or probe) and mode != "w8a8":
            raise ValueError("simulate and probe are W8A8 measurements")
        self.mode, self.sage, self.real_rope = mode, sage, real_rope
        self.act_group = act_group  # docs/group-scales.md
        self.rotate = rotate  # the file's rotation (docs/convrot.md)
        self.kitchen = kitchen  # comfy-kitchen's fused ConvRot Linear (optional)
        self.recompile_limit = recompile_limit
        # One graph for every token count (the token dimension marked dynamic), or one per
        # token count (``dynamic=False``, 0.2.0 before its prompt fix).
        self.dynamic = dynamic
        self.policy = policy or (lambda name, linear: mode == "w8a8")
        self.simulate, self.smoothing, self.probe, self.calibrate = simulate, smoothing or {}, probe, calibrate
        # Decomposed w2: block name -> outlier channels (simulate), or their count in the file.
        self.outliers, self.outlier_k = outliers or {}, outlier_k
        self.fake = None  # simulate: the diagnosis of fake_tensors for the quantized Linears
        self.fake_on = None  # ... of these Linears only (None: all)
        self._device_outliers = {}
        self.function = None
        self.eager_function = None  # the context refiners' (w8a8)
        self.compiles = 0
        self.cache_keys = []  # the inductor's cache keys its graphs were looked up under (precompile.cache_keys)
        self.seconds = 0.0
        # The compiled calls that returned (``report``, tools/compiled_probe.py): a call that
        # raised is not one. Whether the graph is loaded is ``graph_loaded``.
        self.calls = 0
        # The compiled graph is loaded in this process: the inductor returned it (compiled,
        # or loaded from its cache) to dynamo, before it first runs. A call that raises
        # afterwards (out of memory in its kernels: an image's, or the warm-up's) leaves it
        # loaded, and its RAM held (``Engine._graph_loaded``: 0.2.0's external review 7).
        self.graph_loaded = False
        self.eager_calls = 0  # per-token modulation or no modulation: diffusers' own forward
        self.shapes = {}  # tokens -> calls
        self.patterns = set()  # the int8/bf16 patterns of the Linears seen
        self.probes = []  # (block name, tokens, error of the update)
        self.amax = {}  # block name -> group -> per-channel maxima
        self._device_scales = {}
        self._current = None
        # ``keep_inputs``: the last compiled call's inputs are kept (``last_inputs``), so
        # that ``check_tokens`` can call the same graph at other token counts.
        self.keep_inputs = False
        self.last_inputs = None
        self.spec = None

    def prepare(self, blocks):
        if self.mode != "w8a8" or self.simulate:
            return
        for block in blocks:
            name = block_name(block)
            for linear_name in INT8_LINEARS:
                if not self.policy(name, linear_name):
                    continue
                linear, _ = _owner(block, linear_name + ".weight")
                n, k = linear.weight.shape
                linear._parameters["weight"] = torch.nn.Parameter(
                    torch.empty(n, k, dtype=torch.int8, device="meta"), requires_grad=False)
                linear._parameters["weight_scale"] = torch.nn.Parameter(
                    torch.empty(n, dtype=torch.float32, device="meta"), requires_grad=False)
                if linear_name == "feed_forward.w2" and self.outlier_k:
                    linear._parameters["outlier_index"] = torch.nn.Parameter(
                        torch.empty(self.outlier_k, dtype=torch.int64, device="meta"), requires_grad=False)
                    linear._parameters["weight_outlier"] = torch.nn.Parameter(
                        torch.empty(n, self.outlier_k, dtype=torch.bfloat16, device="meta"), requires_grad=False)

    @staticmethod
    def shape_of(block):
        """The block function's constants: heads and the norms' eps."""
        attention = block.attention
        return {"heads": attention.heads, "eps": block.attention_norm1.eps, "qk_eps": attention.norm_q.eps}

    def _compile(self, block=None, shape=None):
        import torch._dynamo
        from torch._inductor.compile_fx import compile_fx

        quiet_inductor()
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, self.recompile_limit)
        torch._dynamo.config.accumulated_recompile_limit = max(
            torch._dynamo.config.accumulated_recompile_limit, 8 * self.recompile_limit)
        shape = shape or self.shape_of(block)
        function = make_block_function(shape["heads"], shape["eps"], shape["qk_eps"], self.mode,
                                       sage_attention() if self.sage else None, self.real_rope,
                                       act_group=self.act_group, rotate=self.rotate, kitchen=self.kitchen)

        def backend(graph, example_inputs):
            from .precompile import cache_keys
            self.compiles += 1
            # The keys the inductor's caches look this graph up under: they name its files
            # in the cache, and nothing else there stands for it (precompile.graph_entries).
            with cache_keys() as keys:
                compiled = compile_fx(graph, example_inputs)
            self.cache_keys.extend(keys)
            self.graph_loaded = True
            return compiled

        self.function = torch.compile(function, backend=backend, dynamic=False, fullgraph=False)

    def tensors(self, block, bf16=False):
        """The block's tensors in the function's argument order (bound by the hooks).
        ``bf16``: the simulated block's unquantized, unsmoothed tensors."""
        if self.simulate and not bf16:
            return self._simulated(block)
        values = [getattr(*_owner(block, name + ".weight")) for name in NORMS]
        if block.modulation:
            values += [block.adaLN_modulation[0].weight, block.adaLN_modulation[0].bias]
        else:
            values += [None, None]
        for name in INT8_LINEARS:
            linear, _ = _owner(block, name + ".weight")
            values += [linear.weight, getattr(linear, "weight_scale", None)]
        if not bf16:
            w2 = block.feed_forward.w2
            values += [getattr(w2, "outlier_index", None), getattr(w2, "weight_outlier", None)]
        return values

    def _simulated(self, block):
        name = block_name(block)
        raw = {n: getattr(*_owner(block, n + ".weight")) for n in NORMS + INT8_LINEARS}
        scales = {}
        if self.smoothing.get(name):
            if name not in self._device_scales:
                self._device_scales[name] = {g: v.to(raw["attention_norm1"].device, torch.float32)
                                             for g, v in self.smoothing[name].items()}
            scales = self._device_scales[name]
        values = [smooth_one(n, raw[n], scales).to(torch.bfloat16) if scales else raw[n] for n in NORMS]
        if block.modulation:
            values += [block.adaLN_modulation[0].weight, block.adaLN_modulation[0].bias]
        else:
            values += [None, None]
        split = [None, None]
        for linear in INT8_LINEARS:
            weight = smooth_one(linear, raw[linear], scales) if scales else raw[linear]
            if self.policy(name, linear) and linear == "feed_forward.w2" and name in self.outliers:
                if name not in self._device_outliers:
                    self._device_outliers[name] = self.outliers[name].to(weight.device)
                index = self._device_outliers[name]
                q, scale, outlier = split_columns(weight, index)
                values += [q, scale]
                split = [index, outlier]
            elif self.policy(name, linear) and self.fake and (self.fake_on is None or linear in self.fake_on):
                values += list(fake_tensors(weight, self.fake))
            elif self.policy(name, linear):
                values += list(quantize_rows(weight, chunk=2048))
            else:
                values += [weight.to(torch.bfloat16), None]
            del weight
        return values + split

    def install(self, blocks):
        for block in blocks:
            original = type(block).forward
            if not block.modulation:
                if self.mode == "w8a8" or self.calibrate:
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
                if self.calibrate:
                    return self.eager(block, x, attn_mask, freqs_cis, adaln_input)
                return self(block, x, attn_mask, freqs_cis, adaln_input)

            block.forward = forward

    def __call__(self, block, x, attn_mask, freqs_cis, adaln_input):
        if self.function is None:
            self._compile(block)
        self.shapes[x.shape[1]] = self.shapes.get(x.shape[1], 0) + 1
        before = self.compiles
        started = time.perf_counter()
        if self.real_rope and freqs_cis is not None and freqs_cis.is_complex():
            freqs_cis = torch.view_as_real(freqs_cis)  # a view, outside the graph: no complex input
        if self.dynamic:
            mark_tokens(x, freqs_cis)
        tensors = self.tensors(block)
        self.patterns.add(tuple(t is None for t in tensors[9::2]))
        if self.keep_inputs:
            self.last_inputs = (x, attn_mask, freqs_cis, adaln_input, tensors)
        if self.spec is None:
            try:  # for the warm-up only: never fails an image
                self.spec = {**self.shape_of(block), "mode": self.mode, "dynamic": self.dynamic,
                             "inputs": [describe_input(t) for t in (x, attn_mask, freqs_cis, adaln_input, *tensors)]}
            except Exception:
                self.spec = False  # not recorded, not tried again
        try:
            out = self.function(x, attn_mask, freqs_cis, adaln_input, *tensors)
        except torch.OutOfMemoryError:
            raise  # the budget's, not the compiled function's
        except Exception as error:
            # Marked as the compiled block's: a Triton error raised when a kernel first runs
            # or autotunes (after inductor returned) comes from triton.* or as a RuntimeError,
            # not from dynamo or inductor (Engine._compile_failed).
            try:
                error.zic_compiled_block = True
            except AttributeError:
                pass
            raise
        self.calls += 1
        if self.probe:
            reference = self.function(x, attn_mask, freqs_cis, adaln_input, *self.tensors(block, bf16=True))
            update = (reference.float() - x.float()).norm()
            error = (out.float() - reference.float()).norm() / update.clamp(min=1e-30)
            self.probes.append((block_name(block), x.shape[1], error))
        if self.compiles != before:
            if out.is_cuda:  # the compile's time includes its first run (on the CPU, nothing to wait for)
                torch.cuda.synchronize()
            self.seconds += time.perf_counter() - started
        return out

    def copy_kept_inputs(self):
        """The kept inputs replaced by copies of their own, so that the runtime's buffers
        they are views of can be freed. Each copy keeps what dynamo guards besides the
        shapes: its type (a weight bound as a Parameter stays one) and whether it is an
        inference tensor (made in inference mode, as the pipeline's activations are)."""
        def copy(t):
            if t is None:
                return None
            with torch.inference_mode(t.is_inference()):
                c = t.clone()
                if isinstance(t, torch.nn.Parameter):
                    c = torch.nn.Parameter(c, requires_grad=t.requires_grad)
            return c

        x, attn_mask, freqs, adaln_input, tensors = self.last_inputs
        self.last_inputs = (copy(x), copy(attn_mask), copy(freqs), copy(adaln_input), [copy(t) for t in tensors])

    def check_tokens(self, counts):
        """Call the compiled function at each of ``counts`` tokens, with inputs laid out as
        the last compiled call's (``keep_inputs``; zeros for the token dimension's inputs,
        the same weights): a count the graph does not serve compiles here, not at an image.
        Returns the graphs compiled (0 when one dynamic graph serves them all)."""
        if self.last_inputs is None:
            raise RuntimeError("no compiled call kept: set keep_inputs before an image")
        x, attn_mask, freqs, adaln_input, tensors = self.last_inputs
        if attn_mask is not None:
            raise NotImplementedError("an attention mask follows the token count: not checked")
        before = self.compiles
        with torch.inference_mode():
            for count in counts:
                with torch.inference_mode(x.is_inference()):  # as the kept input was made
                    x_new = x.new_zeros((x.shape[0], count, *x.shape[2:]))
                with torch.inference_mode(freqs is not None and freqs.is_inference()):
                    freqs_new = None if freqs is None else freqs.new_zeros((freqs.shape[0], count, *freqs.shape[2:]))
                if self.dynamic:
                    mark_tokens(x_new, freqs_new)
                self.function(x_new, None, freqs_new, adaln_input, *tensors)
                del x_new, freqs_new
        if x.is_cuda:
            torch.cuda.synchronize()
        return self.compiles - before

    def warm(self, spec, device=None):
        """Call the compiled function once with zero inputs built from ``spec`` (the
        ``spec`` of an earlier process's first call): the graph loads from inductor's cache
        and its kernels load here, not at the first image. Returns the graphs compiled or
        loaded (1 when the cache served it; it also counts a cold compile). ValueError when
        ``spec`` is for another mode or token handling: a call that would not pass the
        real call's guards is not made."""
        if spec.get("mode") != self.mode or spec.get("dynamic") != self.dynamic:
            raise ValueError(f"the recorded call is for {spec.get('mode')} (dynamic {spec.get('dynamic')}), "
                             f"these blocks are {self.mode} (dynamic {self.dynamic})")
        if self.function is None:
            self._compile(shape=spec)
        before = self.compiles
        started = time.perf_counter()
        with torch.inference_mode():
            inputs = [make_input(s, device) for s in spec["inputs"]]
            x, attn_mask, freqs, adaln_input, *tensors = inputs
            if self.dynamic:
                mark_tokens(x, freqs)
            self.function(x, attn_mask, freqs, adaln_input, *tensors)
            if x.is_cuda:
                torch.cuda.synchronize()
        del inputs, x, attn_mask, freqs, adaln_input, tensors
        if self.compiles != before:
            self.seconds += time.perf_counter() - started
        return self.compiles - before

    def _observe(self, group, x):
        amax = x.detach().abs().reshape(-1, x.shape[-1]).amax(dim=0).float()
        stats = self.amax.setdefault(self._current, {})
        stats[group] = amax if group not in stats else torch.maximum(stats[group], amax)

    def eager(self, block, x, attn_mask, freqs_cis, adaln_input=None):
        if self.eager_function is None:
            attention = block.attention
            self.eager_function = make_block_function(attention.heads, block.attention_norm1.eps,
                                                      attention.norm_q.eps, self.mode,
                                                      observe=self._observe if self.calibrate else None,
                                                      act_group=self.act_group, rotate=self.rotate,
                                                      kitchen=self.kitchen)
        self.eager_calls += 1
        self._current = block_name(block)
        return self.eager_function(x, attn_mask, freqs_cis, adaln_input, *self.tensors(block))

    def report(self):
        return {"mode": self.mode, "sage": self.sage, "real_rope": self.real_rope, "compiles": self.compiles,
                "compile_seconds": round(self.seconds, 2), "calls": self.calls, "eager_calls": self.eager_calls,
                "tokens": {str(k): v for k, v in sorted(self.shapes.items())},
                "patterns": len(self.patterns), "simulate": self.simulate, "smoothed_blocks": len(self.smoothing),
                "outlier_blocks": len(self.outliers), "outlier_k": self.outlier_k, "act_group": self.act_group, "rotate": self.rotate,
                "kitchen": self.kitchen}
