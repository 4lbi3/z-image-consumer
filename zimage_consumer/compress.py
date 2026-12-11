"""Lossless compression of bf16 weights, decoded on the GPU (exact mode).

The idea is DFloat11's (arXiv 2504.11651): in trained bf16 weights the 8 exponent
bits carry about 2.6 bits of information, while the sign and the 7 mantissa bits
are close to random. Each bf16 value is split into

* one raw byte, sign and mantissa: ``sign << 7 | mantissa``;
* its exponent, entropy coded with a canonical Huffman code of at most
  ``MAX_CODE_BITS`` bits, one code per tensor.

The format and the kernel are our own, simpler than DFloat11's: the decoder needs
one 4096-entry lookup table in shared memory, and every value is rebuilt from its
own bytes, so the output is the source tensor bit for bit by construction.

Format ``FORMAT`` of one tensor of ``n`` elements (row-major order):

* the elements are split into tiles of ``TILE = THREADS * GROUPS * GROUP``, one CUDA
  block each. Thread ``t`` of the block owns the groups of ``GROUP`` consecutive
  elements that start at ``tile * TILE + (i * THREADS + t) * GROUP``, ``i < GROUPS``:
  the warp's writes are contiguous, 8 bytes per thread;
* each thread has its own bit stream, the codes of its exponents in order, least
  significant bit first. The streams follow one another with no padding.

Stored as five tensors (``PARTS``), next to each other in the file:

* ``lut``: int16[4096], ``symbol | length << 8``, indexed by the next 12 bits;
* ``tiles``: int64 per tile, the bit where the tile's first stream starts;
* ``lengths``: int16 (read unsigned) per stream, its length in bits; the kernel
  adds them up within the block to find where each stream starts;
* ``words``: int32, the streams, plus ``PADDING_WORDS`` zero words;
* ``sm``: uint8, the sign and mantissa bytes, in the tensor's own shape.

Overhead beyond the code itself: 16 bits per 256 values for the stream lengths
(0.0625 bits per value), 64 bits per tile and the 8 KiB table.

The kernel is compiled at run time with NVRTC, which ships with PyTorch on Linux and
Windows, through PyTorch's private ``torch.cuda._compile_kernel``: ``kernel()`` is
the only place that touches it, and says so clearly when it is missing or fails.
"""

from dataclasses import dataclass
import heapq
import threading

import numpy as np
import torch

FORMAT = "zic-lossless-bf16/1"
MAX_CODE_BITS = 12
LUT_SIZE = 1 << MAX_CODE_BITS
THREADS = 256  # CUDA block size; one bit stream per thread per tile
GROUPS = 64  # groups per thread stream
GROUP = 4  # consecutive elements per group (one 8-byte write)
SYMBOLS = GROUPS * GROUP  # exponents per stream
TILE = THREADS * SYMBOLS
PADDING_WORDS = 2  # a thread refills its bit buffer at most one word past its stream
PARTS = ("lut", "tiles", "lengths", "words", "sm")
SUFFIX = ".lossless."  # a compressed tensor X is stored as X.lossless.<part>


class CodecUnavailable(RuntimeError):
    """The GPU decoder cannot be built in this PyTorch (no NVRTC through torch)."""


# ---- code construction ---------------------------------------------------------------


def limited_lengths(counts, limit=MAX_CODE_BITS):
    """Optimal prefix-code lengths with no code longer than ``limit`` (package-merge).

    ``counts``: occurrences of each of the 256 symbols. Absent symbols get length 0.
    A single present symbol gets length 1 (the decoder still needs one bit to step on).
    """
    counts = [int(c) for c in counts]
    present = [s for s, c in enumerate(counts) if c > 0]
    lengths = [0] * len(counts)
    if not present:
        return lengths
    if len(present) == 1:
        lengths[present[0]] = 1
        return lengths
    if len(present) > (1 << limit):
        raise ValueError(f"{len(present)} symbols do not fit in codes of {limit} bits")
    leaves = sorted((counts[s], (s,)) for s in present)
    # Package-merge: each list item is (weight, symbols with multiplicity).
    current = list(leaves)
    for _ in range(limit - 1):
        packages = [(current[i][0] + current[i + 1][0], current[i][1] + current[i + 1][1])
                    for i in range(0, len(current) - 1, 2)]
        current = list(heapq.merge(leaves, packages, key=lambda item: item[0]))
    for _, symbols in current[:2 * len(present) - 2]:
        for s in symbols:
            lengths[s] += 1
    return lengths


def canonical_codes(lengths):
    """Canonical Huffman codes (MSB first) for the given lengths."""
    order = sorted((length, s) for s, length in enumerate(lengths) if length > 0)
    codes = [0] * len(lengths)
    code, previous = 0, 0
    for length, s in order:
        code <<= length - previous
        codes[s] = code
        code += 1
        previous = length
    return codes


def _reverse(value, bits):
    out = 0
    for _ in range(bits):
        out = out << 1 | value & 1
        value >>= 1
    return out


def build_lut(lengths):
    """Decoding table: the next ``MAX_CODE_BITS`` bits of the stream (LSB first) -> symbol | length << 8."""
    codes = canonical_codes(lengths)
    lut = np.zeros(LUT_SIZE, dtype=np.uint16)
    for s, length in enumerate(lengths):
        if length == 0:
            continue
        reversed_code = _reverse(codes[s], length)
        lut[reversed_code::1 << length] = s | length << 8
    return lut


# ---- encoder -------------------------------------------------------------------------


@dataclass
class Compressed:
    """One compressed tensor: the parts of the module docstring, as CPU tensors."""

    lut: torch.Tensor  # int16[LUT_SIZE]
    tiles: torch.Tensor  # int64[tiles]
    lengths: torch.Tensor  # int16[streams]
    words: torch.Tensor  # int32
    sm: torch.Tensor  # uint8, the source tensor's shape

    @property
    def numel(self):
        return self.sm.numel()

    @property
    def shape(self):
        return tuple(self.sm.shape)

    @property
    def nbytes(self):
        return sum(getattr(self, part).nbytes for part in PARTS)

    def parts(self):
        return {part: getattr(self, part) for part in PARTS}


def split(tensor):
    """Exponents (int64) and sign-mantissa bytes (uint8) of a bf16 tensor, flattened."""
    if tensor.dtype != torch.bfloat16:
        raise TypeError(f"only bf16 tensors are compressed, not {tensor.dtype}")
    bits = tensor.detach().contiguous().view(-1).view(torch.int16).to(torch.int32) & 0xFFFF
    exponent = (bits >> 7) & 0xFF
    sm = ((bits >> 8) & 0x80) | (bits & 0x7F)
    return exponent.to(torch.int64), sm.to(torch.uint8)


def _stream_order(values, fill):
    """Values in stream order: [streams, SYMBOLS], padded with ``fill`` to whole tiles."""
    n = values.numel()
    tiles = -(-n // TILE)
    padded = torch.full((tiles * TILE,), fill, dtype=values.dtype)
    padded[:n] = values
    # Element (tile, group i, thread t, j) -> stream (tile, t), symbol (i, j).
    return padded.view(tiles, GROUPS, THREADS, GROUP).transpose(1, 2).reshape(tiles * THREADS, SYMBOLS)


def _element_order(streams, n):
    """Inverse of ``_stream_order``: [streams, SYMBOLS] back to the n elements."""
    tiles = streams.shape[0] // THREADS
    return streams.view(tiles, THREADS, GROUPS, GROUP).transpose(1, 2).reshape(-1)[:n]


def encode(tensor):
    """Compress a bf16 tensor (on the CPU; any shape, read in row-major order)."""
    tensor = tensor.cpu()
    exponent, sm = split(tensor)
    n = exponent.numel()
    lengths = limited_lengths(torch.bincount(exponent, minlength=256).tolist())
    codes = canonical_codes(lengths)
    reversed_codes = torch.tensor([_reverse(c, l) for c, l in zip(codes, lengths)], dtype=torch.int64)
    length_of = torch.tensor(lengths, dtype=torch.int64)

    symbol = _stream_order(exponent, -1)
    valid = symbol >= 0
    symbol = symbol.clamp(min=0)
    length = torch.where(valid, length_of[symbol], 0)
    code = torch.where(valid, reversed_codes[symbol], 0)
    stream_bits = length.sum(1)
    stream_start = torch.cumsum(stream_bits, 0) - stream_bits
    tiles = stream_start[::THREADS].contiguous()
    total_bits = int(stream_bits.sum())
    total_words = -(-total_bits // 32) + PADDING_WORDS
    flat = length.reshape(-1)
    position = torch.cumsum(flat, 0) - flat
    keep = valid.reshape(-1)
    position, code = position[keep], code.reshape(-1)[keep]
    shifted = code << (position & 31)  # at most 31 + 12 bits: no overflow in int64
    word = position >> 5
    out = torch.zeros(total_words + 1, dtype=torch.int64)
    # The codes never share a bit, so adding them is the same as OR-ing them.
    out.index_add_(0, word, shifted & 0xFFFFFFFF)
    out.index_add_(0, word + 1, shifted >> 32)
    words = out[:total_words].to(torch.int32)  # wraps to the same 32 bits
    return Compressed(lut=torch.from_numpy(build_lut(lengths).view(np.int16)), tiles=tiles,
                      lengths=stream_bits.to(torch.int16), words=words, sm=sm.view(tensor.shape))


def decode_cpu(compressed):
    """Reference decoder on the CPU, vectorized over the streams as the GPU runs them.

    ``compressed``: a ``Compressed`` or a dict of its parts. Returns the bf16 bits as int32
    in 0..65535, flattened (``to_bf16`` makes the tensor)."""
    parts = compressed.parts() if isinstance(compressed, Compressed) else compressed
    lut = parts["lut"].to(torch.int64) & 0xFFFF
    words = parts["words"].to(torch.int64) & 0xFFFFFFFF
    lengths = parts["lengths"].to(torch.int64) & 0xFFFF
    sm = parts["sm"].reshape(-1).to(torch.int64)
    n = sm.numel()
    streams = lengths.numel()
    if streams != parts["tiles"].numel() * THREADS or streams * SYMBOLS < n:
        raise ValueError(f"{streams} streams for {parts['tiles'].numel()} tiles and {n} elements")
    within = lengths.view(-1, THREADS)
    start = (parts["tiles"].view(-1, 1) + torch.cumsum(within, 1) - within).reshape(-1)
    # Symbols past the end of the tensor are never decoded on the GPU; here they decode
    # garbage from the next stream, kept inside the array, and are dropped.
    last = words.numel() - 2
    position = start.clone()
    exponent = torch.empty(streams, SYMBOLS, dtype=torch.int64)
    for i in range(SYMBOLS):
        index = (position >> 5).clamp(max=last)
        window = (words[index] | words[index + 1] << 32) >> (position & 31)
        entry = lut[window & (LUT_SIZE - 1)]
        exponent[:, i] = entry & 0xFF
        position += entry >> 8
    exponent = _element_order(exponent, n)
    return (sm & 0x80) << 8 | exponent << 7 | (sm & 0x7F)


def to_bf16(bits, shape):
    return bits.to(torch.int32).to(torch.int16).view(torch.bfloat16).view(shape)


# ---- GPU decoder ---------------------------------------------------------------------

KERNEL = r"""
extern "C" __global__ void __launch_bounds__(THREADS)
zic_decode_bf16(const unsigned int* __restrict__ words,
                const unsigned long long* __restrict__ tiles,
                const unsigned short* __restrict__ lengths,
                const unsigned char* __restrict__ sm,
                const unsigned short* __restrict__ lut_global,
                unsigned short* __restrict__ out,
                int n)
{
    __shared__ unsigned short lut[4096];
    __shared__ unsigned int scan[THREADS];
    for (int k = threadIdx.x; k < 4096; k += THREADS) lut[k] = lut_global[k];
    const unsigned int length = lengths[(long long)blockIdx.x * THREADS + threadIdx.x];
    scan[threadIdx.x] = length;
    __syncthreads();
    for (int d = 1; d < THREADS; d <<= 1) {  // inclusive prefix sum of the stream lengths
        const unsigned int v = threadIdx.x >= d ? scan[threadIdx.x - d] : 0u;
        __syncthreads();
        scan[threadIdx.x] += v;
        __syncthreads();
    }
    const unsigned long long bit = tiles[blockIdx.x] + scan[threadIdx.x] - length;
    const unsigned int* p = words + (bit >> 5);
    unsigned long long buffer = (unsigned long long)(*p++) >> (bit & 31u);
    int bits = 32 - (int)(bit & 31u);
    const long long first = (long long)blockIdx.x * (THREADS * GROUPS * GROUP);
    for (int i = 0; i < GROUPS; ++i) {
        const long long e = first + ((long long)i * THREADS + threadIdx.x) * GROUP;
        if (e >= n) break;
        const int count = n - e < GROUP ? (int)(n - e) : GROUP;
        unsigned int value[GROUP];
        for (int j = 0; j < count; ++j) {
            if (bits < 32) { buffer |= (unsigned long long)(*p++) << bits; bits += 32; }
            const unsigned int entry = lut[buffer & 4095u];
            buffer >>= entry >> 8;
            bits -= entry >> 8;
            value[j] = (entry & 0xFFu) << 7;
        }
        if (count == GROUP) {
            const unsigned int s = *(const unsigned int*)(sm + e);
            const unsigned int v0 = value[0] | ((s & 0x80u) << 8) | (s & 0x7Fu);
            const unsigned int v1 = value[1] | ((s >> 8 & 0x80u) << 8) | (s >> 8 & 0x7Fu);
            const unsigned int v2 = value[2] | ((s >> 16 & 0x80u) << 8) | (s >> 16 & 0x7Fu);
            const unsigned int v3 = value[3] | ((s >> 24 & 0x80u) << 8) | (s >> 24 & 0x7Fu);
            *(uint2*)(out + e) = make_uint2(v0 | v1 << 16, v2 | v3 << 16);
        } else {
            for (int j = 0; j < count; ++j) {
                const unsigned int s = sm[e + j];
                out[e + j] = (unsigned short)(value[j] | ((s & 0x80u) << 8) | (s & 0x7Fu));
            }
        }
    }
}
"""

_kernels = {}  # device -> decoder, published only after its check passed
_device_locks = {}
_locks_guard = threading.Lock()


def _compile():
    compile_kernel = getattr(torch.cuda, "_compile_kernel", None)
    if compile_kernel is None:
        raise CodecUnavailable(f"PyTorch {torch.__version__} has no torch.cuda._compile_kernel, which builds the "
                               f"decoder of the compressed weights with NVRTC (PyTorch 2.9 or later with CUDA); "
                               f"use the bf16 weights instead")
    source = (f"#define THREADS {THREADS}\n#define GROUPS {GROUPS}\n#define GROUP {GROUP}\n") + KERNEL
    try:
        return compile_kernel(source, "zic_decode_bf16")
    except Exception as error:  # NVRTC missing or failing: the bf16 weights still work
        raise CodecUnavailable(f"the decoder of the compressed weights did not compile with NVRTC "
                               f"({type(error).__name__}: {error}); use the bf16 weights instead") from error


def kernel():
    """The GPU decoder of the current device, compiled once per process and checked once.

    The check decodes a small tensor of every exponent and compares it with the
    source, so a decoder that would return other bits is never used. One caller per
    device compiles and checks; the others wait for it, and the decoder is published
    only once its check passed (a failed check publishes nothing: the next caller
    tries again)."""
    device = torch.cuda.current_device()
    decoder = _kernels.get(device)
    if decoder is not None:
        return decoder
    with _locks_guard:
        lock = _device_locks.setdefault(device, threading.Lock())
    with lock:
        decoder = _kernels.get(device)
        if decoder is None:
            candidate = _compile()
            _self_test(candidate)
            _kernels[device] = decoder = candidate
    return decoder


def _self_test(decoder, device="cuda"):
    """Check ``decoder`` (a candidate, not yet published) against the CPU's bits."""
    generator = torch.Generator().manual_seed(0)
    values = (torch.randn(3 * TILE + 4097, generator=generator) * 0.02).to(torch.bfloat16)
    values[:65536] = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    compressed = encode(values)
    parts = to_device(compressed, device)
    out = torch.empty(values.numel(), dtype=torch.bfloat16, device=device)
    _launch(decoder, out, parts, None if device == "cpu" else torch.cuda.current_stream())
    if not torch.equal(out.cpu().view(torch.int16), values.view(torch.int16)):
        raise CodecUnavailable("the decoder of the compressed weights failed its check on this GPU; "
                               "use the bf16 weights instead")


def _nbytes(tensor):
    return tensor.numel() * tensor.element_size()


def check_parts(out, parts):
    """The values and CUDA blocks of a decode into ``out``; refuses parts whose sizes in
    bytes are not those of a tensor of that many values."""
    numel = _nbytes(out) // 2
    blocks = -(-numel // TILE)
    expected = {"lut": LUT_SIZE * 2, "tiles": blocks * 8, "lengths": blocks * THREADS * 2, "sm": numel}
    wrong = {part: _nbytes(parts[part]) for part, size in expected.items() if _nbytes(parts[part]) != size}
    if _nbytes(out) % 2 or wrong or _nbytes(parts["words"]) < PADDING_WORDS * 4:
        raise ValueError(f"parts of {wrong} bytes for an output of {_nbytes(out)} bytes")
    return numel, blocks


def decode_into(out, parts, stream=None):
    """Queue the decode of one tensor into ``out`` (a contiguous GPU tensor or view of
    ``2 * n`` bytes) on ``stream`` (default: the current one).

    ``parts``: the five parts on the GPU, as tensors of their own dtype or as byte views
    of a buffer: only their addresses and sizes in bytes are used (``check_parts``)."""
    _launch(kernel(), out, parts, stream if stream is not None else torch.cuda.current_stream())


def _launch(decoder, out, parts, stream):
    numel, blocks = check_parts(out, parts)
    decoder(grid=(blocks, 1, 1), block=(THREADS, 1, 1),
            args=[parts["words"], parts["tiles"], parts["lengths"], parts["sm"], parts["lut"], out, numel],
            stream=stream)


def to_device(compressed, device="cuda"):
    """The parts of ``compressed`` as GPU tensors (for tests and probes)."""
    return {part: tensor.to(device) for part, tensor in compressed.parts().items()}


def compressible(name, dtype, shape, prefixes):
    """Whether the converter compresses this tensor: a bf16 matrix of at least 65536
    values inside a streamed unit (``prefixes``). The rest is stored as it is."""
    numel = 1
    for size in shape:
        numel *= size
    return name.startswith(tuple(prefixes)) and dtype == torch.bfloat16 and len(shape) == 2 and numel >= 1 << 16
