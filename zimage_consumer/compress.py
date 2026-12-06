"""Lossless compression of bf16 weights, decoded on the GPU (exact mode).

The idea is DFloat11's (arXiv 2504.11651): in trained bf16 weights the 8 exponent
bits carry about 2.6 bits of information, while the sign and the 7 mantissa bits
are close to random. Each bf16 value is split into

* one raw byte, sign and mantissa: ``sign << 7 | mantissa``;
* its exponent, entropy coded with a canonical Huffman code of at most
  ``MAX_CODE_BITS`` bits, one code per tensor.

The format and the kernel are our own, simpler than DFloat11's: the decoder needs
only one 4096-entry lookup table in shared memory, and every value is rebuilt from
its own bytes, so the output is the source tensor bit for bit by construction.

Layout of one compressed tensor of ``n`` elements. The elements are split into
tiles of ``THREADS * SYMBOLS``; inside a tile, thread ``t`` of a CUDA block owns
the elements ``tile * THREADS * SYMBOLS + i * THREADS + t`` for ``i < SYMBOLS``, so
that the writes of a warp are contiguous. Each thread has its own bit stream,
little-endian, padded to 32-bit words:

* ``lut``: uint16[4096], ``symbol | length << 8``, indexed by the next 12 bits;
* ``offsets``: uint32 per thread stream, its first word in ``words``;
* ``words``: uint32, the concatenated streams plus two zero words of padding;
* ``sm``: uint8[n], the sign and mantissa bytes.

The kernel is compiled at run time with NVRTC through ``torch.cuda._compile_kernel``,
which ships with PyTorch on Linux and Windows: no other package is needed.
"""

from dataclasses import dataclass
import heapq

import numpy as np
import torch

MAX_CODE_BITS = 12
LUT_SIZE = 1 << MAX_CODE_BITS
THREADS = 256  # CUDA block size; one bit stream per thread per tile
SYMBOLS = 256  # exponents per thread stream
PADDING_WORDS = 2  # a thread refills its bit buffer at most one word past its stream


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
    """One compressed tensor: the arrays of the module docstring."""

    numel: int
    lut: np.ndarray  # uint16[LUT_SIZE]
    offsets: np.ndarray  # uint32[streams]
    words: np.ndarray  # uint32
    sm: np.ndarray  # uint8[numel]

    @property
    def nbytes(self):
        return self.lut.nbytes + self.offsets.nbytes + self.words.nbytes + self.sm.nbytes


def split(tensor):
    """Exponents (int64) and sign-mantissa bytes (uint8) of a bf16 tensor, flattened."""
    if tensor.dtype != torch.bfloat16:
        raise TypeError(f"only bf16 tensors are compressed, not {tensor.dtype}")
    bits = tensor.detach().contiguous().view(-1).view(torch.int16).to(torch.int32) & 0xFFFF
    exponent = (bits >> 7) & 0xFF
    sm = ((bits >> 8) & 0x80) | (bits & 0x7F)
    return exponent.to(torch.int64), sm.to(torch.uint8)


def encode(tensor, threads=THREADS, symbols=SYMBOLS):
    """Compress a bf16 tensor (on the CPU; any shape, read in row-major order)."""
    exponent, sm = split(tensor.cpu())
    n = exponent.numel()
    lengths = limited_lengths(torch.bincount(exponent, minlength=256).tolist())
    codes = canonical_codes(lengths)
    reversed_codes = torch.tensor([_reverse(c, l) for c, l in zip(codes, lengths)], dtype=torch.int64)
    length_of = torch.tensor(lengths, dtype=torch.int64)

    tile = threads * symbols
    tiles = -(-n // tile)
    streams = tiles * threads
    # Element e of tile k, position i, thread t: e = k*tile + i*threads + t. Order the symbols
    # stream by stream: [tiles, symbols, threads] -> [tiles, threads, symbols].
    padded = torch.full((tiles * tile,), -1, dtype=torch.int64)
    padded[:n] = exponent
    padded = padded.view(tiles, symbols, threads).transpose(1, 2).reshape(streams, symbols)
    valid = padded >= 0
    symbol = padded.clamp(min=0)
    length = torch.where(valid, length_of[symbol], 0)
    code = torch.where(valid, reversed_codes[symbol], 0)
    stream_bits = length.sum(1)
    stream_words = (stream_bits + 31) // 32
    offsets = torch.cumsum(stream_words, 0) - stream_words
    total_words = int(stream_words.sum()) + PADDING_WORDS
    position = (offsets[:, None] * 32 + torch.cumsum(length, 1) - length).reshape(-1)
    code = code.reshape(-1)
    keep = valid.reshape(-1)
    position, code = position[keep], code[keep]
    shifted = code << (position & 31)  # at most 31 + 12 bits: no overflow in int64
    word = position >> 5
    out = torch.zeros(total_words + 1, dtype=torch.int64)
    # The codes never share a bit, so adding them is the same as OR-ing them.
    out.index_add_(0, word, shifted & 0xFFFFFFFF)
    out.index_add_(0, word + 1, shifted >> 32)
    words = out[:total_words].numpy().astype(np.uint32)
    return Compressed(n, build_lut(lengths), offsets.numpy().astype(np.uint32), words, sm.numpy())


def decode_cpu(compressed, threads=THREADS, symbols=SYMBOLS):
    """Reference decoder in numpy (slow; for tests). Returns the bf16 bits as uint16."""
    n = compressed.numel
    out = np.zeros(n, dtype=np.uint16)
    lut, words = compressed.lut, compressed.words
    tile = threads * symbols
    for stream, offset in enumerate(compressed.offsets.tolist()):
        base = (stream // threads) * tile + stream % threads
        buffer, bits, word = 0, 0, offset
        for i in range(symbols):
            e = base + i * threads
            if e >= n:
                break
            if bits < 32:
                buffer |= int(words[word]) << bits
                bits += 32
                word += 1
            entry = int(lut[buffer & (LUT_SIZE - 1)])
            length = entry >> 8
            buffer >>= length
            bits -= length
            s = int(compressed.sm[e])
            out[e] = (s & 0x80) << 8 | (entry & 0xFF) << 7 | (s & 0x7F)
    return out


# ---- GPU decoder ---------------------------------------------------------------------

KERNEL = r"""
extern "C" __global__ void __launch_bounds__(256)
zic_decode_bf16(const unsigned int* __restrict__ words,
                const unsigned int* __restrict__ offsets,
                const unsigned char* __restrict__ sm,
                const unsigned short* __restrict__ lut_global,
                unsigned short* __restrict__ out,
                int n, int symbols)
{
    __shared__ unsigned short lut[4096];
    for (int k = threadIdx.x; k < 4096; k += blockDim.x) lut[k] = lut_global[k];
    __syncthreads();
    const int threads = blockDim.x;
    const long long base = (long long)blockIdx.x * threads * symbols + threadIdx.x;
    const unsigned int* p = words + offsets[(long long)blockIdx.x * threads + threadIdx.x];
    unsigned long long buffer = 0;
    int bits = 0;
    for (int i = 0; i < symbols; ++i) {
        const long long e = base + (long long)i * threads;
        if (e >= n) break;
        if (bits < 32) { buffer |= (unsigned long long)(*p++) << bits; bits += 32; }
        const unsigned int entry = lut[buffer & 4095u];
        const int length = entry >> 8;
        buffer >>= length;
        bits -= length;
        const unsigned int s = sm[e];
        out[e] = (unsigned short)(((s & 0x80u) << 8) | ((entry & 0xFFu) << 7) | (s & 0x7Fu));
    }
}
"""

_kernels = {}


def kernel():
    device = torch.cuda.current_device()
    if device not in _kernels:
        _kernels[device] = torch.cuda._compile_kernel(KERNEL, "zic_decode_bf16")
    return _kernels[device]


def decode_into(out, words, offsets, sm, lut, numel, threads=THREADS, symbols=SYMBOLS, stream=None):
    """Queue the decode of one tensor into ``out`` (bf16 or uint8 view on the GPU, contiguous).

    ``words``, ``offsets``, ``sm``, ``lut``: GPU tensors holding the arrays of one
    ``Compressed`` (any dtype view; only their addresses are used)."""
    blocks = -(-numel // (threads * symbols))
    kernel()(grid=(blocks, 1, 1), block=(threads, 1, 1), args=[words, offsets, sm, lut, out, numel, symbols],
             stream=stream)


def to_device(compressed, device="cuda"):
    """The arrays of ``compressed`` as GPU tensors (for tests and probes)."""
    return tuple(torch.from_numpy(np.ascontiguousarray(a)).to(device)
                 for a in (compressed.words, compressed.offsets, compressed.sm, compressed.lut))
