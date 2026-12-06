"""The lossless weight codec: code lengths, table, format and round trip (CPU reference decoder)."""

import os
import unittest

import numpy as np
import torch

from zimage_consumer import compress


def kraft(lengths):
    return sum(2.0 ** -l for l in lengths if l)


class CodeLengths(unittest.TestCase):
    def test_lengths_are_a_complete_prefix_code_within_the_limit(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            counts = np.zeros(256, dtype=np.int64)
            present = rng.choice(256, size=rng.integers(2, 60), replace=False)
            counts[present] = (rng.pareto(0.5, size=present.size) * 10 + 1).astype(np.int64)
            lengths = compress.limited_lengths(counts)
            self.assertLessEqual(max(lengths), compress.MAX_CODE_BITS)
            self.assertEqual(sorted(np.nonzero(lengths)[0]), sorted(present))
            self.assertAlmostEqual(kraft(lengths), 1.0)

    def test_matches_huffman_when_the_limit_does_not_bind(self):
        counts = [0] * 256
        for symbol, count in zip((120, 121, 122, 123, 124), (50, 25, 12, 7, 6)):
            counts[symbol] = count
        lengths = compress.limited_lengths(counts)
        self.assertEqual([lengths[s] for s in (120, 121, 122, 123, 124)], [1, 2, 3, 4, 4])

    def test_skewed_counts_are_capped(self):
        counts = [2 ** i for i in range(30)] + [0] * 226
        lengths = compress.limited_lengths(counts)
        self.assertEqual(max(lengths), compress.MAX_CODE_BITS)
        self.assertAlmostEqual(kraft(lengths), 1.0)

    def test_single_symbol(self):
        counts = [0] * 256
        counts[7] = 99
        self.assertEqual(compress.limited_lengths(counts)[7], 1)

    def test_lut_decodes_every_code(self):
        counts = [0] * 256
        for symbol, count in zip(range(100, 110), (900, 400, 200, 100, 50, 20, 10, 5, 2, 1)):
            counts[symbol] = count
        lengths = compress.limited_lengths(counts)
        codes = compress.canonical_codes(lengths)
        lut = compress.build_lut(lengths)
        for symbol in range(100, 110):
            reversed_code = compress._reverse(codes[symbol], lengths[symbol])
            entry = int(lut[reversed_code])
            self.assertEqual((entry & 0xFF, entry >> 8), (symbol, lengths[symbol]))


def bits(tensor):
    return tensor.contiguous().view(-1).view(torch.int16).to(torch.int32) & 0xFFFF


class RoundTrip(unittest.TestCase):
    def check(self, tensor):
        compressed = compress.encode(tensor)
        self.assertEqual(compressed.shape, tuple(tensor.shape))
        self.assertTrue(torch.equal(compress.decode_cpu(compressed), bits(tensor)))
        return compressed

    def test_gaussian_weights_in_several_tiles(self):
        torch.manual_seed(0)
        tensor = (torch.randn(300, 700) * 0.02).to(torch.bfloat16)  # 3.2 tiles
        compressed = self.check(tensor)
        # 8 bits of sign and mantissa, about 2.7 of exponent, and the overhead
        self.assertLess(compressed.nbytes, tensor.numel() * 2 * 0.7)

    def test_special_values_and_a_partial_group(self):
        values = torch.tensor([0.0, -0.0, float("inf"), float("-inf"), float("nan"), 1e-40, -1e-40, 3e38,
                               1.0, -2.5], dtype=torch.bfloat16)
        self.check(torch.cat([values, (torch.randn(70001) * 3).to(torch.bfloat16)]))  # n % 4 == 3

    def test_every_bit_pattern(self):
        self.check(torch.arange(0, 65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16))

    def test_constant_tensor(self):
        self.check(torch.full((513, 3), 0.5, dtype=torch.bfloat16))

    def test_shorter_than_one_group(self):
        self.check(torch.tensor([1.5, -3.0], dtype=torch.bfloat16))

    def test_overhead_of_the_format(self):
        torch.manual_seed(1)
        tensor = (torch.randn(1024, 1024) * 0.05).to(torch.bfloat16)
        compressed = compress.encode(tensor)
        n = tensor.numel()
        code_bits = (compressed.lengths.to(torch.int64) & 0xFFFF).sum().item()
        overhead = compressed.nbytes * 8 - n * 8 - code_bits
        # stream lengths (1/16 bit per value), tile starts, table, the last word and padding
        self.assertLess(overhead / n, 0.0625 + 0.01 + (compress.LUT_SIZE * 16 + 96) / n)
        self.assertEqual(compressed.lengths.numel(), n // compress.SYMBOLS)

    def test_streams_follow_one_another(self):
        torch.manual_seed(2)
        compressed = compress.encode((torch.randn(4 * compress.TILE) * 0.1).to(torch.bfloat16))
        lengths = compressed.lengths.to(torch.int64) & 0xFFFF
        per_tile = lengths.view(-1, compress.THREADS).sum(1)
        self.assertEqual(compressed.tiles.tolist(), (torch.cumsum(per_tile, 0) - per_tile).tolist())
        words = -(-int(lengths.sum()) // 32) + compress.PADDING_WORDS
        self.assertEqual(compressed.words.numel(), words)

    def test_parts_of_another_size_are_refused(self):
        # The GPU decoder trusts the sizes: parts that do not match the output are refused first.
        tensor = (torch.randn(70000) * 0.02).to(torch.bfloat16)
        parts = compress.encode(tensor).parts()
        out = torch.empty(70000, dtype=torch.bfloat16)
        self.assertEqual(compress.check_parts(out, parts), (70000, 2))
        with self.assertRaises(ValueError):
            compress.check_parts(torch.empty(70002, dtype=torch.bfloat16), parts)
        with self.assertRaises(ValueError):
            compress.check_parts(out, {**parts, "lengths": parts["lengths"][:-1]})

    def test_a_flipped_bit_changes_the_output(self):
        # Negative control: the CPU decoder reads the stored bits, not the source.
        torch.manual_seed(3)
        tensor = (torch.randn(70000) * 0.02).to(torch.bfloat16)
        compressed = compress.encode(tensor)
        compressed.words[5] ^= 1 << 7
        self.assertFalse(torch.equal(compress.decode_cpu(compressed), bits(tensor)))
        compressed = compress.encode(tensor)
        compressed.sm.view(-1)[123] ^= 1
        decoded = compress.decode_cpu(compressed)
        self.assertEqual(int((decoded != bits(tensor)).sum()), 1)

    def test_only_bf16_matrices_of_streamed_units_are_compressed(self):
        prefixes = ("layers.",)
        self.assertTrue(compress.compressible("layers.0.w", torch.bfloat16, (256, 256), prefixes))
        self.assertFalse(compress.compressible("layers.0.w", torch.bfloat16, (255, 256), prefixes))
        self.assertFalse(compress.compressible("layers.0.norm", torch.bfloat16, (65536,), prefixes))
        self.assertFalse(compress.compressible("layers.0.w", torch.float32, (256, 256), prefixes))
        self.assertFalse(compress.compressible("x_embedder.w", torch.bfloat16, (256, 256), prefixes))


@unittest.skipUnless(os.environ.get("ZIC_GPU_TESTS") == "1" and torch.cuda.is_available(),
                     "GPU tests run only with ZIC_GPU_TESTS=1")
class GpuDecode(unittest.TestCase):
    def test_gpu_decode_matches_into_an_offset_view(self):
        torch.manual_seed(4)
        tensor = (torch.randn(517, 389) * 0.03).to(torch.bfloat16)
        compressed = compress.encode(tensor)
        buffer = torch.zeros(tensor.numel() * 2 + 512, dtype=torch.uint8, device="cuda")
        out = buffer[256:256 + tensor.numel() * 2]
        compress.decode_into(out, compress.to_device(compressed))
        self.assertTrue(torch.equal(out.view(torch.int16).cpu(), tensor.view(-1).view(torch.int16)))
        self.assertEqual(int(buffer[:256].count_nonzero()) + int(buffer[-256:].count_nonzero()), 0)


if __name__ == "__main__":
    unittest.main()
