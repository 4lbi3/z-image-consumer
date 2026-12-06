"""The lossless weight codec: code lengths, table and round trip (CPU reference decoder)."""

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


class RoundTrip(unittest.TestCase):
    def check(self, tensor, **layout):
        compressed = compress.encode(tensor, **layout)
        decoded = compress.decode_cpu(compressed, **layout)
        source = tensor.contiguous().view(-1).view(torch.int16).numpy().view(np.uint16)
        np.testing.assert_array_equal(decoded, source)
        return compressed

    def test_gaussian_weights(self):
        torch.manual_seed(0)
        self.check((torch.randn(300, 77) * 0.02).to(torch.bfloat16), threads=32, symbols=16)

    def test_special_values_and_a_partial_tile(self):
        values = torch.tensor([0.0, -0.0, float("inf"), float("-inf"), float("nan"), 1e-40, -1e-40, 3e38,
                               1.0, -2.5], dtype=torch.bfloat16)
        tensor = torch.cat([values, (torch.randn(1000) * 3).to(torch.bfloat16)])
        self.check(tensor, threads=8, symbols=8)

    def test_every_exponent(self):
        bits = torch.arange(0, 65536, dtype=torch.int32).to(torch.int16)
        self.check(bits.view(torch.bfloat16), threads=32, symbols=64)

    def test_constant_tensor(self):
        self.check(torch.full((513,), 0.5, dtype=torch.bfloat16), threads=16, symbols=8)

    def test_default_layout_round_trip(self):
        torch.manual_seed(1)
        compressed = self.check((torch.randn(70000) * 0.05).to(torch.bfloat16))
        self.assertLess(compressed.nbytes, 70000 * 2 * 0.8)  # 8 + about 2.7 bits per value, and the table


if __name__ == "__main__":
    unittest.main()
