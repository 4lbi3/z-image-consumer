"""External review 0.2.0, item 3: the GPU decoder of the compressed weights is compiled
and checked once per device, one caller at a time, and nobody gets it before its check
passed. Run on the CPU: the compile and the check are replaced, or the check runs a
decoder made of ``compress.decode_cpu``."""

import threading
import unittest
from unittest import mock

import torch

from zimage_consumer import compress


class Candidate:
    """A compiled decoder: records its launches."""

    def __init__(self):
        self.launches = 0

    def __call__(self, grid, block, args, stream=None):
        self.launches += 1


class Serialised(unittest.TestCase):
    def setUp(self):
        self.compiles = []
        self.checking = threading.Event()
        self.release = threading.Event()
        self.checked = []
        for patch in (mock.patch.dict(compress._kernels, clear=True),
                      mock.patch.object(torch.cuda, "current_device", lambda: 0),
                      mock.patch.object(compress, "_compile", self.compile)):
            patch.start()
            self.addCleanup(patch.stop)

    def compile(self):
        candidate = Candidate()
        self.compiles.append(candidate)
        return candidate

    def run_two(self, check):
        """Two callers of ``kernel()``: the first one's check blocks until released."""
        results = [None, None]

        def call(i):
            try:
                results[i] = compress.kernel()
            except BaseException as error:  # noqa: BLE001 - what the caller sees
                results[i] = error

        with mock.patch.object(compress, "_self_test", check):
            first = threading.Thread(target=call, args=(0,))
            first.start()
            self.assertTrue(self.checking.wait(5))  # the first caller is in the check
            second = threading.Thread(target=call, args=(1,))
            second.start()
            second.join(timeout=0.5)
            seen_while_checking = list(results)
            self.release.set()
            first.join(timeout=5)
            second.join(timeout=5)
        self.assertFalse(first.is_alive() or second.is_alive())
        return seen_while_checking, results

    def test_a_failing_check_gives_the_candidate_to_nobody(self):
        def check(candidate=None):  # e59ed15 called it without one
            self.checked.append(candidate)
            self.checking.set()
            self.release.wait(5)
            raise compress.CodecUnavailable("the decoder failed its check (injected)")

        during, results = self.run_two(check)
        self.assertEqual(during, [None, None], "a caller got the decoder while its check was running")
        for result in results:
            self.assertIsInstance(result, compress.CodecUnavailable)
            self.assertNotIn(result, self.compiles)
        self.assertEqual(compress._kernels, {})
        # The check ran on the candidate it was given, not on a published decoder.
        self.assertEqual(self.checked, self.compiles)

    def test_a_passing_check_compiles_once(self):
        def check(candidate=None):  # e59ed15 called it without one
            self.checked.append(candidate)
            self.checking.set()
            self.release.wait(5)

        during, results = self.run_two(check)
        self.assertEqual(during, [None, None])
        self.assertEqual(len(self.compiles), 1)
        self.assertEqual(results, [self.compiles[0]] * 2)
        self.assertEqual(self.checked, self.compiles)
        self.assertIs(compress.kernel(), self.compiles[0])  # published: no new compile, no new check
        self.assertEqual(len(self.compiles), 1)


class CheckUsesTheCandidate(unittest.TestCase):
    """The real check decodes with the decoder it is given, never through ``kernel()``."""

    def decoder(self, correct):
        def launch(grid, block, args, stream=None):
            words, tiles, lengths, sm, lut, out, numel = args
            bits = compress.decode_cpu({"lut": lut, "tiles": tiles, "lengths": lengths, "words": words, "sm": sm})
            if not correct:
                bits = bits ^ 1
            out.view(torch.int16).copy_(bits.to(torch.int32).to(torch.int16))
        return launch

    def test_the_check_judges_the_candidate(self):
        with mock.patch.object(compress, "kernel", side_effect=AssertionError("kernel() called by the check")):
            compress._self_test(self.decoder(True), device="cpu")
            with self.assertRaises(compress.CodecUnavailable):
                compress._self_test(self.decoder(False), device="cpu")


if __name__ == "__main__":
    unittest.main()
