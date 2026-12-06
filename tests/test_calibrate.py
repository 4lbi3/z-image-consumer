"""tools/calibrate.py: the CUDA context of this process alone, whatever else is on the GPU."""

from pathlib import Path
import sys
import unittest
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import calibrate  # noqa: E402

MiB, GiB = 2**20, 2**30


class Context(unittest.TestCase):
    """A 6 GiB GPU; another program holds 1 GiB; this process's context takes 1 GiB."""

    def measure(self, before, after, uuid="GPU-x", windows=False):
        patches = [mock.patch.object(torch, "empty", lambda *a, **k: None),
                   mock.patch.object(torch.cuda, "mem_get_info", return_value=(4 * GiB, 6 * GiB)),
                   mock.patch.object(torch.cuda, "memory_reserved", return_value=0),
                   mock.patch("zimage_consumer.provenance.gpu_uuid", lambda: uuid),
                   mock.patch("zimage_consumer.engine.device_used_bytes", lambda u: after)]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        return calibrate.measure_context(before, windows=windows)

    def test_linux_other_programs_are_not_the_context(self):
        total, context, method = self.measure(("GPU-x", 1 * GiB), 2 * GiB)
        self.assertEqual((total, context), (6 * GiB, 1 * GiB))
        self.assertIn("before", method)

    def test_linux_another_gpu_read_before_is_not_used(self):
        with mock.patch("builtins.print"):
            total, context, method = self.measure(("GPU-y", 0), 2 * GiB)
        self.assertEqual(context, 2 * GiB)  # CUDA's count, with the warning
        self.assertIn("other programs included", method)

    def test_windows_uses_cuda_count(self):
        total, context, method = self.measure((None, None), None, windows=True)
        self.assertEqual(context, 2 * GiB)  # WDDM: CUDA does not see the others
        self.assertIn("WDDM", method)


if __name__ == "__main__":
    unittest.main()
