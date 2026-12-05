"""``python -m zimage_consumer check``: which GPUs and disks are refused before the download."""

import unittest

from zimage_consumer.check import assess

GiB = 2**30
GB = 10**9
BUILD = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"]  # torch 2.15+cu132


def gpu(capability, total=6 * GiB, name="GPU", disk=100 * GB, present=False):
    return assess(True, capability, BUILD, total, name, "13.2", disk, present)


class Check(unittest.TestCase):
    def test_validated_gpu(self):
        found = gpu((8, 6), name="NVIDIA GeForce RTX 3060 Laptop GPU")
        self.assertTrue(found.ok)
        self.assertEqual(found.warnings, [])

    def test_old_architectures_are_refused(self):
        for capability, name in (((5, 2), "GTX 970"), ((6, 1), "GTX 1080"), ((7, 0), "Tesla V100")):
            with self.subTest(name=name):
                found = gpu(capability, name=name)
                self.assertFalse(found.ok)
                self.assertIn("dropped Maxwell, Pascal and Volta", found.problems[0])

    def test_turing_runs_with_a_bf16_warning(self):
        found = gpu((7, 5), name="RTX 2060")
        self.assertTrue(found.ok)
        self.assertTrue(any("emulation" in w for w in found.warnings))

    def test_newer_minor_of_a_built_major_runs(self):
        self.assertTrue(gpu((8, 9), name="RTX 4090").ok)  # sm_89 runs sm_86 code
        self.assertTrue(gpu((12, 0), name="RTX 5090").ok)

    def test_untested_gpu_is_said(self):
        self.assertTrue(any("not checked" in w for w in gpu((8, 9)).warnings))

    def test_no_cuda(self):
        self.assertFalse(assess(False, cuda_version="13.2").ok)

    def test_disk(self):
        self.assertFalse(gpu((8, 6), disk=25 * GB).ok)
        self.assertTrue(gpu((8, 6), disk=25 * GB, present=True).ok)

    def test_small_vram_is_a_warning(self):
        found = gpu((8, 6), total=4 * GiB)
        self.assertTrue(found.ok)
        self.assertTrue(any("VRAM" in w for w in found.warnings))


if __name__ == "__main__":
    unittest.main()
