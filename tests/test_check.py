"""``python -m zimage_consumer check``: which GPUs and disks are refused before the download."""

import unittest
from unittest import mock

from zimage_consumer.check import assess

GiB = 2**30
GB = 10**9
BUILD = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"]  # torch 2.15+cu132


def gpu(capability, total=6 * GiB, name="GPU", disk=100 * GB, present=False, downloaded=0, lossless=None):
    return assess(True, capability, BUILD, total, name, "13.2", disk, present, downloaded, lossless)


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
        self.assertFalse(gpu((8, 6), disk=21 * GB).ok)
        self.assertTrue(gpu((8, 6), disk=23 * GB).ok)  # the download's peak is about 21 GB (22 with margin)
        self.assertTrue(gpu((8, 6), disk=1 * GB, present=True).ok)

    def test_compressed_copy_is_counted(self):
        from zimage_consumer.check import LOSSLESS_BYTES
        # Present: said, nothing more needed.
        found = assess(False, free_disk_bytes=1 * GB, weights_present=True,
                       lossless_present=["transformer", "text_encoder"])
        self.assertEqual(found.facts["compressed_weights"], "text_encoder, transformer")
        self.assertFalse(any("compressed" in w for w in found.warnings))
        # Missing, and the disk cannot take the transformer's: a note, not a problem.
        found = gpu((8, 6), disk=5 * GB, present=True, lossless=[])
        self.assertTrue(found.ok)
        self.assertTrue(any("convert_lossless" in w for w in found.warnings))
        # Before the download: what the snapshot leaves counts (23 GB free: 2.5 GB after it).
        found = gpu((8, 6), disk=23 * GB, lossless=[])
        self.assertTrue(found.ok)
        self.assertTrue(any("will have 2.5 GB" in w for w in found.warnings))
        # Room for both.
        found = gpu((8, 6), disk=40 * GB, lossless=[])
        self.assertEqual(found.facts["compressed_weights_room"], "transformer, text_encoder")
        self.assertFalse(any("compressed" in w for w in found.warnings))
        # Room for the transformer only.
        room = 20.5 * GB + LOSSLESS_BYTES["transformer"] + 2 * GB
        self.assertEqual(gpu((8, 6), disk=room, lossless=[]).facts["compressed_weights_room"], "transformer")

    def test_interrupted_download_counts_what_it_holds(self):
        # 31 GB free, 2 GB of the first shard downloaded, then run again with 29 GB free.
        self.assertTrue(gpu((8, 6), disk=29 * GB, downloaded=2 * GB).ok)
        # Half the snapshot there: 12 GB free is enough for the rest.
        self.assertTrue(gpu((8, 6), disk=12 * GB, downloaded=10 * GB).ok)
        found = gpu((8, 6), disk=5 * GB, downloaded=10 * GB)
        self.assertFalse(found.ok)
        self.assertIn("already downloaded", found.problems[0])

    def test_download_state(self):
        import json, tempfile
        from pathlib import Path
        from zimage_consumer.check import download_state
        with tempfile.TemporaryDirectory() as tmp:
            snapshot, staging = Path(tmp) / "models" / "Z", Path(tmp) / "models" / ".fetch-staging"
            self.assertEqual(download_state(snapshot), (False, 0))
            (staging / "transformer").mkdir(parents=True)
            (staging / "transformer" / "part").write_bytes(b"x" * 100)
            snapshot.mkdir()
            (snapshot / "CONVERSION.json").write_text(json.dumps({"files": {}}))
            self.assertEqual(download_state(snapshot), (False, 100))  # the staging area
            # A file there but not recorded as done is fetched again beside it: not counted.
            (snapshot / "a.safetensors").write_bytes(b"y" * 50)
            self.assertEqual(download_state(snapshot), (False, 100))
            (snapshot / "CONVERSION.json").write_text(json.dumps({"files": {"a.safetensors": {"done": True}}}))
            self.assertEqual(download_state(snapshot), (False, 150))
            # A staging area on another disk frees nothing on the snapshot's.
            with mock.patch("zimage_consumer.check._device",
                            side_effect=lambda path: 1 if "fetch-staging" in str(path) else 2):
                self.assertEqual(download_state(snapshot), (False, 50))
            (snapshot / "CONVERSION.json").write_text(json.dumps({"converted_index_sha256": "ab"}))
            self.assertTrue(download_state(snapshot)[0])

    def test_small_vram_is_a_warning(self):
        found = gpu((8, 6), total=4 * GiB)
        self.assertTrue(found.ok)
        self.assertTrue(any("VRAM" in w for w in found.warnings))

    def test_weights_in_small_pieces_are_a_warning(self):
        # The laptop's snapshot: the transformer in 14615 pieces of 0.8 MiB, its compressed copy in 65.
        pieces = {"transformer": (12_309_873_792, 14615), "transformer (compressed)": (8_265_610_084, 65)}
        found = assess(True, (8, 6), BUILD, 6 * GiB, "GPU", "13.2", 100 * GB, True, 0, None, pieces)
        self.assertTrue(found.ok)
        self.assertEqual(found.facts["weights_pieces"], "transformer 14615, transformer (compressed) 65")
        [warning] = [w for w in found.warnings if "pieces" in w]
        self.assertIn("transformer (14615 pieces", warning)
        self.assertNotIn("compressed", warning)
        # Large pieces, or a system that cannot tell: nothing said.
        for quiet in ({"transformer": (12_309_873_792, 139)}, None):
            found = assess(True, (8, 6), BUILD, 6 * GiB, "GPU", "13.2", 100 * GB, True, 0, None, quiet)
            self.assertFalse([w for w in found.warnings if "pieces" in w])

    def test_pieces_from_fsutil(self):
        import os
        from zimage_consumer import fileio
        english = ("VCN: 0x0        Clusters: 0x60       LCN: 0x591b2dc\r\n"
                   "VCN: 0x60       Clusters: 0x63       LCN: 0x833ee1c\r\n")
        italian = english.replace("Clusters", "Cluster")
        refused = "Errore 5: Accesso negato."
        for text, expected in ((english, [(0, 0x60 * 4096), (0x60 * 4096, 0x63 * 4096)]),
                               (italian, [(0, 0x60 * 4096), (0x60 * 4096, 0x63 * 4096)]), (refused, None)):
            with mock.patch.object(fileio.os, "name", "nt"), \
                    mock.patch.object(fileio.subprocess, "run", return_value=mock.Mock(stdout=text)):
                self.assertEqual(fileio.extents("x", cluster=4096), expected)
        if os.name != "nt":
            self.assertIsNone(fileio.extents("x"))


if __name__ == "__main__":
    unittest.main()
