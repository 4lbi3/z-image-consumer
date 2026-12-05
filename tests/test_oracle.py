"""tools/oracle.py staging: which directories it refuses, what survives a failure."""

from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import oracle  # noqa: E402


class Tiny(torch.nn.Module):
    fail = False

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)

    @classmethod
    def from_pretrained(cls, path, torch_dtype=None):
        if cls.fail:
            raise RuntimeError("simulated load failure")
        return cls().to(torch_dtype)


def fake_offload(model, directory):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "group_0123.safetensors").write_bytes(b"x" * 10)


class OracleStaging(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.snapshot = self.tmp / "models" / "Z"
        for name in oracle.COMPONENTS:
            (self.snapshot / name).mkdir(parents=True)
            (self.snapshot / name / "weights.bin").write_bytes(b"w")
        Tiny.fail = False
        patches = [mock.patch.object(oracle, "component_class", return_value=Tiny),
                   mock.patch.object(oracle, "offload", side_effect=fake_offload)]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def stage(self, directory):
        return oracle.stage(self.snapshot, directory, log=lambda message: None)

    def test_new_directory_is_staged_and_checks(self):
        directory = self.tmp / "offload"
        self.stage(directory)
        record, reason = oracle.check_stage(self.snapshot, directory)
        self.assertIsNotNone(record, reason)
        self.assertFalse(directory.with_name("offload.staging").exists())

    def test_directory_with_foreign_files_is_refused_untouched(self):
        directory = self.tmp / "offload"
        directory.mkdir()
        (directory / "keep.txt").write_text("user data")
        with self.assertRaises(SystemExit):
            self.stage(directory)
        self.assertTrue((directory / "keep.txt").exists())
        with self.assertRaises(SystemExit):  # load stages automatically, with the same refusal
            oracle.load(self.snapshot, directory, log=lambda message: None)
        self.assertTrue((directory / "keep.txt").exists())

    def test_directories_overlapping_the_snapshot_are_refused(self):
        for directory in (self.snapshot, self.snapshot / "offload", self.snapshot.parent):
            with self.subTest(directory=directory), self.assertRaises(SystemExit):
                self.stage(directory)
        for name in oracle.COMPONENTS:
            self.assertTrue((self.snapshot / name / "weights.bin").exists())

    def test_failed_restage_keeps_the_previous_stage(self):
        directory = self.tmp / "offload"
        self.stage(directory)
        (directory / oracle.STAGE_FILE).write_text((directory / oracle.STAGE_FILE).read_text())
        Tiny.fail = True
        with self.assertRaises(RuntimeError):
            self.stage(directory)
        record, reason = oracle.check_stage(self.snapshot, directory)
        self.assertIsNotNone(record, reason)

    def test_previous_stage_is_replaced(self):
        directory = self.tmp / "offload"
        self.stage(directory)
        self.stage(directory)
        self.assertIsNotNone(oracle.check_stage(self.snapshot, directory)[0])
        self.assertFalse(directory.with_name("offload.old").exists())


if __name__ == "__main__":
    unittest.main()
