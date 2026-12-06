"""tools/fetch_weights.py against a simulated Hub: what it may delete, what it skips, what it checks."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import fetch_weights  # noqa: E402

SHARD = "transformer/diffusion_pytorch_model-00001-of-00001.safetensors"
INDEX = fetch_weights.TRANSFORMER_INDEX
CONFIG = "transformer/config.json"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class FakeHub:
    """A tiny repository: one float32 shard (LFS), its index and a config (git files)."""

    def __init__(self, root):
        self.root = root
        self.downloads = []
        self.corrupt = set()
        (root / "transformer").mkdir(parents=True)
        save_file({"w": torch.arange(6, dtype=torch.float32).reshape(2, 3) / 7}, str(root / SHARD))
        (root / INDEX).write_text(json.dumps({"metadata": {"total_size": 24}, "weight_map": {"w": SHARD.split("/")[1]}}))
        (root / CONFIG).write_text('{"a": 1}')

    def siblings(self):
        out = []
        for name in (SHARD, INDEX, CONFIG):
            path = self.root / name
            lfs = SimpleNamespace(sha256=sha256(path)) if name == SHARD else None
            out.append(SimpleNamespace(rfilename=name, size=path.stat().st_size, lfs=lfs,
                                       blob_id=None if lfs else fetch_weights.git_blob_sha1(path)))
        return out

    def download(self, repo, path, revision, local_dir):
        """As ``hf_hub_download`` with ``local_dir``: a file it has a record of is returned unread."""
        target = Path(local_dir) / path
        record = Path(local_dir) / ".cache" / "huggingface" / "download" / (path + ".metadata")
        if target.is_file() and record.is_file():
            return str(target)
        self.downloads.append(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = bytearray((self.root / path).read_bytes())
        if path in self.corrupt:  # damaged in transit, once
            self.corrupt.discard(path)
            data[len(data) // 2] ^= 1
        target.write_bytes(bytes(data))
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(revision or "")
        return str(target)


class FetchWeights(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.hub = FakeHub(self.tmp / "hub")
        self.models = self.tmp / "models"
        self.models.mkdir()
        self.output = self.models / "Z"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_tool(self, *extra, check=False):
        api = mock.Mock()
        api.model_info.return_value = SimpleNamespace(siblings=self.hub.siblings())
        self.api = api
        argv = ["fetch_weights.py", str(self.output), *([] if check else ["--skip-check"]), *extra]
        with mock.patch.object(fetch_weights, "HfApi", return_value=api), \
                mock.patch.object(fetch_weights, "hf_hub_download", side_effect=self.hub.download), \
                mock.patch.object(sys, "argv", argv), mock.patch("builtins.print"):
            fetch_weights.main()

    def test_a_computer_that_cannot_run_it_downloads_nothing(self):
        from zimage_consumer import check
        refused = check.assess(True, (6, 1), ["sm_75", "sm_86"], 8 * 2**30, "GTX 1080", "13.2", 10**12)
        with mock.patch.object(check, "run", return_value=refused), self.assertRaises(SystemExit):
            self.run_tool(check=True)
        self.api.model_info.assert_not_called()
        self.assertEqual(self.hub.downloads, [])
        self.assertFalse(self.output.exists())

    def test_the_check_runs_unless_skipped(self):
        from zimage_consumer import check
        fine = check.assess(True, (8, 6), ["sm_86"], 6 * 2**30, "RTX 3060", "13.2", 10**12)
        with mock.patch.object(check, "run", return_value=fine) as run:
            self.run_tool(check=True)
        run.assert_called_once()

    def test_unmarked_staging_directory_is_never_removed(self):
        staging = self.models / fetch_weights.STAGING_NAME
        staging.mkdir()
        (staging / "user-file").write_text("mine")
        fetch_weights.remove_staging(staging)
        self.assertEqual((staging / "user-file").read_text(), "mine")

    def test_complete_run_converts_and_cleans_only_its_own_staging(self):
        sentinel = self.models / "_staging" / "keep.txt"  # what the old default staging would have deleted
        sentinel.parent.mkdir()
        sentinel.write_text("user data")
        self.run_tool()
        self.assertTrue(sentinel.exists())
        self.assertFalse((self.models / fetch_weights.STAGING_NAME).exists())
        manifest = json.loads((self.output / "CONVERSION.json").read_text())
        self.assertTrue(all(record["done"] for record in manifest["files"].values()))
        from safetensors.torch import load_file
        self.assertEqual(load_file(str(self.output / SHARD))["w"].dtype, torch.bfloat16)
        index = json.loads((self.output / INDEX).read_text())
        self.assertEqual(index["metadata"]["total_size"], 12)
        self.assertNotIn(b"\r\n", (self.output / INDEX).read_bytes())
        self.assertEqual([p for p in self.output.rglob("*.tmp")], [])

    def test_sentinel_in_staging_parent_survives(self):
        staging_parent = self.tmp / "scratch"
        staging_parent.mkdir()
        (staging_parent / "keep.txt").write_text("user data")
        self.run_tool("--staging", str(staging_parent))
        self.assertTrue((staging_parent / "keep.txt").exists())

    def test_foreign_directory_with_the_staging_name_is_refused(self):
        foreign = self.models / fetch_weights.STAGING_NAME
        foreign.mkdir()
        (foreign / "keep.txt").write_text("user data")
        with self.assertRaises(SystemExit):
            self.run_tool()
        self.assertTrue((foreign / "keep.txt").exists())
        self.assertEqual(self.hub.downloads, [])

    def test_staging_overlapping_the_output_is_refused_before_any_change(self):
        self.output.mkdir()
        (self.output / "keep.txt").write_text("user data")
        for parent in (self.output, self.output / "sub"):  # the staging directory would be inside the output
            with self.subTest(parent=parent), self.assertRaises(SystemExit):
                fetch_weights.prepare_staging(self.output, parent)
        nested = self.models / fetch_weights.STAGING_NAME / "Z"  # an output inside the staging directory
        with self.assertRaises(SystemExit):
            fetch_weights.prepare_staging(nested, self.models)
        self.assertTrue((self.output / "keep.txt").exists())
        self.assertFalse((self.output / fetch_weights.STAGING_NAME).exists())

    def test_staging_equal_to_output_via_cli_keeps_the_output(self):
        self.output.mkdir()
        (self.output / "keep.txt").write_text("user data")
        with self.assertRaises(SystemExit):
            self.run_tool("--staging", str(self.output))
        self.assertTrue((self.output / "keep.txt").exists())

    def test_second_run_downloads_nothing(self):
        self.run_tool()
        self.hub.downloads.clear()
        self.run_tool()
        self.assertEqual(self.hub.downloads, [])

    def test_a_complete_snapshot_needs_no_network(self):
        self.run_tool()
        with mock.patch.object(fetch_weights, "HfApi", side_effect=OSError("offline")),                 mock.patch.object(sys, "argv", ["fetch_weights.py", str(self.output), "--skip-check"]),                 mock.patch("builtins.print"):
            fetch_weights.main()  # install.bat run again without a network
        name = CONFIG
        (self.output / name).write_bytes(b"damaged")
        self.hub.downloads.clear()
        self.run_tool()  # a damaged file goes back to the Hub
        self.assertIn(name, self.hub.downloads)

    def test_missing_file_is_fetched_again(self):
        self.run_tool()
        (self.output / SHARD).unlink()
        self.hub.downloads.clear()
        self.run_tool()
        self.assertEqual(self.hub.downloads, [SHARD])
        self.assertTrue((self.output / SHARD).exists())

    def test_truncated_or_corrupt_files_are_fetched_again(self):
        self.run_tool()
        for name, damage in ((SHARD, "truncate"), (CONFIG, "flip"), (INDEX, "flip")):
            with self.subTest(name=name, damage=damage):
                path = self.output / name
                data = bytearray(path.read_bytes())
                if damage == "truncate":
                    data = data[:-4]
                else:
                    data[-2] ^= 1  # same size, different bytes
                path.write_bytes(bytes(data))
                self.hub.downloads.clear()
                self.run_tool()
                self.assertEqual(self.hub.downloads, [name])
        self.assertEqual(json.loads((self.output / INDEX).read_text())["metadata"]["total_size"], 12)

    def test_hub_digest_mismatch_stops(self):
        siblings = self.hub.siblings()
        self.hub.siblings = lambda: [SimpleNamespace(**{**vars(s), "blob_id": "0" * 40}) if s.rfilename == CONFIG
                                     else s for s in siblings]
        with self.assertRaises(SystemExit):
            self.run_tool()
        manifest = json.loads((self.output / "CONVERSION.json").read_text())
        self.assertNotIn(CONFIG, manifest["files"])

    def test_a_file_damaged_in_transit_is_downloaded_again(self):
        for name in (SHARD, CONFIG):
            with self.subTest(name=name):
                shutil.rmtree(self.output, ignore_errors=True)
                self.hub.corrupt = {name}
                with self.assertRaises(SystemExit):
                    self.run_tool()
                self.hub.downloads.clear()
                self.run_tool()
                self.assertIn(name, self.hub.downloads)
                self.assertTrue(fetch_weights.still_done(
                    self.output, name, json.loads((self.output / "CONVERSION.json").read_text())["files"][name]))


if __name__ == "__main__":
    unittest.main()
