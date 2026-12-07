"""The model manager after the external re-review of 0.2.0 (findings 1-4, on 85d144a):
a repair that finds a kept file damaged cannot spend the disk's reserve; ConvRot's local
repair records only the digests of the files it leaves; a repair of ConvRot's config or
index alone is priced at its own cost; the planner offers ConvRot only for a complete
import. The first test of each class is the reviewer's own. CPU only, local HTTP server."""

import json
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_models_review as fixtures  # noqa: E402  (fixtures only: its test cases run from their own module)

from zimage_consumer import models  # noqa: E402
from zimage_consumer.downloads import Refused  # noqa: E402
from zimage_consumer.models import Registry  # noqa: E402


def outcome(test, task_of):
    """The status of the task ``task_of()`` asks for, or "refused" when it is refused at once."""
    try:
        return test.finish(task_of()).status
    except Refused:
        return "refused"


# ---- finding 1: a kept file found damaged, and the disk's reserve ---------------------------


class RepairSpace(fixtures.Isolated):
    """Finding 1 (P1): a shard in place at its length and recorded as done costs nothing in
    the estimate made before the task starts; the task hashes it, finds it wrong and must
    make it again. The disk is checked again for what is actually to be made, before any
    byte is written, and the reserve is kept."""

    def test_corrupt_shard_cannot_spend_the_reserved_disk_space(self):
        component, files = fixtures.text_fixture(self.tmp)
        self.use(component)
        self.serve(files)
        self.assertEqual(self.finish(self.manager.install(component.id)).status, "done")
        shard = self.manager.registry.path(component.files[0])
        fixtures.damage_header(shard)
        self.hub.ranges.clear()
        self.manager.keep_free = 4096
        with mock.patch.object(self.manager, "free_bytes", return_value=self.manager.keep_free):
            status = outcome(self, lambda: self.manager.install(component.id))
        self.assertEqual(self.hub.ranges, [], "the download spent the reserve")
        self.assertNotEqual(status, "done")


# ---- findings 2-4: ConvRot's local repair and the planner ----------------------------------


class ConvRotRepair(unittest.TestCase):
    """ConvRot imported for real (tools/import_comfy_int8.py) from a small Comfy-style
    file served over local HTTP, in three shards (test_models_review.ConvRotFiles)."""

    def setUp(self):
        self.fx = fixtures.ConvRotFiles()
        self.addCleanup(self.fx.doCleanups)
        self.fx.setUp()
        self.manager = self.fx.manager
        self.component = self.fx.comp
        self.assertEqual(self.install().status, "done")
        self.shards = sorted(self.fx.directory.glob("*.safetensors"))
        self.shard = self.shards[0]

    def install(self):
        return self.fx.finish(self.manager.install(self.component.id))

    def test_verify_accepts_the_files_a_full_reimport_just_restored(self):
        original_hash = models.file_sha256(self.shard)
        data = bytearray(self.shard.read_bytes())
        data[-1] ^= 1
        self.shard.write_bytes(data)
        self.fx.config.unlink()
        task = self.install()
        self.assertEqual(task.status, "done", task.error)
        self.assertEqual(models.file_sha256(self.shard), original_hash)
        verified = self.fx.finish(self.manager.verify(self.component.id))
        self.assertEqual(verified.status, "done", verified.error)

    def test_metadata_repair_fits_without_room_for_a_full_import(self):
        content = self.fx.config.read_bytes()
        self.fx.config.unlink()
        self.fx.hub.ranges.clear()
        with mock.patch.object(self.manager, "free_bytes", return_value=10_000):
            try:
                task = self.install()
            except Refused as error:
                self.fail(str(error))
        self.assertEqual(task.status, "done", task.error)
        self.assertEqual(self.fx.config.read_bytes(), content)
        self.assertEqual(self.fx.hub.ranges, [])

    def test_planner_rejects_an_incomplete_managed_import(self):
        self.fx.index.unlink()
        self.shard.unlink()
        self.assertFalse(self.manager.registry.available(self.component.id))
        weights = models.planner_weights(self.manager.registry.snapshot)
        self.assertNotIn("convrot", weights.dit)


if __name__ == "__main__":
    unittest.main()
