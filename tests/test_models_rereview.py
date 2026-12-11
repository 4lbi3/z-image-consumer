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

    RESERVE = 4096

    def damaged(self, fixture, which):
        """``fixture`` installed, then the files ``which`` (indexes) damaged in place."""
        comp, hub = fixture(self.tmp)
        self.use(comp)
        self.serve(hub)
        self.assertEqual(self.finish(self.manager.install(comp.id)).status, "done")
        for i in which:
            fixtures.damage_header(self.manager.registry.path(comp.files[i]))
        self.assertEqual(self.manager.registry.plan_bytes([comp.id])[2], 0)  # what the page's estimate sees
        self.hub.ranges.clear()
        self.manager.keep_free = self.RESERVE
        return comp

    def repair(self, comp, free):
        with mock.patch.object(self.manager, "free_bytes", return_value=free):
            task = self.finish(self.manager.install(comp.id))
        return task

    def downloaded(self):
        return [path for path, _ in self.hub.ranges]

    def test_refused_with_the_reserve_only_and_nothing_downloaded(self):
        comp = self.damaged(fixtures.text_fixture, [0])
        task = self.repair(comp, self.RESERVE)
        self.assertEqual(task.status, "failed")
        self.assertIn("to make again", task.error)
        self.assertIn("must stay free", task.error)
        self.assertEqual(self.downloaded(), [])
        registry = Registry(self.root)
        self.assertFalse(registry.path(comp.files[0]).exists())  # moved aside: Resume makes it again
        self.assertEqual(registry.state(comp.id)["state"], "partial")
        # Resume with the room it needs: that shard only.
        task = self.repair(comp, self.RESERVE + comp.files[0].size)
        self.assertEqual(task.status, "done", task.error)
        self.assertEqual(self.downloaded(), [comp.files[0].remote])
        self.assertTrue(registry.available(comp.id))

    def test_a_bf16_shard_needs_its_float32_source_and_its_cast(self):
        comp = self.damaged(fixtures.cast_fixture, [0])
        shard = comp.files[0]
        task = self.repair(comp, self.RESERVE + shard.remote_size + shard.size - 1)
        self.assertEqual(task.status, "failed")
        self.assertEqual(self.downloaded(), [])
        task = self.repair(comp, self.RESERVE + shard.remote_size + shard.size)
        self.assertEqual(task.status, "done", task.error)
        self.assertEqual(self.downloaded(), [shard.remote])
        self.assertEqual(models.file_sha256(Registry(self.root).path(shard)), shard.sha256)

    def test_several_damaged_shards_keep_the_reserve(self):
        comp = self.damaged(fixtures.cast_fixture, [0, 1])
        first, second = comp.files[:2]
        one = first.remote_size + first.size  # enough for one shard
        both = first.size + second.remote_size + second.size  # the first's cast stays while the second is made
        self.assertGreater(both, one)
        task = self.repair(comp, self.RESERVE + both - 1)
        self.assertEqual(task.status, "failed")
        self.assertIn("2 file(s)", task.error)
        self.assertEqual(self.downloaded(), [])
        task = self.repair(comp, self.RESERVE + both)
        self.assertEqual(task.status, "done", task.error)
        self.assertEqual(self.downloaded(), [first.remote, second.remote])
        self.assertTrue(Registry(self.root).available(comp.id))

    def test_the_catalogs_first_bf16_shard(self):
        """The reviewer's figure: the first bf16 shard of the catalog made again needs
        14,960,551,472 bytes at once (its float32 download and its cast)."""
        shards = models.component("transformer-bf16").files
        kept = {f.path for f in shards[1:]}
        with mock.patch.object(Registry, "in_place", lambda registry, file, done=None: file.path in kept):
            peak = Registry(self.root).plan_bytes(["transformer-bf16"])[2]
        self.assertEqual(peak, 14_960_551_472)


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

    def recorded(self):
        return self.manager.registry.records()[self.component.id]["files"]

    def test_the_record_holds_the_digests_of_the_files_the_import_made(self):
        """A local repair that gives up leaves no digest behind: every file is recorded
        with the digest of its bytes on the disk after the import, for any shard."""
        for shard in self.shards:
            with self.subTest(shard.name):
                data = bytearray(shard.read_bytes())
                data[-1] ^= 1
                shard.write_bytes(data)
                self.fx.config.unlink()
                task = self.install()
                self.assertEqual(task.status, "done", task.error)
                self.assertTrue(any("does not match its record" in line for line in task.log))
                recorded = self.recorded()
                for file in self.component.files:
                    if file.path.startswith(models.STAGING):
                        continue
                    path = self.manager.registry.path(file)
                    self.assertEqual(recorded[file.path]["sha256"], models.file_sha256(path), file.path)
                self.assertTrue(self.manager.registry.verify(self.component.id)["ok"])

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

    def relative(self, path):
        return path.relative_to(self.fx.root).as_posix()

    def test_a_metadata_repair_is_priced_at_its_own_bytes(self):
        registry = self.manager.registry
        recorded = self.recorded()
        config, index = (recorded[self.relative(p)]["size"] for p in (self.fx.config, self.fx.index))
        whole = registry.plan_bytes([self.component.id], full={self.component.id})[2]
        self.assertGreater(whole, 10**6)  # the import: its downloads and its output
        self.fx.config.unlink()
        self.assertEqual(registry.plan_bytes([self.component.id])[2], config)
        self.fx.index.unlink()
        self.assertEqual(registry.plan_bytes([self.component.id])[2], config + index)
        self.assertEqual(registry.plan_bytes([self.component.id], full={self.component.id})[2], whole)
        self.shard.unlink()  # a shard to make again: the whole import
        self.assertEqual(registry.plan_bytes([self.component.id])[2], whole)

    def test_an_index_alone_is_repaired_with_little_room(self):
        content = self.fx.index.read_bytes()
        self.fx.index.unlink()
        self.fx.hub.ranges.clear()
        with mock.patch.object(self.manager, "free_bytes", return_value=len(content)):
            task = self.install()
        self.assertEqual(task.status, "done", task.error)
        self.assertEqual(self.fx.index.read_bytes(), content)
        self.assertEqual(self.fx.hub.ranges, [])

    def test_the_fallback_to_the_import_is_checked_again_and_refused_cleanly(self):
        """Priced as a local repair, the task finds a shard damaged: the import it falls
        back on is refused before it downloads or writes anything."""
        data = bytearray(self.shard.read_bytes())
        data[-1] ^= 1
        self.shard.write_bytes(data)
        self.fx.config.unlink()
        before = self.recorded()
        self.fx.hub.ranges.clear()
        with mock.patch.object(self.manager, "free_bytes", return_value=10_000):
            task = self.install()  # queued: priced as the config's repair
        self.assertEqual(task.status, "failed")
        self.assertIn("the whole import runs", task.error)
        self.assertIn("must stay free", task.error)
        self.assertEqual(self.fx.hub.ranges, [])
        staging = self.fx.root / models.STAGING / self.component.id
        self.assertEqual([p.name for p in staging.rglob("*") if p.is_file()] if staging.exists() else [], [])
        self.assertFalse(self.fx.config.exists())
        self.assertEqual(self.recorded(), before)  # the records as they were
        self.assertEqual(self.manager.registry.state(self.component.id)["state"], "partial")
        task = self.install()  # with the room: the import, then a Verify that passes
        self.assertEqual(task.status, "done", task.error)
        self.assertEqual(self.fx.finish(self.manager.verify(self.component.id)).status, "done")

    def test_planner_rejects_an_incomplete_managed_import(self):
        self.fx.index.unlink()
        self.shard.unlink()
        self.assertFalse(self.manager.registry.available(self.component.id))
        weights = models.planner_weights(self.manager.registry.snapshot)
        self.assertNotIn("convrot", weights.dit)

    def offered(self):
        return "convrot" in models.planner_weights(self.manager.registry.snapshot).dit

    def test_completeness_without_the_index_comes_from_the_marker_or_the_record(self):
        self.assertTrue(self.offered())
        self.fx.index.unlink()  # every shard there: the record still lists the index
        self.assertFalse(self.manager.registry.available(self.component.id))
        self.assertFalse(self.offered())
        # No record (an import made before the manager kept them): the marker's tensors.
        self.manager.registry.update(lambda data: data.pop(self.component.id))
        self.assertTrue(self.offered())  # complete as the runtime sees it
        self.shards[-1].unlink()
        self.assertFalse(self.offered())
        self.assertIsNone(models.int8_component(self.fx.directory, rotate=256, snapshot=self.fx.root / models.SNAPSHOT))

    def test_a_config_without_the_inventorys_keys_is_unavailable_and_repaired(self):
        content = self.fx.config.read_bytes()
        registry = self.manager.registry
        for broken in ({}, {"dim": 256, "n_heads": 2, "n_layers": 1}, {"n_layers": 1, "n_refiner_layers": "0"}):
            with self.subTest(broken):
                self.fx.config.write_text(json.dumps(broken), encoding="utf-8")
                self.assertFalse(registry.available(self.component.id))
                self.assertEqual(registry.state(self.component.id)["state"], "partial")  # Repair, from the page
                self.assertFalse(self.offered())
                stub = self.fx.engine()  # the engine builds without it, rather than failing on the key
                self.assertIsNone(stub.convrot)
                self.fx.hub.ranges.clear()
                with mock.patch.object(self.manager, "free_bytes", return_value=10_000):
                    task = self.install()  # written again here, at its own cost
                self.assertEqual(task.status, "done", task.error)
                self.assertEqual(self.fx.hub.ranges, [])
                self.assertEqual(self.fx.config.read_bytes(), content)
                self.assertTrue(registry.available(self.component.id))
                self.assertTrue(self.offered())
        self.assertEqual(self.fx.finish(self.manager.verify(self.component.id)).status, "done")

    def test_without_records_a_missing_config_is_not_offered(self):
        """The manager's record no longer guards it: the runtime's own check does."""
        self.manager.registry.update(lambda data: data.pop(self.component.id))
        self.fx.config.unlink()
        self.assertIsNone(models.int8_component(self.fx.directory, rotate=256, snapshot=self.fx.root / models.SNAPSHOT))
        self.assertFalse(self.offered())
        self.assertIsNone(self.fx.engine().convrot)

    def test_without_records_a_wrong_config_is_found_against_the_snapshots(self):
        self.manager.registry.update(lambda data: data.pop(self.component.id))
        self.fx.config.write_text("{}", encoding="utf-8")
        self.assertFalse(self.manager.registry.available(self.component.id))
        self.assertFalse(self.offered())
        self.fx.hub.ranges.clear()
        task = self.install()
        self.assertEqual(task.status, "done", task.error)
        self.assertEqual(self.fx.hub.ranges, [])
        self.assertTrue(self.offered())


if __name__ == "__main__":
    unittest.main()
