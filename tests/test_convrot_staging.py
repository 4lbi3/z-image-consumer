"""ConvRot's import and the planner's command line after the third external re-review of
0.2.0 (the three P2 findings, on 4d8fa60): a source kept in the staging area between two
tasks is hashed against its pinned digest before the import, and downloaded again alone
when it differs; the disk estimate counts the staged files a Resume reuses as present;
``--convrot-dir`` plans an incomplete ConvRot no more than the engine does. The first
test of each class is the reviewer's own. CPU only, local HTTP server."""

import contextlib
from dataclasses import replace
import io
import json
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synthetic  # noqa: E402
import test_models as base  # noqa: E402  (helpers only)
import test_models_review as fixtures  # noqa: E402  (fixtures only)

from zimage_consumer import budget, downloads, models  # noqa: E402
from zimage_consumer.weights import read_header  # noqa: E402

S = models.SNAPSHOT


class Interrupted(fixtures.ConvRotFixture):
    """ConvRot's task stopped once its downloads are in the staging area, verified, and
    before the import runs (the reviewer's interruption)."""

    def setUp(self):
        super().setUp()
        with mock.patch.object(self.manager, "exclusive", side_effect=downloads.Cancelled):
            task = self.finish(self.manager.install(self.comp.id))
        self.assertEqual(task.status, "cancelled", task.error)
        self.source = self.root / models.STAGING / self.comp.id / Path(models.COMFY_FILE).name
        staged = next(f for f in self.comp.files if f.remote == models.COMFY_FILE)
        self.assertEqual(models.file_sha256(self.source), staged.sha256)
        self.hub.ranges.clear()

    def shards(self):
        return {p.name: models.file_sha256(p) for p in sorted(self.directory.glob("*.safetensors"))}


class StagedSource(Interrupted):
    def test_a_byte_changed_in_the_staged_source_is_downloaded_again(self):
        tensor = next(ref for name, ref in read_header(self.source).items() if name.endswith(".attention.qkv.weight"))
        with self.source.open("r+b") as handle:  # one byte of a tensor: header and length kept
            handle.seek(tensor.offset)
            byte = handle.read(1)
            handle.seek(tensor.offset)
            handle.write(bytes([byte[0] ^ 1]))
        task = self.finish(self.manager.install(self.comp.id))
        self.assertEqual(task.status, "done", task.error)
        # The source alone came again; the Hub's index, intact, was kept.
        self.assertEqual([path for path, _ in self.hub.ranges], [models.COMFY_FILE])
        self.assertTrue(any("differs" in line for line in task.log), task.log)
        self.assertEqual(self.finish(self.manager.verify(self.comp.id)).status, "done")
        imported = self.shards()
        # A clean import of the same source gives the same shards.
        for shard in self.directory.glob("*.safetensors"):
            shard.unlink()
        self.assertEqual(self.finish(self.manager.install(self.comp.id)).status, "done")
        self.assertEqual(self.shards(), imported)

    def test_a_staged_hub_index_changed_is_downloaded_again(self):
        index = self.root / models.STAGING / self.comp.id / "snapshot" / models.TRANSFORMER_INDEX
        data = index.read_bytes()
        index.write_bytes(data.replace(b'": ', b'":\t', 1))  # the same JSON and length, other bytes
        task = self.finish(self.manager.install(self.comp.id))
        self.assertEqual(task.status, "done", task.error)
        self.assertEqual([path.rsplit("/", 2)[-2:] for path, _ in self.hub.ranges],
                         [models.TRANSFORMER_INDEX.rsplit("/", 2)[-2:]])

    def test_an_intact_staged_source_is_kept(self):
        task = self.finish(self.manager.install(self.comp.id))
        self.assertEqual(task.status, "done", task.error)
        self.assertEqual(self.hub.ranges, [])


class StagedSpace(Interrupted):
    def test_resume_with_the_source_staged_is_accepted_with_room_for_the_import_alone(self):
        produced = self.comp.disk_bytes  # the estimate of what the import writes
        with mock.patch.object(self.manager, "free_bytes", return_value=1_600_000):
            self.assertLess(produced, 1_600_000)
            task = self.finish(self.manager.install(self.comp.id))
        self.assertEqual(task.status, "done", task.error)
        self.assertEqual(self.hub.ranges, [])

    def test_the_staged_files_count_as_held(self):
        registry = self.manager.registry
        staged = sum(f.size for f in self.comp.download_files)
        self.assertEqual(registry.partial_bytes(self.comp), staged)
        self.assertEqual(registry.install_bytes(self.comp)[1], self.comp.disk_bytes)
        self.assertEqual(registry.state(self.comp.id)["state"], "partial")

    def test_a_staged_file_found_wrong_is_priced_again_before_its_download(self):
        with self.source.open("r+b") as handle:
            handle.seek(-1, 2)
            byte = handle.read(1)
            handle.seek(-1, 2)
            handle.write(bytes([byte[0] ^ 1]))
        # Enough for the import alone: the task starts, finds the source wrong, and is
        # refused before downloading it again.
        with mock.patch.object(self.manager, "free_bytes", return_value=1_600_000):
            task = self.manager.install(self.comp.id)
            self.finish(task)
        self.assertNotEqual(task.status, "done")
        self.assertIn("GB free", task.error or "")
        self.assertEqual(self.hub.ranges, [])


class PlannerCommandLine(fixtures.ConvRotFixture):
    """``python -m zimage_consumer.budget --convrot-dir``: the directory is checked as the
    engine checks it (``models.convrot_component``); Triton is still taken as checked."""

    def plan(self):
        snapshot = self.root / S
        machine = self.tmp / "profile.json"
        synthetic.laptop().save(machine)
        args = ["--snapshot", str(snapshot), "--machine", str(machine), "--mode", "performance",
                "--size", "1024x1024", "--convrot-dir", str(self.directory), "--json"]
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            try:
                budget.main(args)
            except SystemExit as error:  # nothing else to plan: no transformer installed
                return f"exit {error.code}: {output.getvalue().strip()}", errors.getvalue()
        return json.loads(output.getvalue())["profile"]["dit"], errors.getvalue()

    def setUp(self):
        super().setUp()
        self.assertEqual(self.finish(self.manager.install(self.comp.id)).status, "done")
        snapshot = self.root / S
        base.write_bf16(snapshot / "text_encoder", names=("model.layers.0.weight", "model.layers.1.weight"))
        (snapshot / "text_encoder/config.json").write_text('{"num_hidden_layers":3}', encoding="utf-8")
        (snapshot / "vae/config.json").write_text(synthetic.inventory().vae_config, encoding="utf-8")

    def test_an_incomplete_convrot_is_not_planned(self):
        self.assertEqual(self.plan()[0], "convrot")
        self.index.unlink()
        next(iter(sorted(self.directory.glob("*.safetensors")))).unlink()
        self.assertFalse(self.manager.registry.available(self.comp.id))
        dit, errors = self.plan()
        self.assertNotEqual(dit, "convrot")
        self.assertIn("--convrot-dir", errors)

    def test_a_convrot_whose_config_differs_is_not_planned(self):
        config = json.loads(self.config.read_text(encoding="utf-8"))
        self.config.write_text(json.dumps({**config, "n_layers": 0}), encoding="utf-8")
        self.assertNotEqual(self.plan()[0], "convrot")

    def test_a_convrot_recorded_as_damaged_is_not_planned(self):
        self.manager.registry.record(self.comp.id, damaged={self.index.relative_to(self.root).as_posix(): "x"})
        self.assertNotEqual(self.plan()[0], "convrot")


if __name__ == "__main__":
    unittest.main()
