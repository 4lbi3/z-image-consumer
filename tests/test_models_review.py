"""The model manager after the external review of 0.2.0 (items 1, 4, 6, 7, 8 and 11 of
its findings): repairs of files damaged in place, shared records written by several
processes, a cancelled cast, the disk a resume needs, a measure with the compressed
transformer only, and ConvRot's own config and index. CPU only, local HTTP server."""

import contextlib
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import torch
from safetensors.torch import save_file

from zimage_consumer import downloads, models
from zimage_consumer.downloads import Manager
from zimage_consumer.models import Component, File, Registry, Source

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_models as base  # noqa: E402  (helpers only: its test cases run from their own module)

REPO, REVISION = base.REPO, base.REVISION
S = models.SNAPSHOT
ROOT = Path(__file__).resolve().parents[1]


def damage_header(path):
    """The first eight bytes (the header's length) changed, the file's length kept."""
    data = bytearray(path.read_bytes())
    data[:8] = (len(data) * 3).to_bytes(8, "little")
    path.write_bytes(bytes(data))


class Isolated(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.root = self.tmp / "models"

    def use(self, *components):
        patch = mock.patch.multiple(models, COMPONENTS=components, BY_ID={c.id: c for c in components}, PACKS={})
        patch.start()
        self.addCleanup(patch.stop)

    def serve(self, files):
        self.hub = base.FakeHub(files)
        self.addCleanup(self.hub.close)
        self.manager = Manager(self.root, endpoint=self.hub.endpoint, keep_free=0, timeout=10)
        return self.manager

    def finish(self, task, timeout=60):
        self.assertTrue(self.manager.wait(task, timeout=timeout), "the task did not finish")
        return task


def cast_fixture(tmp, shards=2):
    """A transformer published in float32 in ``shards`` shards and its index, and the bf16
    files the cast gives (as tools/fetch_weights.py makes them): (component, hub files)."""
    source = tmp / "hub"
    (source / "transformer").mkdir(parents=True)
    weight_map = {}
    names = []
    for i in range(1, shards + 1):
        shard = f"diffusion_pytorch_model-{i:05d}-of-{shards:05d}.safetensors"
        tensors = {f"layers.{i}.w": torch.arange(12, dtype=torch.float32).reshape(3, 4) / (7 + i),
                   f"layers.{i}.b": torch.full((4,), float(i))}
        save_file(tensors, str(source / "transformer" / shard), metadata={"format": "pt"})
        weight_map.update({name: shard for name in tensors})
        names.append(shard)
    index = {"metadata": {"total_size": 0}, "weight_map": weight_map}
    (source / models.TRANSFORMER_INDEX).write_text(json.dumps(index), encoding="utf-8")
    fetch = downloads._fetch_weights()
    expected = tmp / "expected"
    expected.mkdir()
    manifest = {"transformer_tensors": {}}
    for shard in names:
        fetch.convert_shard(source / "transformer" / shard, expected / shard, manifest)
    index["metadata"]["total_size"] = sum(2 * downloads._numel(t["shape"])
                                          for t in manifest["transformer_tensors"].values())
    fetch.write_json_atomic(expected / "index.json", index, indent=2)
    hub_index = (source / models.TRANSFORMER_INDEX).read_bytes()
    files, hub = [], {models.TRANSFORMER_INDEX: hub_index}
    for shard in names:
        f32, bf16 = (source / "transformer" / shard).read_bytes(), (expected / shard).read_bytes()
        hub[f"transformer/{shard}"] = f32
        files.append(File(f"{S}/transformer/{shard}", len(bf16), base.sha256(bf16), remote=f"transformer/{shard}",
                          remote_size=len(f32), remote_sha256=base.sha256(f32)))
    bf16_index = (expected / "index.json").read_bytes()
    files.append(File(f"{S}/{models.TRANSFORMER_INDEX}", len(bf16_index), base.sha256(bf16_index),
                      remote=models.TRANSFORMER_INDEX, remote_size=len(hub_index),
                      remote_git_blob=base.git_blob(hub_index)))
    comp = Component("transformer-bf16", "T", "exact", "dit", "bf16", f"{S}/transformer", tuple(files),
                     (Source("hub", REPO, REVISION, step="cast_bf16"),), sum(f.size for f in files))
    return comp, hub


def text_fixture(tmp, names=("model.layers.{i}.w",)):
    """A text encoder installed as it is downloaded: two bf16 shards and their index.
    ``names``: the tensors of shard ``i`` (a conversion quantizes only ``.weight`` matrices)."""
    source = tmp / "hub-text"
    source.mkdir(parents=True)
    weight_map, hub, files = {}, {}, []
    for i in (1, 2):
        shard = f"model-{i:05d}-of-00002.safetensors"
        tensors = {name.format(i=i): torch.full((8, 8), float(i), dtype=torch.bfloat16) for name in names}
        save_file(tensors, str(source / shard), metadata={"format": "pt"})
        weight_map.update({name: shard for name in tensors})
        data = (source / shard).read_bytes()
        hub[f"text_encoder/{shard}"] = data
        files.append(File(f"{S}/text_encoder/{shard}", len(data), base.sha256(data), remote=f"text_encoder/{shard}"))
    index = json.dumps({"metadata": {"total_size": 256}, "weight_map": weight_map}).encode()
    hub["text_encoder/model.safetensors.index.json"] = index
    files.append(File(f"{S}/text_encoder/model.safetensors.index.json", len(index), git_blob=base.git_blob(index),
                      remote="text_encoder/model.safetensors.index.json"))
    comp = Component("text-encoder-bf16", "Text", "exact", "text", "bf16", f"{S}/text_encoder", tuple(files),
                     (Source("hub", REPO, REVISION),), sum(f.size for f in files))
    return comp, hub


# ---- item 1: a file damaged in place, its length kept ----------------------------------------


class HeaderDamage(Isolated):
    """Item 1 (P1): a bf16 shard whose header is damaged, its length kept, makes the
    component partial; Resume (or Repair) from the page must download only that shard."""

    def test_the_cast_path_downloads_only_the_damaged_shard(self):
        comp, hub = cast_fixture(self.tmp)
        self.use(comp)
        self.serve(hub)
        self.assertEqual(self.finish(self.manager.install(comp.id)).status, "done")
        registry = Registry(self.root)
        self.assertTrue(registry.available(comp.id))
        shard = registry.path(comp.files[0])
        damage_header(shard)
        self.assertEqual(registry.state(comp.id)["state"], "partial")  # what the page offers Resume for
        self.hub.ranges.clear()
        task = self.finish(self.manager.install(comp.id))  # the page's Resume button
        self.assertEqual(task.status, "done", task.error)
        self.assertEqual([path for path, _ in self.hub.ranges], [comp.files[0].remote])  # that shard only
        self.assertTrue(registry.available(comp.id))
        self.assertEqual(models.file_sha256(shard), comp.files[0].sha256)
        self.assertEqual(self.finish(self.manager.verify(comp.id)).status, "done")

    def test_the_text_encoder_path_downloads_only_the_damaged_shard(self):
        comp, hub = text_fixture(self.tmp)
        self.use(comp)
        self.serve(hub)
        self.assertEqual(self.finish(self.manager.install(comp.id)).status, "done")
        registry = Registry(self.root)
        shard = registry.path(comp.files[1])
        damage_header(shard)
        self.assertEqual(registry.state(comp.id)["state"], "partial")
        self.hub.ranges.clear()
        task = self.finish(self.manager.install(comp.id))
        self.assertEqual(task.status, "done", task.error)
        self.assertEqual([path for path, _ in self.hub.ranges], [comp.files[1].remote])
        self.assertTrue(registry.available(comp.id))
        self.assertEqual(models.file_sha256(shard), comp.files[1].sha256)

    def test_a_kept_file_with_its_digest_right_is_not_downloaded_again(self):
        comp, hub = text_fixture(self.tmp)
        self.use(comp)
        self.serve(hub)
        self.finish(self.manager.install(comp.id))
        registry = Registry(self.root)
        index = registry.path(comp.files[-1])
        index.unlink()  # an install stopped before its last file
        self.hub.ranges.clear()
        task = self.finish(self.manager.install(comp.id))
        self.assertEqual(task.status, "done", task.error)
        self.assertEqual([path for path, _ in self.hub.ranges], [comp.files[-1].remote])
        self.assertIsNotNone(registry.records()[comp.id]["verified"])  # the kept shards were hashed now


# ---- item 4: shared records written by several processes -------------------------------------

WRITER = """
import sys
from zimage_consumer.models import Registry
root, id_, count = sys.argv[1], sys.argv[2], int(sys.argv[3])
for i in range(count):
    Registry(root).record(id_, **{f"k{i}": "%064x" % i})
"""


class SharedRecords(Isolated):
    """Item 4 (P2): two Registry instances (the page's server, the command line) updating
    different components both keep their updates; so do a cast and another component's
    install writing CONVERSION.json."""

    def test_a_record_read_before_another_process_wrote_does_not_erase_it(self):
        first, second = Registry(self.root), Registry(self.root)
        first.record("triton", ok=True)  # a record already there
        read, written = threading.Event(), threading.Event()
        real = Path.read_text
        thread = threading.Thread(target=lambda: first.record("transformer-bf16", files={"a": {"sha256": "1"}}))

        def slow(path, *args, **kwargs):
            text = real(path, *args, **kwargs)
            if path.name == models.STATE_FILE and threading.current_thread() is thread and not read.is_set():
                read.set()  # the first update has read the record: the other one writes meanwhile
                written.wait(2)
            return text

        with mock.patch.object(Path, "read_text", slow):
            thread.start()
            self.assertTrue(read.wait(5))
            other = threading.Thread(target=lambda: (second.record("text-encoder-bf16", files={"b": {"sha256": "2"}}),
                                                     written.set()))
            other.start()
            thread.join(10)
            other.join(10)
        records = Registry(self.root).records()
        self.assertEqual(records["transformer-bf16"]["files"], {"a": {"sha256": "1"}})
        self.assertEqual(records["text-encoder-bf16"]["files"], {"b": {"sha256": "2"}})

    def test_two_processes_writing_different_components_keep_every_record(self):
        self.root.mkdir(parents=True)
        count = 60
        processes = [subprocess.Popen([sys.executable, "-c", WRITER, str(self.root), id_, str(count)], cwd=ROOT,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                     for id_ in ("transformer-bf16", "text-encoder-bf16")]
        outputs = [p.communicate(timeout=120)[0] for p in processes]
        for process, output in zip(processes, outputs):
            self.assertEqual(process.returncode, 0, output)
        records = Registry(self.root).records()
        for id_ in ("transformer-bf16", "text-encoder-bf16"):
            self.assertEqual(sorted(records[id_]), sorted(f"k{i}" for i in range(count)), id_)
            self.assertEqual(records[id_]["k7"], "%064x" % 7)

    def test_a_cast_keeps_what_another_install_recorded_in_conversion_json(self):
        comp, hub = cast_fixture(self.tmp)
        text, text_hub = text_fixture(self.tmp)
        self.use(comp, text)
        manager = self.serve({**hub, **text_hub})
        other = Manager(self.root, endpoint=self.hub.endpoint, keep_free=0, timeout=10)  # the command line
        real = manager._run
        done = []

        def run(task, command, timeout=None):
            if not done:  # while the first shard is cast, the other process installs the text encoder
                done.append(other.wait(other.install(text.id), timeout=60))
            return real(task, command, timeout)

        with mock.patch.object(manager, "_run", side_effect=run):
            task = self.finish(manager.install(comp.id))
        self.assertEqual(task.status, "done", task.error)
        self.assertEqual(done, [True])
        record = json.loads((self.root / S / "CONVERSION.json").read_text(encoding="utf-8"))
        for file in (*comp.files, *text.files):
            self.assertTrue(record["files"][file.path.split("/", 1)[1]]["done"], file.path)
        for file in text.files:
            self.assertEqual(record["files"][file.path.split("/", 1)[1]]["hub_sha256"], file.sha256)
        self.assertEqual(len(record["transformer_tensors"]), 4)
        registry = Registry(self.root)
        self.assertEqual(registry.installed(), {comp.id, text.id})
        self.assertEqual(set(registry.records()), {comp.id, text.id})


# ---- item 6: a cancelled cast ----------------------------------------------------------------

SLOW_CAST = """
import sys, time
sys.path.insert(0, {tools!r})
import fetch_weights
real = fetch_weights.tensor_sha256
calls = []

def slow(tensor):
    calls.append(1)
    if len(calls) == 2:  # the second tensor of the shard: the first one is written
        print("casting the second tensor", flush=True)
        time.sleep(120)
    return real(tensor)

fetch_weights.tensor_sha256 = slow
import runpy
runpy.run_path({cast!r}, run_name="__main__")
"""


class CancelledCast(Isolated):
    """Item 6 (P2): a cast stopped by Cancel while its subprocess writes leaves none of
    its outputs in the models directory, and keeps the float32 download for Resume."""

    def test_a_real_cancel_removes_the_childs_outputs_and_resume_does_not_download_again(self):
        comp, hub = cast_fixture(self.tmp, shards=1)
        self.use(comp)
        self.serve(hub)
        slow = self.tmp / "slow_cast.py"
        slow.write_text(SLOW_CAST.format(tools=str(downloads.TOOLS), cast=str(downloads.TOOLS / "cast_bf16.py")),
                        encoding="utf-8")
        real = self.manager._run

        def run(task, command, timeout=None):  # the same subprocess, slowed down at its second tensor
            return real(task, [command[0], str(slow), *command[2:]], timeout)

        with mock.patch.object(self.manager, "_run", side_effect=run):
            task = self.manager.install(comp.id)
            deadline = time.monotonic() + 60
            while not any("second tensor" in line for line in list(task.log)) and time.monotonic() < deadline:
                time.sleep(0.05)
            transformer = self.root / S / "transformer"
            self.assertTrue(list(transformer.glob("*.zic-new.tmp")), "the child is writing its output")
            self.assertTrue(self.manager.cancel(task.id))
            self.finish(task)
        self.assertEqual(task.status, "cancelled", task.error)
        self.assertEqual(sorted(p.name for p in transformer.iterdir()), [])  # none of the cast's files
        part = self.root / models.STAGING / comp.id / (comp.files[0].remote.replace("/", "__") + ".part")
        self.assertEqual(part.stat().st_size, comp.files[0].remote_size)  # the download is kept
        self.hub.ranges.clear()
        task = self.finish(self.manager.install(comp.id))  # Resume, with the real cast
        self.assertEqual(task.status, "done", task.error)
        self.assertNotIn(comp.files[0].remote, [path for path, _ in self.hub.ranges])  # not downloaded again
        self.assertTrue(Registry(self.root).available(comp.id))
        self.assertEqual([p.name for p in transformer.iterdir() if "zic-new" in p.name], [])


# ---- item 7: the disk a resume needs ---------------------------------------------------------


class ResumeDisk(Isolated):
    """Item 7 (P2): the disk check of a resume counts only the files still to make. The
    reviewer's case: the first two bf16 shards in place; the last float32 shard and its
    bf16 cast take 7.01 GB at most, plus the reserve; 10 GB free is enough."""

    def check(self, free):
        manager = Manager(self.root, keep_free=models.KEEP_FREE)
        shards = models.component("transformer-bf16").files
        placed = {shards[0].path, shards[1].path}
        with mock.patch.object(Registry, "in_place", lambda registry, file, done=None: file.path in placed,
                               create=True), \
                mock.patch.object(Manager, "free_bytes", return_value=free), \
                mock.patch.object(Manager, "_enqueue", side_effect=lambda task: task):  # not started
            return manager.install("transformer-bf16")

    def test_the_reviewers_case(self):
        files = models.component("transformer-bf16").files
        peak = files[2].remote_size + files[2].size  # the last float32 shard and its cast
        self.assertEqual(round(peak / models.GB, 2), 7.01)
        self.assertEqual(self.check(10 * models.GB).components, ["transformer-bf16"])
        with self.assertRaises(downloads.Refused) as refused:
            self.check(peak + models.KEEP_FREE - 1)  # just under the remaining peak and the reserve
        self.assertIn("needs 7.0 GB", str(refused.exception))
        self.check(peak + models.KEEP_FREE)

    def test_files_in_place_are_those_kept(self):
        comp, hub = cast_fixture(self.tmp)
        self.use(comp)
        self.serve(hub)
        self.finish(self.manager.install(comp.id))
        registry = Registry(self.root)
        index = comp.files[-1]
        self.assertEqual(registry.plan_bytes([comp.id])[2], 0)  # everything in place
        registry.path(index).unlink()  # stopped before its last file
        self.assertEqual(registry.plan_bytes([comp.id])[2], index.remote_size + index.size)
        record = json.loads((self.root / S / "CONVERSION.json").read_text(encoding="utf-8"))
        record["files"][comp.files[0].path.split("/", 1)[1]]["done"] = False  # not recorded: made again
        (self.root / S / "CONVERSION.json").write_text(json.dumps(record), encoding="utf-8")
        first = comp.files[0]  # then the index, the first shard's cast already there
        self.assertEqual(registry.plan_bytes([comp.id])[2], max(first.remote_size + first.size,
                                                                first.size + index.remote_size + index.size))


# ---- item 8: a measure with the compressed transformer only ----------------------------------


class MeasureWithDf11(Isolated):
    """Item 8 (P2): with DF11 and the bf16 text encoder only (the exact mode runs), the
    panel's Measure makes a new profile: the arguments the manager gives, and the paths
    tools/calibrate.py then reads, never ask for the bf16 transformer."""

    def setUp(self):
        super().setUp()
        snapshot = self.root / S
        base.write_bf16(snapshot / "text_encoder")
        self.df11 = self.root / f"{S}-lossless" / "transformer"
        self.df11.mkdir(parents=True)
        self.profile = self.tmp / "profile.json"
        self.manager = Manager(self.root, profile=self.profile)

    def command(self):
        seen = []
        installed = {"base", "transformer-df11", "text-encoder-bf16"}
        with mock.patch.object(Registry, "installed", lambda registry: installed), \
                mock.patch.object(self.manager, "_run", side_effect=lambda task, command, timeout=None:
                                  seen.append(command)):
            self.assertTrue(self.manager.registry.mode_ready("exact"))  # DF11 and the bf16 text encoder
            self.manager._calibrate(downloads.Task("calibrate", str(self.profile)))
        self.assertEqual(len(seen), 1)
        return seen[0]

    def test_the_manager_asks_for_the_quick_measure_and_reads_df11(self):
        command = self.command()
        self.assertEqual(Path(command[1]).name, "calibrate.py")
        self.assertIn("--quick", command)
        self.assertEqual(Path(command[command.index("--disk-dir") + 1]), self.df11)

    def test_calibrate_writes_a_profile_without_the_bf16_transformer(self):
        calibrate = base.load_tool("calibrate")
        command = self.command()
        read = []
        GiB = 2**30
        mocks = {"device_count_before_cuda": lambda: (None, None),
                 "measure_context": lambda before=None: (6 * GiB, GiB // 2, "test"),
                 "measure_copies": lambda: (10e9, 0.1), "measure_dequant": lambda: 50e9,
                 "measure_lossless": lambda: 200e9,
                 "measure_disk": lambda directory: read.append(("disk", Path(directory))) or 2e9,
                 "measure_blocks": lambda snapshot, tokens: {t: t * 1e-5 for t in tokens},
                 "measure_into": lambda *args, **kwargs: False,
                 "measure_decodes": lambda snapshot, sizes: {s * s: s * s * 1e-6 for s in (512, 768, 1024)},
                 "measure_decode_paths": lambda: {"move_Bps": 10e9, "read_Bps": 8e9, "write_Bps": 8e9,
                                                  "scratch_s_per_GiB": 1.0},
                 "measure_decode_probes": lambda snapshot, machine: (1.0, [{"seconds": 1.0}, {"seconds": 1.2}]),
                 "run_image": lambda *args: read.append(("image", args))}
        with contextlib.ExitStack() as stack:
            for name, function in mocks.items():
                stack.enter_context(mock.patch.object(calibrate, name, function))
            stack.enter_context(mock.patch.object(torch.cuda, "get_device_name", return_value="test GPU"))
            stack.enter_context(mock.patch.object(torch.cuda, "mem_get_info", return_value=(5 * GiB, 6 * GiB)))
            stack.enter_context(mock.patch.object(torch.cuda, "empty_cache"))
            stack.enter_context(mock.patch("sys.argv", ["calibrate.py", *command[2:]]))
            stack.enter_context(mock.patch("builtins.print"))
            calibrate.main()
        self.assertEqual(read, [("disk", self.df11)])  # no real image: it would open the bf16 transformer
        profile = json.loads(self.profile.read_text(encoding="utf-8"))
        self.assertEqual(profile["disk_Bps"], 2e9)

    def test_calibrate_alone_falls_back_to_the_quick_measure(self):
        calibrate = base.load_tool("calibrate")
        snapshot = self.root / S
        self.assertEqual(calibrate.full_probe_missing(snapshot), ["transformer"])
        base.write_bf16(snapshot / "transformer")
        self.assertEqual(calibrate.full_probe_missing(snapshot), [])


# ---- item 11: ConvRot's own config and index -------------------------------------------------

INT8_INDEX = Path(models.TRANSFORMER_INDEX).name


class ConvRotFixture(Isolated):
    """ConvRot's component, imported from a tiny Comfy-Org-style file served over local
    HTTP, in three shards; the base files it needs. No test of its own: other modules
    build on it."""

    def setUp(self):
        super().setUp()
        import test_import_comfy as comfy
        orig = comfy.originals()
        comfy_path = self.tmp / "comfy.safetensors"
        comfy.comfy_file(orig, comfy_path)
        real = models.component("transformer-convrot")
        shards = [Path(f.path).name for f in real.files if f.path.endswith(".safetensors")
                  and not f.path.startswith(models.STAGING)]
        self.assertEqual(len(shards), 3)
        names = sorted(orig)
        weight_map = {name: shards[min(2, i * 3 // len(names))] for i, name in enumerate(names)}
        hub_index = json.dumps({"metadata": {}, "weight_map": weight_map}).encode()
        config = json.dumps({"dim": 256, "n_heads": 2, "n_refiner_layers": 0, "n_layers": 1}).encode()
        text_config = json.dumps({"num_hidden_layers": 1}).encode()
        vae_config = b'{"latent_channels": 16}'
        save_file({"decoder.w": torch.zeros(4, dtype=torch.bfloat16)}, str(self.tmp / "vae.safetensors"))
        vae = (self.tmp / "vae.safetensors").read_bytes()
        hub = {"transformer/config.json": config, "text_encoder/config.json": text_config,
               "vae/config.json": vae_config, "vae/diffusion_pytorch_model.safetensors": vae,
               models.COMFY_FILE: comfy_path.read_bytes(), models.TRANSFORMER_INDEX: hub_index}
        base_comp = Component("base", "Base", "base", "base", None, S, tuple(
            File(f"{S}/{name}", len(data), base.sha256(data), remote=name)
            for name, data in hub.items() if not name.startswith(("split_files", models.TRANSFORMER_INDEX))),
            (Source("hub", REPO, REVISION),), 10**4)
        staged = tuple(File(f.path, len(hub[f.remote]), base.sha256(hub[f.remote]), remote=f.remote)
                       for f in real.files if f.path.startswith(models.STAGING))
        self.comp = replace(real, files=tuple(f for f in real.files if not f.path.startswith(models.STAGING))
                            + staged, sources=(Source("hub", REPO, REVISION, step="import_comfy",
                                                      requires=("base",)),), disk_bytes=10**6)
        self.use(base_comp, self.comp)
        self.serve(hub)
        base.write_bf16(self.root / S / "text_encoder")
        self.directory = self.root / f"{S}-convrot" / "transformer"
        self.config, self.index = self.directory / "config.json", self.directory / INT8_INDEX

    def engine(self):
        """Engine.refresh_weights on this models directory, Triton taken as checked."""
        from types import SimpleNamespace
        from zimage_consumer.engine import Engine
        snapshot = self.root / S
        stub = SimpleNamespace(snapshot=snapshot, fp8_dir=Path(f"{snapshot}-fp8"),
                               lossless_dir=Path(f"{snapshot}-lossless"), lossless_wanted=False,
                               convrot_dir=Path(f"{snapshot}-convrot"), convrot_error=None,
                               triton_ready=lambda: True)
        Engine.refresh_weights(stub)
        return stub



class ConvRotFiles(ConvRotFixture):
    """Item 11 (P2): ConvRot's config.json and index, written by the import, are recorded,
    verified and repaired; without its config the component is not available, and the
    engine's inventory builds again once it is repaired."""

    def test_the_registry_lists_them(self):
        files = {Path(f.path).name for f in models.component("transformer-convrot").files
                 if not f.path.startswith(models.STAGING)}
        self.assertTrue({"config.json", INT8_INDEX, "CONVERSION_INT8.json"} <= files)

    def test_a_missing_config_is_not_available_and_repair_restores_it(self):
        self.assertEqual(self.finish(self.manager.install(self.comp.id)).status, "done")
        registry = Registry(self.root)
        self.assertTrue(registry.available(self.comp.id))
        self.assertIsNotNone(self.engine().convrot)
        config = self.config.read_bytes()
        self.config.unlink()
        self.assertFalse(registry.available(self.comp.id))
        recorded = registry.records()[self.comp.id]["files"]
        self.assertEqual(recorded[self.config.relative_to(self.root).as_posix()]["sha256"], base.sha256(config))
        self.assertEqual(recorded[self.index.relative_to(self.root).as_posix()]["sha256"],
                         models.file_sha256(self.index))
        self.assertEqual(registry.state(self.comp.id)["state"], "partial")  # Resume, from the page
        stub = self.engine()  # the engine does not fail on it: ConvRot is just not there
        self.assertIsNone(stub.convrot)
        self.assertNotIn("convrot", stub.allowed["dit"])
        self.hub.ranges.clear()
        task = self.finish(self.manager.install(self.comp.id))
        self.assertEqual(task.status, "done", task.error)
        self.assertEqual(self.hub.ranges, [])  # made again here, not the 6.2 GB import
        self.assertEqual(self.config.read_bytes(), config)
        self.assertTrue(registry.available(self.comp.id))
        stub = self.engine()
        self.assertIsNotNone(stub.convrot)
        self.assertTrue(stub.convrot.compiled)
        self.assertIn("convrot", stub.allowed["dit"])
        self.assertEqual(self.finish(self.manager.verify(self.comp.id)).status, "done")

    def test_a_changed_config_or_index_is_found_and_repaired(self):
        self.finish(self.manager.install(self.comp.id))
        registry = Registry(self.root)
        for path in (self.config, self.index):
            with self.subTest(path.name):
                before = path.read_bytes()
                path.write_bytes(before.replace(b"{", b"{ ", 1))
                task = self.finish(self.manager.verify(self.comp.id))
                self.assertEqual(task.status, "failed")
                self.assertIn(path.name, task.error)
                self.assertFalse(registry.available(self.comp.id))
                task = self.finish(self.manager.install(self.comp.id))  # Repair
                self.assertEqual(task.status, "done", task.error)
                self.assertEqual(path.read_bytes(), before)
                self.assertTrue(registry.available(self.comp.id))

    def test_an_import_made_before_the_records_is_checked_without_them(self):
        self.finish(self.manager.install(self.comp.id))
        registry = Registry(self.root)
        for path in (self.config, self.index):  # as an import made before this fix left them
            registry.update(lambda data, key=path.relative_to(self.root).as_posix():
                            data[self.comp.id]["files"].pop(key))
        result = registry.verify(self.comp.id)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["unchecked"], [])
        index = json.loads(self.index.read_text(encoding="utf-8"))
        index["weight_map"][next(iter(index["weight_map"]))] = "elsewhere.safetensors"
        self.index.write_text(json.dumps(index), encoding="utf-8")
        result = registry.verify(self.comp.id)
        self.assertIn("shards", result["files"][self.index.relative_to(self.root).as_posix()])


if __name__ == "__main__":
    unittest.main()
