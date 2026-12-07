"""The model manager (docs/models.md) against a local HTTP server with small fake files:
progress and resume, a wrong digest, a full disk, cancel, what the registry sees as
installed, and the planner gated on it. CPU only; nothing is downloaded from the internet."""

import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import http.client
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import torch
from safetensors.torch import save_file

from zimage_consumer import budget, downloads, models, triton_setup
from zimage_consumer.downloads import Manager, Refused
from zimage_consumer.models import Component, File, Registry, Source

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synthetic  # noqa: E402

REPO, REVISION = "Example/Fake", "0123abc"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def git_blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


class FakeHub:
    """Files at /REPO/resolve/REVISION/PATH, with HTTP ranges. ``cut``: bytes after which the
    first response of a file is cut (a dropped connection); ``delay``: seconds per 64 KiB."""

    def __init__(self, files):
        self.files = dict(files)
        self.corrupt = set()
        self.cut = {}
        self.delay = 0.0
        self.ranges = []  # (path, Range header or None)
        self.sent = 0
        hub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                prefix = f"/{REPO}/resolve/{REVISION}/"
                path = self.path[len(prefix):] if self.path.startswith(prefix) else None
                if path not in hub.files:
                    self.send_response(HTTPStatus.NOT_FOUND)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                data = hub.files[path]
                if path in hub.corrupt:
                    data = bytes([data[0] ^ 1]) + data[1:]
                header = self.headers.get("Range")
                hub.ranges.append((path, header))
                start = int(header.split("=")[1].split("-")[0]) if header else 0
                if start >= len(data):
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                body = data[start:]
                self.send_response(HTTPStatus.PARTIAL_CONTENT if header else HTTPStatus.OK)
                if header:
                    self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                cut = hub.cut.pop(path, None)
                if cut is not None:
                    body = body[:cut]
                try:
                    for offset in range(0, len(body), 65536):
                        piece = body[offset:offset + 65536]
                        self.wfile.write(piece)
                        hub.sent += len(piece)
                        if hub.delay:
                            time.sleep(hub.delay)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return
                if cut is not None:
                    self.close_connection = True

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.endpoint = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


BIG = bytes((i * 7919) % 251 for i in range(3 * 2**20 + 123))  # 3 MiB and a bit
SMALL = b'{"a": 1}\n'
OTHER = b"hello weights" * 1000


def fake_registry(big=BIG):
    """Two components: ``base`` (two files, one checked by SHA-256 and one by git blob id)
    and ``weights`` (one large file), both installed as downloaded."""
    base = Component("base", "Base", "base", "base", None, "Snap",
                     (File("Snap/config.json", len(SMALL), git_blob=git_blob(SMALL), remote="config.json"),
                      File("Snap/other.bin", len(OTHER), sha256(OTHER), remote="other.bin")),
                     (Source("hub", REPO, REVISION),), len(SMALL) + len(OTHER))
    weights = Component("weights", "Weights", "exact", "base", None, "Snap/weights",
                        (File("Snap/weights/big.bin", len(big), sha256(big), remote="weights/big.bin"),),
                        (Source("hub", REPO, REVISION, requires=("base",)),), len(big))
    components = (base, weights)
    return mock.patch.multiple(models, COMPONENTS=components, BY_ID={c.id: c for c in components},
                               PACKS={"exact": {"title": "Exact", "dit": (), "text": ()}})


class Downloads(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.root = self.tmp / "models"
        self.hub = FakeHub({"config.json": SMALL, "other.bin": OTHER, "weights/big.bin": BIG})
        self.addCleanup(self.hub.close)
        patch = fake_registry()
        patch.start()
        self.addCleanup(patch.stop)
        self.manager = Manager(self.root, endpoint=self.hub.endpoint, keep_free=0, timeout=10, retries=3)
        self.manager._retry = self._fast_retry(self.manager._retry)
        # Something outside the models directory, beside it: never touched.
        self.outside = self.tmp / "keep.part"
        self.outside.write_bytes(b"not the manager's")

    def _fast_retry(self, retry):
        def fast(task, failures, error):
            with mock.patch.object(downloads.time, "sleep"), mock.patch.object(downloads.time, "monotonic",
                                                                                side_effect=itertools_count()):
                return retry(task, failures, error)
        return fast

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_task(self, task, timeout=30):
        self.assertTrue(self.manager.wait(task, timeout=timeout), "the task did not finish")
        return task

    def part(self):
        return self.root / models.STAGING / "weights" / "weights__big.bin.part"

    def test_progress_and_a_dropped_connection_resume(self):
        self.hub.cut["weights/big.bin"] = 1_000_000  # the first response stops there
        seen = []
        self.manager.on_change = lambda: seen.append(self.manager.current.state() if self.manager.current else None)
        task = self.run_task(self.manager.install("weights"))
        self.assertEqual(task.status, "done", task.error)
        self.assertEqual(task.components, ["base", "weights"])  # its requirement first
        self.assertEqual((self.root / "Snap/weights/big.bin").read_bytes(), BIG)
        ranges = [r for p, r in self.hub.ranges if p == "weights/big.bin"]
        self.assertEqual(ranges[0], None)
        self.assertEqual(ranges[1], "bytes=1000000-")  # resumed, not started again
        self.assertEqual(task.done_bytes, task.total_bytes)
        self.assertEqual(task.total_bytes, len(SMALL) + len(OTHER) + len(BIG))
        progress = [s["done_bytes"] for s in seen if s]
        self.assertEqual(progress, sorted(progress))  # never backwards
        registry = Registry(self.root)
        self.assertEqual(registry.installed(), {"base", "weights"})
        self.assertEqual(registry.state("weights")["state"], "available")
        self.assertFalse((self.root / models.STAGING / "weights").exists())  # its staging removed
        record = registry.records()["weights"]
        self.assertEqual(record["files"]["Snap/weights/big.bin"]["sha256"], sha256(BIG))

    def test_an_interrupted_download_resumes_from_its_partial_file(self):
        self.run_task(self.manager.install("base"))
        self.part().parent.mkdir(parents=True, exist_ok=True)
        (self.root / models.STAGING / downloads.MARKER).touch()
        self.part().write_bytes(BIG[:2_000_000])
        self.assertEqual(Registry(self.root).state("weights")["state"], "partial")
        self.assertEqual(Registry(self.root).state("weights")["partial_bytes"], 2_000_000)
        sent = self.hub.sent
        task = self.run_task(self.manager.install("weights"))
        self.assertEqual(task.status, "done", task.error)
        self.assertEqual(self.hub.sent - sent, len(BIG) - 2_000_000)  # only the rest
        self.assertEqual(self.hub.ranges[-1], ("weights/big.bin", "bytes=2000000-"))
        self.assertEqual((self.root / "Snap/weights/big.bin").read_bytes(), BIG)

    def test_a_wrong_digest_is_refused_and_only_its_partial_file_removed(self):
        self.run_task(self.manager.install("base"))
        # A partial file of another component, and the base already installed: untouched.
        other = self.root / models.STAGING / "other" / "x.part"
        other.parent.mkdir(parents=True)
        other.write_bytes(b"someone's partial")
        self.hub.corrupt.add("weights/big.bin")
        task = self.run_task(self.manager.install("weights"))
        self.assertEqual(task.status, "failed")
        self.assertIn("differs", task.error)
        self.assertFalse(self.part().exists())  # its own partial file
        self.assertFalse((self.root / "Snap/weights/big.bin").exists())  # never put in place
        self.assertTrue(other.exists())
        self.assertEqual(self.outside.read_bytes(), b"not the manager's")
        self.assertEqual((self.root / "Snap/config.json").read_bytes(), SMALL)
        self.assertEqual(Registry(self.root).state("weights")["state"], "missing")
        self.hub.corrupt.clear()
        task = self.run_task(self.manager.install("weights"))  # a new try works
        self.assertEqual(task.status, "done", task.error)

    def test_a_wrong_git_blob_is_refused_too(self):
        self.hub.corrupt.add("config.json")
        task = self.run_task(self.manager.install("base"))
        self.assertEqual(task.status, "failed")
        self.assertIn("git blob id", task.error)
        self.assertFalse((self.root / "Snap/config.json").exists())

    def test_a_full_disk_is_refused_before_anything_is_written(self):
        with mock.patch.object(Manager, "free_bytes", return_value=len(BIG) // 2):
            with self.assertRaises(Refused) as refused:
                self.manager.install("weights")
        self.assertIn("free", str(refused.exception))
        self.assertFalse(self.root.exists())
        self.assertIsNone(self.manager.current)
        self.assertFalse(self.manager.queue)

    def test_the_disk_check_counts_what_partial_files_hold(self):
        self.run_task(self.manager.install("base"))
        self.part().parent.mkdir(parents=True, exist_ok=True)
        (self.root / models.STAGING / downloads.MARKER).touch()
        self.part().write_bytes(BIG[:2_000_000])
        free = len(BIG) - 2_000_000 + 10
        with mock.patch.object(Manager, "free_bytes", return_value=free):
            task = self.manager.install("weights")  # what is held is not needed again
        self.assertEqual(self.run_task(task).status, "done", task.error)

    def test_cancel_keeps_the_partial_file_and_a_new_task_resumes(self):
        self.run_task(self.manager.install("base"))
        self.hub.delay = 0.02
        task = self.manager.install("weights")
        deadline = time.monotonic() + 20
        while task.file_done < 300_000 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(self.manager.cancel(task.id))
        self.run_task(task)
        self.assertEqual(task.status, "cancelled")
        held = self.part().stat().st_size
        self.assertGreater(held, 0)
        self.assertLess(held, len(BIG))
        self.assertEqual(Registry(self.root).state("weights")["state"], "partial")
        self.hub.delay = 0.0
        task = self.run_task(self.manager.install("weights"))
        self.assertEqual(task.status, "done", task.error)
        self.assertEqual(self.hub.ranges[-1], ("weights/big.bin", f"bytes={held}-"))
        self.assertEqual((self.root / "Snap/weights/big.bin").read_bytes(), BIG)

    def test_a_queued_task_can_be_cancelled(self):
        queued = downloads.Task("verify", "weights")
        self.manager.queue.append(queued)  # no worker: it waits
        self.assertTrue(self.manager.cancel(queued.id))
        self.assertEqual(queued.status, "cancelled")
        self.assertFalse(self.manager.queue)
        self.assertFalse(self.manager.cancel(12345))

    def test_a_component_being_installed_is_not_queued_twice(self):
        self.hub.delay = 0.02
        first = self.manager.install("weights")
        with self.assertRaises(Refused):
            self.manager.install("base")  # part of the running task
        self.manager.cancel(first.id)
        self.run_task(first)

    def test_nothing_to_do_is_refused(self):
        self.run_task(self.manager.install("weights"))
        with self.assertRaises(Refused):
            self.manager.install("weights")
        with self.assertRaises(ValueError):
            self.manager.install("nothing-like-this")

    def test_verify_finds_a_changed_file(self):
        self.run_task(self.manager.install("weights"))
        task = self.run_task(self.manager.verify("weights"))
        self.assertEqual(task.status, "done", task.error)
        path = self.root / "Snap/weights/big.bin"
        data = bytearray(path.read_bytes())
        data[10] ^= 1
        path.write_bytes(bytes(data))
        task = self.run_task(self.manager.verify("weights"))
        self.assertEqual(task.status, "failed")
        self.assertIn("differs", task.error)

    def test_never_removes_outside_its_staging_area(self):
        (self.root / models.STAGING).mkdir(parents=True)
        (self.root / models.STAGING / downloads.MARKER).touch()
        for path in (self.outside, self.root / "Snap" / "x.part",
                     self.root / models.STAGING / ".." / ".." / "keep.part"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.manager._remove_own(path)
        self.assertTrue(self.outside.exists())
        # An unmarked staging directory (not this manager's) is not used either.
        (self.root / models.STAGING / downloads.MARKER).unlink()
        with self.assertRaises(ValueError):
            self.manager._remove_own(self.root / models.STAGING / "weights" / "a.part")


class Cast(unittest.TestCase):
    """The original transformer: float32 shards downloaded, cast to bf16 by fetch_weights.py's
    own conversion, checked against the pinned bf16 digest; the index rewritten last; and
    CONVERSION.json kept in fetch_weights.py's format."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        source = self.tmp / "hub"
        (source / "transformer").mkdir(parents=True)
        shard = "diffusion_pytorch_model-00001-of-00001.safetensors"
        save_file({"w": torch.arange(6, dtype=torch.float32).reshape(2, 3) / 7, "b": torch.ones(3)},
                  str(source / "transformer" / shard), metadata={"format": "pt"})
        index = {"metadata": {"total_size": 36}, "weight_map": {"w": shard, "b": shard}}
        (source / models.TRANSFORMER_INDEX).write_text(json.dumps(index), encoding="utf-8")
        f32 = (source / "transformer" / shard).read_bytes()
        hub_index = (source / models.TRANSFORMER_INDEX).read_bytes()
        # The expected bf16 files: the same conversion, done here.
        fetch = downloads._fetch_weights()
        manifest = {"transformer_tensors": {}}
        expected = self.tmp / "expected"
        expected.mkdir()
        fetch.convert_shard(source / "transformer" / shard, expected / shard, manifest)
        index["metadata"]["total_size"] = 18
        fetch.write_json_atomic(expected / "index.json", index, indent=2)
        bf16, bf16_index = (expected / shard).read_bytes(), (expected / "index.json").read_bytes()
        S = models.SNAPSHOT
        self.comp = Component(
            "transformer-bf16", "T", "exact", "dit", "bf16", f"{S}/transformer",
            (File(f"{S}/transformer/{shard}", len(bf16), sha256(bf16), remote=f"transformer/{shard}",
                  remote_size=len(f32), remote_sha256=sha256(f32)),
             File(f"{S}/{models.TRANSFORMER_INDEX}", len(bf16_index), sha256(bf16_index),
                  remote=models.TRANSFORMER_INDEX, remote_size=len(hub_index), remote_git_blob=git_blob(hub_index))),
            (Source("hub", REPO, REVISION, step="cast_bf16"),), len(bf16))
        patch = mock.patch.multiple(models, COMPONENTS=(self.comp,), BY_ID={self.comp.id: self.comp}, PACKS={})
        patch.start()
        self.addCleanup(patch.stop)
        self.hub = FakeHub({f"transformer/{shard}": f32, models.TRANSFORMER_INDEX: hub_index})
        self.addCleanup(self.hub.close)
        self.root = self.tmp / "models"
        self.manager = Manager(self.root, endpoint=self.hub.endpoint, keep_free=0)
        self.shard, self.f32 = shard, f32

    def test_cast_checked_and_recorded_as_fetch_weights_does(self):
        task = self.manager.install(self.comp.id)
        self.assertTrue(self.manager.wait(task, timeout=60))
        self.assertEqual(task.status, "done", task.error)
        snapshot = self.root / models.SNAPSHOT
        self.assertTrue(Registry(self.root).available(self.comp.id))
        self.assertIsNotNone(models.bf16_component(snapshot, "transformer"))
        record = json.loads((snapshot / "CONVERSION.json").read_text(encoding="utf-8"))
        entry = record["files"][f"transformer/{self.shard}"]
        self.assertEqual(entry["hub_sha256"], sha256(self.f32))
        self.assertEqual(entry["converted_sha256"], self.comp.files[0].sha256)
        self.assertTrue(entry["done"])
        self.assertEqual(set(record["transformer_tensors"]), {"w", "b"})
        self.assertNotIn("converted_index_sha256", record)  # the text encoder is not there: not complete
        self.assertFalse(any((self.root / models.STAGING).rglob("*.part")))  # the float32 shard is gone

    def test_a_cast_that_does_not_give_the_pinned_bytes_is_removed(self):
        from dataclasses import replace
        wrong = replace(self.comp, files=(replace(self.comp.files[0], sha256="0" * 64), self.comp.files[1]))
        with mock.patch.multiple(models, COMPONENTS=(wrong,), BY_ID={wrong.id: wrong}):
            task = self.manager.install(wrong.id)
            self.assertTrue(self.manager.wait(task, timeout=60))
        self.assertEqual(task.status, "failed")
        self.assertIn("bf16 cast", task.error)
        transformer = self.root / models.SNAPSHOT / "transformer"
        self.assertFalse(any(transformer.glob("*.safetensors*")))  # neither the result nor its temporary


def itertools_count():
    import itertools
    return (float(i) * 100 for i in itertools.count())


# ---- the real registry -------------------------------------------------------------------


def write_bf16(directory, names=("a", "b")):
    """A tiny diffusers-style component: one shard and its index."""
    directory.mkdir(parents=True, exist_ok=True)
    shard = "model-00001-of-00001.safetensors"
    save_file({n: torch.zeros(2, 2, dtype=torch.bfloat16) for n in names}, str(directory / shard))
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 16}, "weight_map": {n: shard for n in names}}), encoding="utf-8")


class RegistryState(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)
        self.registry = Registry(self.root)

    def test_an_empty_directory_has_nothing(self):
        summary = self.registry.summary()
        self.assertEqual({c["state"] for c in summary["components"]}, {"missing"})
        self.assertFalse(summary["packs"]["exact"]["ready"])
        self.assertFalse(summary["packs"]["performance"]["ready"])
        # Until our own repository exists, the exact mode downloads the originals...
        self.assertEqual(summary["packs"]["exact"]["plan"], ["base", "transformer-bf16", "text-encoder-bf16"])
        self.assertAlmostEqual(summary["packs"]["exact"]["download_bytes"] / models.GB, 32.8, delta=0.1)
        # ...and the performance mode fetches ConvRot, and FP8 converted from them while
        # the planner cannot choose ConvRot.
        plan = summary["packs"]["performance"]["plan"]
        self.assertEqual(plan[0], "base")
        self.assertIn("transformer-convrot", plan)
        self.assertLess(plan.index("transformer-bf16"), plan.index("transformer-fp8"))
        self.assertLess(plan.index("text-encoder-bf16"), plan.index("text-encoder-fp8"))

    def test_every_component_has_a_source_and_its_files(self):
        for comp in models.COMPONENTS:
            with self.subTest(comp=comp.id):
                self.assertTrue(comp.sources)
                self.assertIn(comp.kind, models._CHECKS)
                for file in comp.download_files:
                    self.assertIsNotNone(file.remote_digest(), file.path)  # every download is checked
                    self.assertIsNotNone(file.remote_size or file.size, file.path)
        for pack in models.PACKS.values():
            for id_ in (*pack["dit"], *pack["text"]):
                models.component(id_)

    def test_convrot_is_registered_but_not_planned(self):
        self.assertNotIn("convrot", models.PLANNER_KINDS)
        state = self.registry.state("transformer-convrot")
        self.assertFalse(state["planner"])
        self.assertEqual(state["needs"], ["triton"])

    def test_bf16_detection_needs_the_index_and_its_shards(self):
        snapshot = self.root / models.SNAPSHOT
        write_bf16(snapshot / "text_encoder")
        self.assertIsNotNone(models.bf16_component(snapshot, "text_encoder"))
        self.assertEqual(models.planner_weights(snapshot).allowed(), {"dit": set(), "text": {"bf16"}})
        (snapshot / "text_encoder" / "model.safetensors.index.json").unlink()  # the last file, not there yet
        self.assertIsNone(models.bf16_component(snapshot, "text_encoder"))
        write_bf16(snapshot / "text_encoder")
        (snapshot / "text_encoder" / "model-00001-of-00001.safetensors").unlink()
        self.assertIsNone(models.bf16_component(snapshot, "text_encoder"))

    def test_a_partial_download_is_partial(self):
        part = self.root / models.STAGING / "text-encoder-bf16" / "x.part"
        part.parent.mkdir(parents=True)
        part.write_bytes(b"12345")
        state = self.registry.state("text-encoder-bf16")
        self.assertEqual((state["state"], state["partial_bytes"]), ("partial", 5))
        download, disk, peak = self.registry.plan_bytes(["text-encoder-bf16"])
        self.assertEqual(peak, disk - 5)  # resumed: what is held is not needed again

    def test_mode_readiness_follows_the_installed_kinds(self):
        with mock.patch.object(Registry, "installed", return_value={"base", "transformer-df11", "text-encoder-bf16"}):
            self.assertTrue(self.registry.mode_ready("exact"))
            self.assertTrue(self.registry.mode_ready("performance"))  # bf16 and lossless run there too
            self.assertEqual(self.registry.pack_plan("exact"), [])
        with mock.patch.object(Registry, "installed",
                               return_value={"base", "transformer-convrot", "text-encoder-fp8"}):
            self.assertFalse(self.registry.mode_ready("exact"))
            self.assertFalse(self.registry.mode_ready("performance"))  # ConvRot is not planned yet
            self.assertIn("transformer-fp8", self.registry.pack_plan("performance"))
        with mock.patch.object(Registry, "installed", return_value={"transformer-fp8", "text-encoder-fp8"}):
            self.assertFalse(self.registry.mode_ready("performance"))  # no base files

    def test_a_requirement_cycle_is_refused(self):
        a = Component("a", "A", "exact", "dit", "bf16", "A", (), (Source("convert", requires=("b",)),), 1)
        b = Component("b", "B", "exact", "dit", "bf16", "B", (), (Source("convert", requires=("a",)),), 1)
        with mock.patch.multiple(models, BY_ID={"a": a, "b": b}), self.assertRaises(ValueError):
            self.registry.resolve(["a"], installed=set())


# ---- the planner sees only what is installed ---------------------------------------------


def fp8_of(inventory):
    """The inventory with both components marked FP8 (work buffers), as fp8_inventory gives."""
    from dataclasses import replace

    def mark(items):
        return [replace(item, work_bytes=item.device_bytes, dequant_bytes=item.device_bytes) for item in items]

    return budget.Inventory(mark(inventory.text), mark(inventory.dit), mark(inventory.refiners), inventory.base,
                            inventory.vae, inventory.vae_config)


class PlannerGating(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bf16, cls.lossless, cls.machine = synthetic.inventory(), synthetic.lossless(), synthetic.laptop()
        cls.fp8 = fp8_of(cls.bf16)

    def plan(self, mode, allowed, **options):
        return budget.plan(self.bf16, self.machine, 1024, 1024, 5.5, 12.0, mode=mode, fp8=self.fp8,
                           lossless=self.lossless, allowed=allowed, **options)

    def test_without_allowed_nothing_changes(self):
        self.assertEqual(self.plan("exact", None)["profile"], budget.plan(
            self.bf16, self.machine, 1024, 1024, 5.5, 12.0, lossless=self.lossless)["profile"])

    def test_exact_mode_without_exact_weights_is_refused(self):
        with self.assertRaises(budget.Infeasible) as refused:
            self.plan("exact", {"dit": {"fp8"}, "text": {"fp8"}})
        self.assertEqual(refused.exception.needs, {"models": "exact"})
        self.assertIn("transformer and text encoder", refused.exception.reason)

    def test_exact_mode_uses_only_the_installed_exact_weights(self):
        result = self.plan("exact", {"dit": {"lossless"}, "text": {"bf16"}})
        self.assertEqual((result["profile"]["dit"], result["profile"]["text"]), ("lossless", "bf16"))
        self.assertTrue(result["exact"])
        self.assertEqual({a["dit"] for a in result["alternatives"]}, {"lossless"})

    def test_performance_mode_chooses_among_installed_profiles_only(self):
        result = self.plan("performance", {"dit": {"fp8"}, "text": {"fp8"}})
        self.assertEqual({(a["dit"], a["text"]) for a in result["alternatives"]}, {("fp8", "fp8")})
        result = self.plan("performance", {"dit": {"bf16", "fp8"}, "text": {"fp8"}})
        self.assertEqual({a["text"] for a in result["alternatives"]}, {"fp8"})
        self.assertEqual({a["dit"] for a in result["alternatives"]}, {"bf16", "fp8"})
        with self.assertRaises(budget.Infeasible) as refused:
            self.plan("performance", {"dit": set(), "text": {"fp8"}})
        self.assertEqual(refused.exception.needs, {"models": "performance"})

    def test_the_engine_refuses_a_mode_without_its_models_with_the_download(self):
        from zimage_consumer.engine import Engine, Request
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, True)
        engine = Engine.__new__(Engine)
        engine.snapshot = root / models.SNAPSHOT
        engine.inventory, engine.fp8, engine.lossless = self.bf16, self.fp8, None
        engine.allowed = {"dit": {"fp8"}, "text": {"fp8"}}
        self.assertFalse(engine.mode_ready("exact"))
        self.assertTrue(engine.mode_ready("performance"))
        with self.assertRaises(budget.Infeasible) as refused:
            engine.plan(Request("a cat", mode="exact"))
        self.assertEqual(refused.exception.needs["models"], "exact")
        self.assertAlmostEqual(refused.exception.needs["download_GB"], 32.8, delta=0.1)
        self.assertIn("download 32.8 GB", refused.exception.reason)


# ---- triton ----------------------------------------------------------------------------------


class Triton(unittest.TestCase):
    def test_the_pin_follows_pytorch(self):
        self.assertEqual(triton_setup.pin("2.15.0+cu132", windows=True), "triton-windows==3.9.0.post30")
        self.assertIsNone(triton_setup.pin("2.15.0", windows=False))  # it comes with PyTorch there
        with self.assertRaises(ValueError):
            triton_setup.pin("2.99.0", windows=True)

    def test_install_command_targets_this_environment(self):
        command = triton_setup.install_command("triton-windows==3.9.0.post30", python="PY", uv="UV")
        self.assertEqual(command, ["UV", "pip", "install", "--python", "PY", "triton-windows==3.9.0.post30"])

    def test_state_is_available_only_after_a_passing_check(self):
        with mock.patch.object(triton_setup, "torch_version", return_value="2.15.0"), \
                mock.patch.object(triton_setup, "triton_version", return_value=("triton-windows", "3.9.0.post30")), \
                mock.patch.object(triton_setup, "pin", return_value="triton-windows==3.9.0.post30"):
            self.assertEqual(triton_setup.state(None)["state"], "installed")
            ok = {"ok": True, "torch": "2.15.0", "triton": "3.9.0.post30"}
            self.assertEqual(triton_setup.state(ok)["state"], "available")
            self.assertEqual(triton_setup.state({**ok, "torch": "2.14.0"})["state"], "installed")  # PyTorch changed
            failed = {"ok": False, "torch": "2.15.0", "error": "no compiler"}
            self.assertEqual(triton_setup.state(failed)["state"], "failed")
        with mock.patch.object(triton_setup, "triton_version", return_value=None):
            self.assertEqual(triton_setup.state(None)["state"], "missing")

    def test_a_failed_check_is_recorded_and_says_fp8(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, True)
        manager = Manager(root)
        commands = []

        def run(task, command):
            commands.append(command)
            if command[1] == "-c":
                raise Refused("python stopped (exit 1): no C compiler")

        with mock.patch.object(manager, "_run", side_effect=run), \
                mock.patch.object(triton_setup, "pin", return_value="triton-windows==3.9.0.post30"), \
                mock.patch.object(triton_setup, "triton_version", return_value=None):
            task = manager.install_triton()
            self.assertTrue(manager.wait(task, timeout=10))
        self.assertEqual(task.status, "failed")
        self.assertIn("pip", commands[0])  # installed, then tested
        self.assertEqual(commands[1][1], "-c")
        record = Registry(root).records()["triton"]
        self.assertFalse(record["ok"])
        self.assertIn("FP8", record["error"])


# ---- the server ------------------------------------------------------------------------------


class Endpoints(unittest.TestCase):
    """The page's model endpoints, on a server started without an engine (no models yet)."""

    def setUp(self):
        from zimage_consumer import server
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.hub = FakeHub({"config.json": SMALL, "other.bin": OTHER, "weights/big.bin": BIG})
        self.addCleanup(self.hub.close)
        patch = fake_registry()
        patch.start()
        self.addCleanup(patch.stop)
        self.manager = Manager(self.tmp / "models", endpoint=self.hub.endpoint, keep_free=0)
        built = []
        self.app = server.App(None, self.tmp / "out", manager=self.manager, make_engine=lambda: built.append(1),
                              can_build=lambda: False)
        self.httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        self.port = self.httpd.server_address[1]
        for patch in (mock.patch.object(server.Handler, "app", self.app, create=True),
                      mock.patch.object(server.Handler, "hosts", {f"127.0.0.1:{self.port}"}, create=True)):
            patch.start()
            self.addCleanup(patch.stop)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def call(self, method, path, body=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        data = None if body is None else json.dumps(body).encode()
        connection.request(method, path, data, {"Content-Type": "application/json"} if data else {})
        response = connection.getresponse()
        answer = json.loads(response.read())
        connection.close()
        return response.status, answer

    def test_setup_mode_answers_without_an_engine(self):
        status, info = self.call("GET", "/api/info")
        self.assertEqual(status, 200)
        self.assertTrue(info["setup"])
        self.assertEqual(info["modes"], {"exact": False, "performance": False})
        status, plan = self.call("POST", "/api/plan", {"prompt": "a cat"})
        self.assertEqual((status, plan["ok"]), (200, False))
        self.assertEqual(plan["needs"], {"models": "exact"})
        status, answer = self.call("POST", "/api/generate", {"prompt": "a cat"})
        self.assertEqual(status, 409)

    def test_install_through_the_page(self):
        status, state = self.call("GET", "/api/models")
        self.assertEqual(status, 200)
        self.assertEqual({c["id"]: c["state"] for c in state["components"]}, {"base": "missing", "weights": "missing"})
        self.assertFalse(state["engine"]["ready"])
        status, answer = self.call("POST", "/api/models/install", {"target": "weights"})
        self.assertEqual(status, 200)
        task = next(t for t in [self.manager.current, *self.manager.queue, *self.manager.recent]
                    if t and t.id == answer["task"])
        self.assertTrue(self.manager.wait(task, timeout=30))
        status, state = self.call("GET", "/api/models")
        self.assertEqual({c["id"]: c["state"] for c in state["components"]},
                         {"base": "available", "weights": "available"})
        self.assertEqual(state["recent"][0]["status"], "done")
        status, answer = self.call("POST", "/api/models/install", {"target": "weights"})
        self.assertEqual(status, 409)  # nothing to do
        status, answer = self.call("POST", "/api/models/install", {"target": 7})
        self.assertEqual(status, 400)


if __name__ == "__main__":
    unittest.main()
