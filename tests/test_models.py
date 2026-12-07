"""The model manager (docs/models.md) against a local HTTP server with small fake files:
progress and resume, a wrong digest, a full disk, cancel, what the registry sees as
installed, and the planner gated on it. CPU only; nothing is downloaded from the internet."""

import contextlib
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
from zimage_consumer.models import Component, File, Registry, Source, component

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

    def test_a_partial_file_in_a_staging_subdirectory_is_written(self):
        # The ConvRot import stages the Hub's index in snapshot/transformer/: a folder
        # that does not exist yet (the first real download failed there).
        self.run_task(self.manager.install("base"))
        staging = self.manager._staging(models.BY_ID["weights"])
        part = staging / "snapshot" / "transformer" / "big.bin.part"
        task = downloads.Task("install", "weights", ["weights"])
        url = self.manager.url(models.BY_ID["weights"].sources[0], "weights/big.bin")
        self.manager._download(task, url, part, len(BIG), ("sha256", sha256(BIG)), "big.bin")
        self.assertEqual(part.read_bytes(), BIG)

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

    def test_the_bytes_hashed_before_a_resume_are_not_a_download_speed(self):
        # Laptop acceptance of 0.2.0: resuming 2.45 GB of a 6.2 GB file showed
        # "Downloading · 851 MB/s · 15 s left" while it hashed the bytes on the disk.
        self.run_task(self.manager.install("base"))
        self.part().parent.mkdir(parents=True, exist_ok=True)
        (self.root / models.STAGING / downloads.MARKER).touch()
        self.part().write_bytes(BIG[:2_000_000])
        seen = []
        self.manager.on_change = lambda: seen.append(self.manager.current.state() if self.manager.current else None)
        task = self.run_task(self.manager.install("weights"))
        self.assertEqual(task.status, "done", task.error)
        phases = [s["phase"] for s in seen if s and s["component"] == "weights"]
        self.assertIn("resume", phases)
        self.assertLess(phases.index("resume"), len(phases) - 1 - phases[::-1].index("download"))
        resuming = [s for s in seen if s and s["phase"] == "resume"]
        self.assertTrue(all(s["speed_Bps"] is None and s["eta_s"] is None for s in resuming))

    def test_the_speed_counts_only_received_bytes(self):
        task = downloads.Task("install", "x")
        task.total_bytes, task.phase = 10_000_000_000, "download"
        clock = iter(range(100))
        with mock.patch.object(downloads.time, "monotonic", side_effect=lambda: next(clock)):
            task.add(5_000_000_000, received=False)  # a partial file hashed in a second
            self.assertIsNone(task.speed())
            for _ in range(4):
                task.add(50_000_000)  # 50 MB/s from the network
            state = task.state()
        self.assertEqual(state["speed_Bps"], 50_000_000)
        self.assertEqual(state["done_bytes"], 5_200_000_000)
        self.assertEqual(state["eta_s"], (10_000_000_000 - 5_200_000_000) // 50_000_000)
        task.phase = "convert"  # the bf16 cast of the shard: no bytes come in
        self.assertIsNone(task.state()["speed_Bps"])
        self.assertIsNone(task.state()["eta_s"])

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

    def test_a_finished_task_is_already_among_the_recent_ones(self):
        # Another thread wakes wait() while the worker reads the models' state again (the
        # page, a progress report): wait() may return only once the task is in ``recent``.
        read = self.manager.summary

        def slow(*args, **kwargs):
            if kwargs.get("fresh") and self.manager.current is not None:
                self.manager.changed()
                time.sleep(0.3)
            return read(*args, **kwargs)

        with mock.patch.object(self.manager, "summary", side_effect=slow):
            task = self.run_task(self.manager.install("base"))
            self.assertIn(task, self.manager.recent)
            self.assertEqual(task.status, "done", task.error)

    def test_never_places_a_file_outside_the_models_directory(self):
        part = self.root / models.STAGING / "weights" / "a.part"
        part.parent.mkdir(parents=True)
        part.write_bytes(b"checked")
        for final in (self.tmp / "keep.part", self.root / ".." / "elsewhere.bin"):
            with self.subTest(final=final), self.assertRaises(ValueError):
                self.manager._place(part, final)
        self.assertEqual(self.outside.read_bytes(), b"not the manager's")
        self.assertFalse((self.tmp / "elsewhere.bin").exists())
        self.manager._place(part, self.root / "Snap" / "a.bin")  # inside: placed
        self.assertEqual((self.root / "Snap" / "a.bin").read_bytes(), b"checked")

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
        # ...and the performance mode ConvRot (Comfy-Org's file) and the original text
        # encoder: no transformer original, about 14.5 GB.
        performance = summary["packs"]["performance"]
        self.assertEqual(performance["plan"], ["base", "transformer-convrot", "text-encoder-bf16"])
        self.assertAlmostEqual(performance["download_bytes"] / models.GB, 14.4, delta=0.2)
        self.assertEqual(performance["extras"], ["transformer-fp8", "text-encoder-fp8"])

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

    def test_convrot_is_planned_only_once_triton_is_checked(self):
        self.assertIn("convrot", models.PLANNER_KINDS)
        state = self.registry.state("transformer-convrot")
        self.assertTrue(state["planner"])
        self.assertFalse(state["usable"])  # no Triton record
        self.assertEqual(state["needs"], ["triton"])
        with mock.patch.object(Registry, "triton_ok", return_value=True):
            self.assertTrue(self.registry.state("transformer-convrot")["usable"])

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
                               return_value={"base", "transformer-convrot", "text-encoder-bf16"}):
            self.assertFalse(self.registry.mode_ready("exact"))
            self.assertFalse(self.registry.mode_ready("performance"))  # ConvRot waits for Triton
            self.assertEqual(self.registry.pack_plan("performance"), [])  # nothing more to download
            self.assertTrue(self.registry.summary()["packs"]["performance"]["needs_triton"])
            with mock.patch.object(Registry, "triton_ok", return_value=True):
                self.assertTrue(self.registry.mode_ready("performance"))
                self.assertFalse(self.registry.summary()["packs"]["performance"]["needs_triton"])
        with mock.patch.object(Registry, "installed",
                               return_value={"base", "transformer-fp8", "text-encoder-fp8"}):
            self.assertFalse(self.registry.mode_ready("exact"))  # FP8 is planned, but never in the exact mode
            self.assertTrue(self.registry.mode_ready("performance"))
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

        def run(task, command, timeout=None):
            commands.append(command)
            if command[1] == "-c":
                raise Refused("python stopped (exit 1): no C compiler")

        with mock.patch.object(manager, "_run", side_effect=run), \
                mock.patch.object(triton_setup, "pin", return_value="triton-windows==3.9.0.post30"), \
                mock.patch.object(triton_setup, "find_uv", return_value="uv"), \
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

    def test_a_pack_this_engine_cannot_run_until_a_restart_is_not_ready(self):
        # Laptop acceptance of 0.2.0: after Triton was installed and checked from the page,
        # the performance card said "Ready" and its button was enabled, while every plan
        # was refused with "restart the server to use Triton".
        class Engine:
            triton_restart = True
            convrot_error = None

            def mode_ready(self, mode):
                return mode == "exact"

        packs = {"exact": {"ready": True, "plan": []}, "performance": {"ready": True, "plan": []}}
        self.app.engine = Engine()
        with mock.patch.object(Manager, "state", lambda manager: {"packs": json.loads(json.dumps(packs))}):
            status, state = self.call("GET", "/api/models")
        self.assertEqual(status, 200)
        self.assertEqual(state["engine"]["modes"], {"exact": True, "performance": False})
        self.assertTrue(state["packs"]["exact"]["ready"])
        self.assertNotIn("restart", state["packs"]["exact"])
        self.assertFalse(state["packs"]["performance"]["ready"])
        self.assertTrue(state["packs"]["performance"]["restart"])
        Engine.triton_restart = False  # after the restart
        Engine.mode_ready = lambda self, mode: True
        with mock.patch.object(Manager, "state", lambda manager: {"packs": json.loads(json.dumps(packs))}):
            status, state = self.call("GET", "/api/models")
        self.assertTrue(state["packs"]["performance"]["ready"])



# ---- the review of the branch: one test per finding ----------------------------------------


BIG2 = bytes((i * 104729) % 241 for i in range(3 * 2**20 + 7))


def with_more(big=BIG):
    """The fake registry and a third component, ``more`` (one large file, needs the base)."""
    base = Component("base", "Base", "base", "base", None, "Snap",
                     (File("Snap/config.json", len(SMALL), git_blob=git_blob(SMALL), remote="config.json"),
                      File("Snap/other.bin", len(OTHER), sha256(OTHER), remote="other.bin")),
                     (Source("hub", REPO, REVISION),), len(SMALL) + len(OTHER))
    weights = Component("weights", "Weights", "exact", "base", None, "Snap/weights",
                        (File("Snap/weights/big.bin", len(big), sha256(big), remote="weights/big.bin"),),
                        (Source("hub", REPO, REVISION, requires=("base",)),), len(big))
    more = Component("more", "More", "performance", "base", None, "Snap/more",
                     (File("Snap/more/big2.bin", len(BIG2), sha256(BIG2), remote="more/big2.bin"),),
                     (Source("hub", REPO, REVISION, requires=("base",)),), len(BIG2))
    # Made here: no digest to check the download against, one recorded once it is in place.
    made = Component("made", "Made", "performance", "base", None, "Snap/made",
                     (File("Snap/made/out.bin", len(OTHER), remote="other.bin"),),
                     (Source("hub", REPO, REVISION),), len(OTHER))
    components = (base, weights, more, made)
    return mock.patch.multiple(models, COMPONENTS=components, BY_ID={c.id: c for c in components},
                               PACKS={"exact": {"title": "Exact", "dit": (), "text": ()}})


class ReviewDownloads(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.root = self.tmp / "models"
        self.hub = FakeHub({"config.json": SMALL, "other.bin": OTHER, "weights/big.bin": BIG, "more/big2.bin": BIG2})
        self.addCleanup(self.hub.close)
        patch = with_more()
        patch.start()
        self.addCleanup(patch.stop)
        self.manager = Manager(self.root, endpoint=self.hub.endpoint, keep_free=0, timeout=10)
        self.free = 10 ** 12
        patch = mock.patch.object(Manager, "free_bytes", lambda manager: self.free)
        patch.start()
        self.addCleanup(patch.stop)

    def finish(self, task, timeout=30):
        self.assertTrue(self.manager.wait(task, timeout=timeout), "the task did not finish")
        return task

    def test_the_disk_check_counts_the_tasks_queued_before(self):
        # Room for the base and either large file, not both.
        self.free = len(SMALL) + len(OTHER) + len(BIG) + 1000
        self.hub.delay = 0.02
        first = self.manager.install("weights")
        with self.assertRaises(Refused) as refused:
            self.manager.install("more")  # alone it would fit
        self.assertIn("already queued", str(refused.exception))
        self.manager.cancel(first.id)
        self.finish(first)
        self.assertEqual(self.manager.registry.plan_bytes(["more"])[2] <= self.free, True)

    def test_the_disk_is_checked_again_when_the_task_starts(self):
        self.hub.delay = 0.02
        first = self.manager.install("weights")
        second = self.manager.install("more")  # room for both when asked
        self.free = len(BIG2) // 2  # then something else filled the disk
        self.manager.cancel(first.id)
        self.finish(first)
        self.finish(second)
        self.assertEqual(second.status, "failed")
        self.assertIn("GB free", second.error)
        self.assertFalse((self.root / models.STAGING / "more").exists())  # nothing written

    def test_a_cancel_while_recording_keeps_the_component_installed_and_clears_its_staging(self):
        real = models.file_sha256

        def stopped(path, chunk=8 << 20, progress=None, cancelled=None):
            self.manager.current.cancel.set()  # the user clicks Cancel while it is hashed
            return real(path, chunk=16, progress=progress, cancelled=cancelled)

        with mock.patch.object(models, "file_sha256", stopped):
            task = self.finish(self.manager.install("made"))
        self.assertEqual(task.status, "cancelled")  # not "failed"
        self.assertIsNone(task.error)
        registry = Registry(self.root)
        self.assertTrue(registry.available("made"))
        record = registry.records()["made"]
        self.assertIn("installed", record)
        self.assertIsNone(record.get("verified"))  # its digest was not taken
        self.assertNotIn("verified", record["files"]["Snap/made/out.bin"])
        self.assertIsNone(record["files"]["Snap/made/out.bin"]["sha256"])
        self.assertFalse((self.root / models.STAGING / "made").exists())

    def test_a_cancel_while_verifying_is_a_cancel(self):
        self.finish(self.manager.install("weights"))
        real = models.file_sha256

        def stopped(path, chunk=8 << 20, progress=None, cancelled=None):
            self.manager.current.cancel.set()
            return real(path, chunk=16, progress=progress, cancelled=cancelled)

        with mock.patch.object(models, "file_sha256", stopped):
            task = self.finish(self.manager.verify("weights"))
        self.assertEqual(task.status, "cancelled")
        self.assertIsNone(task.error)

    def test_a_file_with_no_digest_anywhere_is_not_called_verified(self):
        self.finish(self.manager.install("made"))
        registry = Registry(self.root)
        data = registry.records()
        data["made"]["files"]["Snap/made/out.bin"]["sha256"] = None  # as an older install left it
        del data["made"]["verified"]
        (self.root / models.STATE_FILE).write_text(json.dumps(data), encoding="utf-8")
        task = self.finish(self.manager.verify("made"))
        self.assertEqual(task.status, "failed")
        self.assertIn("cannot check", task.error)
        self.assertNotIn("verified", Registry(self.root).records()["made"])

    def test_a_tool_that_runs_too_long_is_stopped(self):
        task = downloads.Task("triton", "triton")
        started = time.monotonic()
        with self.assertRaises(Refused) as refused:
            self.manager._run(task, [sys.executable, "-c", "import time; time.sleep(60)"], timeout=0.5)
        self.assertLess(time.monotonic() - started, 30)
        self.assertIn("did not finish", str(refused.exception))

    def test_the_triton_check_has_a_deadline_and_the_gpu_to_itself(self):
        calls, alone = [], []

        def run(task, command, timeout=None):
            calls.append(timeout)
            raise Refused("python did not finish in 900 s: stopped")

        @contextlib.contextmanager
        def exclusive(task, gpu=False):
            alone.append(gpu)
            yield

        self.manager.exclusive = exclusive
        with mock.patch.object(self.manager, "_run", side_effect=run), \
                mock.patch.object(triton_setup, "pin", return_value=None):
            task = self.finish(self.manager.install_triton())
        self.assertEqual(task.status, "failed")
        self.assertEqual(calls, [triton_setup.TEST_SECONDS])
        self.assertEqual(alone, [True])
        record = Registry(self.root).records()["triton"]
        self.assertFalse(record["ok"])
        self.assertIn("did not finish", record["error"])


class ReviewCast(Cast):
    """The bf16 cast leaves no output behind when it fails or is stopped, and waits for images."""

    def test_a_failing_cast_leaves_no_output_behind(self):
        def broken(task, command, timeout=None):  # tools/cast_bf16.py, stopped half way
            Path(command[3]).write_bytes(b"half a shard")
            raise Refused("cast_bf16.py stopped (exit 1): MemoryError: not enough RAM")

        with mock.patch.object(self.manager, "_run", side_effect=broken):
            task = self.manager.install(self.comp.id)
            self.assertTrue(self.manager.wait(task, timeout=60))
        self.assertEqual(task.status, "failed")
        self.assertIn("MemoryError", task.error)
        transformer = self.root / models.SNAPSHOT / "transformer"
        self.assertEqual(list(transformer.glob("*.zic-new")), [])

    def test_a_shard_without_a_pinned_digest_is_still_checked_by_size(self):
        from dataclasses import replace
        wrong = replace(self.comp, files=(replace(self.comp.files[0], sha256=None, size=self.comp.files[0].size + 1),
                                          self.comp.files[1]))
        with mock.patch.multiple(models, COMPONENTS=(wrong,), BY_ID={wrong.id: wrong}):
            task = self.manager.install(wrong.id)
            self.assertTrue(self.manager.wait(task, timeout=60))
        self.assertEqual(task.status, "failed")
        self.assertIn("bf16 cast", task.error)  # said, not a TypeError
        self.assertEqual(list((self.root / models.SNAPSHOT / "transformer").glob("*.zic-new")), [])

    def test_the_cast_waits_for_the_images(self):
        alone = []

        @contextlib.contextmanager
        def exclusive(task, gpu=False):
            alone.append((task.phase, gpu))
            yield

        self.manager.exclusive = exclusive
        task = self.manager.install(self.comp.id)
        self.assertTrue(self.manager.wait(task, timeout=60))
        self.assertEqual(task.status, "done", task.error)
        # The shard's cast, with the runtime dropped (its pinned RAM cache); the index is small.
        self.assertEqual(alone, [("convert", True)])


def load_tool(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ConvertedBeforeTheManager(unittest.TestCase):
    """FP8 and DF11 directories made by the conversion tools, with no record of the manager:
    verified against the tensor digests of their markers."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        torch.manual_seed(0)
        snapshot = cls.tmp / "models" / models.SNAPSHOT
        source = snapshot / "transformer"
        source.mkdir(parents=True)
        weight_map = {}
        for i in range(1, 4):
            shard = f"diffusion_pytorch_model-0000{i}-of-00003.safetensors"
            tensors = {f"layers.{i}.q.weight": (torch.randn(320, 256) * 0.02).to(torch.bfloat16),
                       f"layers.{i}.norm": torch.randn(320).to(torch.bfloat16),
                       f"x{i}_embedder.weight": torch.randn(16, 16).to(torch.bfloat16)}
            save_file(tensors, str(source / shard), metadata={"format": "pt"})
            weight_map.update({name: shard for name in tensors})
        (source / "diffusion_pytorch_model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8")
        (source / "config.json").write_text('{"n_layers": 4, "n_refiner_layers": 0}', encoding="utf-8")
        root = cls.tmp / "models"
        with mock.patch("builtins.print"):
            with mock.patch("sys.argv", ["convert_fp8.py", str(snapshot), str(root / f"{models.SNAPSHOT}-fp8"),
                                         "--component", "transformer"]):
                load_tool("convert_fp8").main()
            with mock.patch("sys.argv", ["convert_lossless.py", str(snapshot),
                                         str(root / f"{models.SNAPSHOT}-lossless"), "--component", "transformer",
                                         "--keep-free-gib", "0"]):
                load_tool("convert_lossless").main()
        cls.root = root

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        self.root = self.tmp / f"copy-{self._testMethodName}"
        shutil.copytree(self.__class__.root, self.root)

    def test_their_shards_are_checked_against_the_markers(self):
        registry = Registry(self.root)
        for id_ in ("transformer-fp8", "transformer-df11"):
            with self.subTest(id_):
                self.assertNotIn(id_, registry.records())  # made before the manager
                hashed = []
                result = registry.verify(id_, progress=hashed.append)
                self.assertTrue(result["ok"], result)
                self.assertEqual(result["unchecked"], [])
                self.assertGreater(sum(hashed), 3 * 320 * 256)  # the tensors were read
                self.assertIn("verified", registry.records()[id_])

    def test_a_changed_byte_is_found(self):
        registry = Registry(self.root)
        for id_ in ("transformer-fp8", "transformer-df11"):
            with self.subTest(id_):
                shard = registry.path(component(id_).files[1])
                data = bytearray(shard.read_bytes())
                data[-1000] ^= 1
                shard.write_bytes(bytes(data))
                result = registry.verify(id_)
                self.assertFalse(result["ok"])
                self.assertIn("differs from the recorded", result["files"][component(id_).files[1].path])
                self.assertNotIn("verified", registry.records().get(id_, {}))

    def test_a_marker_without_digests_cannot_check(self):
        registry = Registry(self.root)
        comp = component("transformer-fp8")
        marker = registry.path(comp.directory) / "CONVERSION_FP8.json"
        record = json.loads(marker.read_text(encoding="utf-8"))
        for entry in record["tensors"].values():
            entry.pop("sha256", None)
        marker.write_text(json.dumps(record), encoding="utf-8")
        result = registry.verify(comp.id)
        self.assertTrue(result["ok"])  # nothing found wrong
        self.assertEqual(len(result["unchecked"]), 3)
        self.assertNotIn("verified", registry.records().get(comp.id, {}))  # but not called verified

    def test_the_manager_says_it_cannot_check(self):
        comp = component("transformer-fp8")
        marker = self.root / comp.directory / "CONVERSION_FP8.json"
        record = json.loads(marker.read_text(encoding="utf-8"))
        record["tensors"] = {}
        marker.write_text(json.dumps(record), encoding="utf-8")
        manager = Manager(self.root)
        with mock.patch.object(models.Registry, "available", return_value=True):
            task = manager.verify(comp.id)
        self.assertTrue(manager.wait(task, timeout=60))
        self.assertEqual(task.status, "failed")
        self.assertIn("cannot check", task.error)


class FakeEngine:
    def __init__(self):
        self.lock = threading.Lock()
        self.dropped = 0
        self.machines = 0
        self.weights = 0

    def drop_runtime(self):
        self.dropped += 1

    def refresh_weights(self):
        self.weights += 1

    def reload_machine(self):
        self.machines += 1

    def defaults(self):
        return {"vram_gib": 4.0}

    def generate(self, request, progress, cancel=None):
        raise budget.Infeasible("a test engine makes no images", {})


class ReviewServer(Endpoints):
    """Manager tasks and images do not overlap; the models are installed only from this computer."""

    def test_calibrate_and_triton_are_refused_while_an_image_is_made(self):
        from zimage_consumer import server
        self.app.current = server.Job(None)
        for path in ("/api/models/calibrate", "/api/models/triton"):
            with self.subTest(path):
                status, answer = self.call("POST", path, {})
                self.assertEqual(status, 409)
                self.assertIn("image is being made", answer["error"])
        self.app.current = None

    def test_exclusive_waits_for_the_images_and_holds_new_ones(self):
        from zimage_consumer import server
        engine = FakeEngine()
        self.app.engine = engine
        task = downloads.Task("calibrate", "profile.json")
        self.app.current = server.Job(None)  # an image being made
        entered = threading.Event()
        leave = threading.Event()

        def hold():
            with self.app.exclusive(task, drop=True):
                entered.set()
                leave.wait(10)

        thread = threading.Thread(target=hold, daemon=True)
        thread.start()
        self.assertFalse(entered.wait(0.6))  # waits for the image
        self.assertEqual(task.phase, "waiting")
        self.app.current = None
        self.assertTrue(entered.wait(5))
        self.assertEqual(engine.dropped, 1)  # the engine's weights left the GPU first
        job = server.Job(None)
        with self.app.changed:
            self.app.queue.append(job)
            self.app.changed.notify_all()
        time.sleep(0.5)
        self.assertEqual(job.status, "queued")  # new images wait
        leave.set()
        thread.join(5)
        deadline = time.monotonic() + 5
        while job.status == "queued" and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertNotEqual(job.status, "queued")  # then it runs (and fails here: no real engine)

    def test_cancel_stops_the_wait(self):
        from zimage_consumer import server
        task = downloads.Task("install", "x")
        self.app.current = server.Job(None)
        task.cancel.set()
        with self.assertRaises(downloads.Cancelled):
            with self.app.exclusive(task):
                pass
        self.app.current = None

    def test_after_a_task_the_profile_is_read_again(self):
        engine = FakeEngine()
        self.app.engine = engine
        self.app.refresh_engine()
        self.assertEqual((engine.weights, engine.machines), (1, 1))
        self.assertEqual(self.app.defaults, {"vram_gib": 4.0})

    def test_model_writes_are_refused_beyond_loopback(self):
        from zimage_consumer import server
        with mock.patch.object(server.Handler, "hosts", ()):
            status, answer = self.call("POST", "/api/models/install", {"target": "weights"})
            self.assertEqual(status, 403)
            self.assertIn("127.0.0.1", answer["error"])
            status, _ = self.call("GET", "/api/models")
            self.assertEqual(status, 200)  # reading stays
        self.assertIsNone(self.manager.current)
        self.assertFalse(self.manager.queue)


class ReloadMachine(unittest.TestCase):
    def test_reload_machine_reads_the_new_profile(self):
        from types import SimpleNamespace
        from zimage_consumer.engine import Engine
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        machine = synthetic.laptop()
        path = tmp / "profile.json"
        machine.save(path)
        engine = SimpleNamespace(machine_path=path, machine=None)
        Engine.reload_machine(engine)
        self.assertEqual(engine.machine, machine)
        from dataclasses import replace
        replace(machine, rebuild_s=machine.rebuild_s + 1).save(path)
        Engine.reload_machine(engine)
        self.assertEqual(engine.machine.rebuild_s, machine.rebuild_s + 1)


if __name__ == "__main__":
    unittest.main()


# ---- 0.2.0 review: repair, RAM, locks, robustness --------------------------------------------


class Repair(ReviewDownloads):
    """Review I1: a failed Verify makes the component unavailable, unused and repairable."""

    def corrupt(self, path):
        data = bytearray(path.read_bytes())
        data[10] ^= 1
        path.write_bytes(bytes(data))

    def test_a_damaged_file_is_moved_aside_and_install_downloads_only_it(self):
        self.finish(self.manager.install("weights"))
        self.finish(self.manager.install("more"))
        path = self.root / "Snap/weights/big.bin"
        self.corrupt(path)
        task = self.finish(self.manager.verify("weights"))
        self.assertEqual(task.status, "failed")
        self.assertIn("Install repairs it", task.error)
        self.assertFalse(path.exists())  # nothing reads it any more
        self.assertTrue((self.root / models.STAGING / "weights" / "damaged" / "Snap__weights__big.bin").is_file())
        registry = Registry(self.root)
        self.assertFalse(registry.available("weights"))
        self.assertIn("Snap/weights/big.bin", registry.damaged()["weights"])
        state = registry.state("weights")
        self.assertEqual((state["state"], state["damaged"]), ("partial", ["Snap/weights/big.bin"]))
        self.assertTrue(registry.available("more"))  # the others are untouched
        self.hub.ranges.clear()
        task = self.finish(self.manager.install("weights"))  # no longer "already installed"
        self.assertEqual(task.status, "done", task.error)
        self.assertEqual([path for path, _ in self.hub.ranges], ["weights/big.bin"])  # only that file
        self.assertEqual(path.read_bytes(), BIG)
        self.assertTrue(registry.available("weights"))
        self.assertEqual(registry.damaged(), {})
        self.assertFalse((self.root / models.STAGING / "weights").exists())  # the damaged copy is gone too

    def test_a_file_that_cannot_be_moved_still_marks_the_component_damaged(self):
        self.finish(self.manager.install("weights"))
        path = self.root / "Snap/weights/big.bin"
        self.corrupt(path)
        real = os.replace

        def held(source, destination):  # another program holds it open (Windows)
            if Path(source) == path:
                raise PermissionError("in use")
            return real(source, destination)

        with mock.patch.object(downloads.os, "replace", side_effect=held):
            task = self.finish(self.manager.verify("weights"))
        self.assertEqual(task.status, "failed")
        self.assertIn("not moved", task.error)
        self.assertTrue(path.exists())
        registry = Registry(self.root)
        self.assertTrue(registry.complete("weights"))  # its files look complete...
        self.assertFalse(registry.available("weights"))  # ...but it is not used
        task = self.finish(self.manager.install("weights"))  # the repair moves it first
        self.assertEqual(task.status, "done", task.error)
        self.assertEqual(path.read_bytes(), BIG)
        self.assertTrue(registry.available("weights"))

    def test_verify_drops_the_runtime_before_moving_a_file(self):
        self.finish(self.manager.install("weights"))
        self.corrupt(self.root / "Snap/weights/big.bin")
        alone = []

        @contextlib.contextmanager
        def exclusive(task, drop=False):
            alone.append((task.phase, drop))
            yield

        self.manager.exclusive = exclusive
        self.finish(self.manager.verify("weights"))
        self.assertEqual(alone, [("quarantine", True)])


class DamagedNotPlanned(unittest.TestCase):
    """Review I1: the engine's weights leave out a component recorded as damaged."""

    def test_planner_weights_leave_out_a_damaged_component(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, True)
        snapshot = root / models.SNAPSHOT
        write_bf16(snapshot / "transformer")
        write_bf16(snapshot / "text_encoder")
        self.assertEqual(models.planner_weights(snapshot).allowed(), {"dit": {"bf16"}, "text": {"bf16"}})
        Registry(root).record("transformer-bf16", damaged={"x": "digest differs"})
        self.assertEqual(models.planner_weights(snapshot).allowed(), {"dit": set(), "text": {"bf16"}})
        Registry(root).record("base", damaged={"y": "missing"})
        self.assertEqual(models.planner_weights(snapshot).allowed(), {"dit": set(), "text": set()})
        Registry(root).record("transformer-bf16", damaged=None)
        Registry(root).record("base", damaged=None)
        self.assertEqual(models.planner_weights(snapshot).allowed(), {"dit": {"bf16"}, "text": {"bf16"}})


class StreamedCast(unittest.TestCase):
    """Review I2 and the 0.2.0 acceptance's open item 2: the bf16 cast holds one tensor,
    not the shard, and writes the bytes save_file wrote."""

    def test_the_streamed_cast_writes_what_save_file_wrote(self):
        fetch = downloads._fetch_weights()
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        generator = torch.Generator().manual_seed(0)
        tensors = {"zeta.w": torch.randn(7, 5, generator=generator), "alpha": torch.randn(3, generator=generator) * 1e30,
                   "mid.b": torch.randn(2, 3, 4, generator=generator), "scalar": torch.tensor(3.14159),
                   "empty": torch.empty(0, 4), "layers.10.x": torch.randn(9, generator=generator),
                   "layers.2.x": torch.randn(9, generator=generator)}
        save_file(tensors, str(tmp / "f32.safetensors"), metadata={"format": "pt"})
        manifest = {"transformer_tensors": {}}
        fetch.convert_shard(tmp / "f32.safetensors", tmp / "bf16.safetensors", manifest)
        save_file({k: v.to(torch.bfloat16) for k, v in tensors.items()}, str(tmp / "expected.safetensors"),
                  metadata={"format": "pt"})
        self.assertEqual((tmp / "bf16.safetensors").read_bytes(), (tmp / "expected.safetensors").read_bytes())
        for key, tensor in tensors.items():
            entry = manifest["transformer_tensors"][key]
            self.assertEqual(entry["shape"], list(tensor.shape))
            self.assertEqual(entry["float32_sha256"], fetch.tensor_sha256(tensor))
            self.assertEqual(entry["bfloat16_sha256"], fetch.tensor_sha256(tensor.to(torch.bfloat16)))
        self.assertEqual(list(tmp.glob("*.tmp")), [])

    def test_the_cast_does_not_hold_the_shard(self):
        fetch = downloads._fetch_weights()
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        save_file({f"t{i}": torch.full((1 << 18,), float(i)) for i in range(8)}, str(tmp / "f32.safetensors"))
        sizes = []
        real = torch.Tensor.to

        def to(self, *args, **kwargs):  # every cast sees one tensor of the shard, never a dict of them
            sizes.append(self.numel())
            return real(self, *args, **kwargs)

        with mock.patch.object(torch.Tensor, "to", to), mock.patch.object(fetch, "save_file", create=True,
                                                                           side_effect=AssertionError):
            fetch.convert_shard(tmp / "f32.safetensors", tmp / "bf16.safetensors", {"transformer_tensors": {}})
        self.assertEqual(sizes, [1 << 18] * 8)

    def test_the_manager_casts_in_a_process_of_its_own(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, True)
        manager = Manager(root / "models")
        source = root / "f32.safetensors"
        save_file({"w": torch.arange(6, dtype=torch.float32)}, str(source))
        target, record = root / "bf16.safetensors", root / "tensors.json"
        task = downloads.Task("install", "x")
        manager._run(task, [sys.executable, str(downloads.TOOLS / "cast_bf16.py"), str(source), str(target),
                            str(record)])
        self.assertEqual(json.loads(record.read_text(encoding="utf-8"))["w"]["shape"], [6])
        self.assertTrue(target.is_file())


class RamHeavySteps(Cast):
    """Review I2: the conversions and the ConvRot import drop the engine's runtime first."""

    def test_a_conversion_drops_the_runtime(self):
        from dataclasses import replace
        converted = replace(self.comp, id="converted", sources=(Source("convert", tool="convert_x.py", args=()),))
        alone = []

        @contextlib.contextmanager
        def exclusive(task, drop=False):
            alone.append(drop)
            yield

        self.manager.exclusive = exclusive
        with mock.patch.multiple(models, COMPONENTS=(converted,), BY_ID={converted.id: converted}), \
                mock.patch.object(self.manager, "_run", side_effect=Refused("convert_x.py stopped (exit 1)")):
            task = self.manager.install(converted.id)
            self.assertTrue(self.manager.wait(task, timeout=60))
        self.assertEqual(alone, [True])


class Robustness(ReviewDownloads):
    """Review M7, M8, M9, M11, M14."""

    def test_a_partial_file_longer_than_its_download_is_not_placed(self):
        # M7: another process appended to the same partial file; this stream hashed right.
        part = self.root / models.STAGING / "weights" / "x.part"
        part.parent.mkdir(parents=True)
        (self.root / models.STAGING / downloads.MARKER).touch()
        part.write_bytes(BIG + b"extra")
        with self.assertRaises(downloads.VerifyError):
            self.manager._place(part, self.root / "Snap/weights/big.bin", len(BIG))
        self.assertFalse((self.root / "Snap/weights/big.bin").exists())
        self.assertFalse(part.exists())

    def test_one_process_at_a_time_installs_a_component(self):
        # M7: a second manager (another server, the command line) on the same directory.
        other = Manager(self.root, endpoint=self.hub.endpoint, keep_free=0, timeout=10)
        with other._lock("weights"):
            task = self.finish(self.manager.install("weights"))
        self.assertEqual(task.status, "failed")
        self.assertIn("another z-image-consumer", task.error)
        self.assertFalse(Registry(self.root).available("weights"))
        task = self.finish(self.manager.install("weights"))  # once it is released
        self.assertEqual(task.status, "done", task.error)

    def test_the_retries_count_again_after_progress(self):
        # M8: four drops in one file, each after some progress, with three retries.
        self.manager.retries = 3
        self.manager._retry = Downloads._fast_retry(self, self.manager._retry)
        self.hub.cut = {}
        cuts = iter([len(BIG) // 5] * 4)
        real = self.hub.server.RequestHandlerClass.do_GET

        def do_get(handler):
            if handler.path.endswith("weights/big.bin"):
                self.hub.cut["weights/big.bin"] = next(cuts, None)
                if self.hub.cut["weights/big.bin"] is None:
                    del self.hub.cut["weights/big.bin"]
            return real(handler)

        with mock.patch.object(self.hub.server.RequestHandlerClass, "do_GET", do_get):
            task = self.finish(self.manager.install("weights"))
        self.assertEqual(task.status, "done", task.error)
        self.assertEqual((self.root / "Snap/weights/big.bin").read_bytes(), BIG)

    def test_a_stopped_tool_takes_its_children_and_the_pipe_does_not_hang(self):
        # M9: a tool whose child keeps the output pipe open.
        task = downloads.Task("triton", "triton")
        script = ("import subprocess, sys, time; "
                  "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                  "print('started', flush=True); time.sleep(60)")
        started = time.monotonic()
        with self.assertRaises(Refused):
            self.manager._run(task, [sys.executable, "-c", script], timeout=2)
        self.assertLess(time.monotonic() - started, 15)

    def test_staging_of_an_available_component_is_removed(self):
        # M11: a server closed after the import, before its clean-up.
        self.finish(self.manager.install("weights"))
        left = self.root / models.STAGING / "weights" / "leftover.safetensors"
        left.parent.mkdir(parents=True)
        left.write_bytes(b"6.2 GB, in short")
        partial = self.root / models.STAGING / "more" / "more__big2.bin.part"
        partial.parent.mkdir(parents=True)
        partial.write_bytes(BIG2[:1000])
        Manager(self.root, endpoint=self.hub.endpoint, keep_free=0)  # the next start
        self.assertFalse(left.parent.exists())
        self.assertTrue(partial.exists())  # "more" is not installed: its partial file is kept to resume

    def test_only_the_files_checked_now_are_called_verified(self):
        # M14: a file kept from before (recorded as done) is called verified only when this
        # install hashed it. Since the external review of 0.2.0 (item 1) a kept file with a
        # pinned digest is always hashed before it is kept; a cancel during that hash
        # leaves the component as it was.
        self.finish(self.manager.install("weights"))
        record = Registry(self.root).records()["weights"]
        self.assertIsNotNone(record["verified"])
        self.assertIn("verified", record["files"]["Snap/weights/big.bin"])
        self.hub.ranges.clear()
        # As if the component were incomplete for another reason, with its file kept.
        with mock.patch.object(self.manager, "_recorded_snapshot_files", return_value={"Snap/weights/big.bin"}), \
                mock.patch.object(Registry, "available", lambda registry, id_: id_ == "base"):
            task = self.finish(self.manager.install("weights"))
        self.assertEqual(task.status, "done", task.error)
        self.assertEqual(self.hub.ranges, [])  # kept, not downloaded again...
        self.assertIn("Snap/weights/big.bin", task.checked)  # ...once its bytes were hashed
        record = Registry(self.root).records()["weights"]
        self.assertIsNotNone(record["verified"])
        self.assertIn("verified", record["files"]["Snap/weights/big.bin"])


class TritonWithoutUv(unittest.TestCase):
    """Review M10: a uv environment has no pip; without uv the install says how to fix it."""

    def test_no_uv_and_no_pip_is_said(self):
        with mock.patch.object(triton_setup, "find_uv", return_value=None), \
                mock.patch.object(triton_setup, "has_pip", return_value=False):
            with self.assertRaises(ValueError) as refused:
                triton_setup.install_command("triton-windows==3.9.0.post30", python="PY")
        self.assertIn("uv not found", str(refused.exception))

    def test_pip_is_used_when_there_is_pip(self):
        with mock.patch.object(triton_setup, "find_uv", return_value=None), \
                mock.patch.object(triton_setup, "has_pip", return_value=True):
            self.assertEqual(triton_setup.install_command("t==1", python="PY"), ["PY", "-m", "pip", "install", "t==1"])


class ServerRobustness(Endpoints):
    """Review M5, M12, M13: refreshes, GET errors and a profile that cannot be read."""

    def test_a_refresh_error_is_cleared_by_the_next_success_and_the_profile_is_read_anyway(self):
        engine = FakeEngine()
        failures = [OSError("profile.json: being written")]

        def refresh():
            engine.weights += 1
            if failures:
                raise failures.pop()

        engine.refresh_weights = refresh
        self.app.engine = engine
        self.app.refresh_engine()
        self.assertIn("being written", self.app.engine_error)
        self.assertEqual(engine.machines, 1)  # the new profile is read all the same
        self.app.refresh_engine()
        self.assertIsNone(self.app.engine_error)

    def test_a_get_that_fails_is_answered(self):
        with mock.patch.object(self.manager, "state", side_effect=FileNotFoundError("gone while read")):
            status, answer = self.call("GET", "/api/models")
        self.assertEqual(status, 500)
        self.assertIn("gone while read", answer["error"])
        status, _ = self.call("GET", "/api/models")  # the server is still there
        self.assertEqual(status, 200)

    def test_an_engine_that_fails_to_start_leaves_the_page_in_setup_mode(self):
        from zimage_consumer import server

        def broken():
            raise ValueError("profile.json: Expecting value: line 1 column 1 (char 0)")

        app = server.start_app(broken, self.tmp / "out2", manager=self.manager, can_build=lambda: True)
        self.assertIsNone(app.engine)
        self.assertIn("Expecting value", app.engine_error)
        with self.assertRaises(ValueError):  # without the manager nothing could fix it from the page
            server.start_app(broken, self.tmp / "out3", manager=None, can_build=lambda: True)


class ProfileWrites(unittest.TestCase):
    """Review M13: a measure stopped while it writes leaves the old profile whole."""

    def test_the_profile_is_replaced_whole(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, True)
        path = root / "profile.json"
        machine = budget.Machine.load(Path(__file__).parent / "data" / "laptop-machine.json")
        machine.save(path)
        before = path.read_bytes()
        machine.name = "changed"
        with mock.patch.object(budget.os, "replace", side_effect=OSError("stopped")):
            with self.assertRaises(OSError):
                machine.save(path)
        self.assertEqual(path.read_bytes(), before)


class ServeLayout(unittest.TestCase):
    """Review M4: options that point the engine outside the manager's layout turn the
    Models panel off, rather than install where the engine does not look."""

    def args(self, *argv):
        import argparse
        from zimage_consumer import __main__ as cli
        parser = argparse.ArgumentParser()
        cli._common(parser)
        return parser.parse_args(list(argv))

    def test_the_default_layout_keeps_the_manager(self):
        from zimage_consumer.__main__ import custom_layout
        self.assertEqual(custom_layout(self.args()), [])
        self.assertEqual(custom_layout(self.args("--snapshot", "D:/w/Z-Image-Turbo")), [])
        self.assertEqual(custom_layout(self.args("--snapshot", "D:/w/Z-Image-Turbo",
                                                 "--fp8-dir", "D:/w/Z-Image-Turbo-fp8")), [])

    def test_another_name_or_directory_is_found(self):
        from zimage_consumer.__main__ import custom_layout
        self.assertEqual(len(custom_layout(self.args("--snapshot", "D:/w/zit"))), 1)
        self.assertEqual(len(custom_layout(self.args("--convrot-dir", "E:/convrot"))), 1)

    def test_serve_without_the_manager_when_the_layout_is_custom(self):
        from zimage_consumer import __main__ as cli
        seen = {}

        def run(make_engine, host, port, out, open_browser=False, manager=None, can_build=None):
            seen["manager"] = manager

        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, True)
        args = self.args("--snapshot", str(root / "zit"), "--machine", str(root / "profile.json"))
        args.host, args.port, args.open = "127.0.0.1", 0, False
        with mock.patch("zimage_consumer.server.serve", run), self.assertRaises(SystemExit):
            cli.serve(args)  # nothing there, and the page could not install it
        with mock.patch("zimage_consumer.server.serve", run), \
                mock.patch("zimage_consumer.models.base_ready", return_value=True):
            (root / "profile.json").write_text("{}", encoding="utf-8")
            cli.serve(args)
        self.assertIsNone(seen["manager"])
