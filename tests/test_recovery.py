"""After an error: the weight loader is stopped, the web worker goes on, no partial PNG is left."""

from datetime import datetime
import errno
import json
from pathlib import Path
import shutil
import tempfile
import threading
import time
import unittest
from unittest import mock

from PIL import Image
import torch

from zimage_consumer import streaming
from zimage_consumer.engine import Request, Result
from zimage_consumer.runtime import ConsumerRuntime, ImageCache
from zimage_consumer.server import App


PLAN = {"exact": True, "profile": {"dit": "bf16", "text": "bf16", "decode": "exact"}, "seconds": {"total": 1.0}}


class FakeSlot:
    def __init__(self, nbytes):
        self.buffer = bytearray(1)
        self.free_event = None


class FakeUnit:
    def __init__(self, name):
        self.name = name
        self.device_bytes = self.slot_bytes = 16
        self.host_bytes = 16


def no_cuda():
    return [mock.patch.object(streaming, "Slot", FakeSlot),
            mock.patch.object(torch.cuda, "synchronize", lambda *a, **k: None),
            mock.patch.object(torch.cuda, "empty_cache", lambda *a, **k: None)]


class LoaderStop(unittest.TestCase):
    def setUp(self):
        for patch in no_cuda():
            patch.start()
            self.addCleanup(patch.stop)

    def bare_runtime(self, stream):
        runtime = ConsumerRuntime.__new__(ConsumerRuntime)
        runtime.text = None
        runtime.dit = {"stream": stream}  # a transformer phase interrupted by an exception
        runtime.engine = mock.Mock()
        runtime.engine.host.buffers = []
        runtime.planned_decode = runtime.planned_encode = None
        runtime.plans = []
        runtime.image_cache = ImageCache()
        return runtime

    def test_close_in_the_middle_of_the_text_encoder_stops_the_loader(self):
        units = [FakeUnit(f"text.layers.{i}") for i in range(3)]
        stream = streaming.StreamPhase(mock.Mock(), units, 3)
        runtime = self.bare_runtime(None)
        runtime.dit, runtime.text = None, {"stream": stream}  # an error while encoding the prompt
        runtime.close()
        stream.thread.join(timeout=5)
        self.assertFalse(stream.thread.is_alive())
        self.assertIsNone(runtime.text)

    def test_close_stops_the_loader_even_if_ending_the_phase_fails(self):
        units = [FakeUnit(f"dit.layers.{i}") for i in range(3)]
        stream = streaming.StreamPhase(mock.Mock(), units, 3)
        runtime = self.bare_runtime(stream)
        runtime._end_transformer = mock.Mock(side_effect=RuntimeError("CUDA error: an illegal memory access"))
        runtime.close()
        stream.thread.join(timeout=5)
        self.assertFalse(stream.thread.is_alive())

    def test_close_in_the_middle_of_the_transformer_stops_the_loader(self):
        units = [FakeUnit(f"dit.layers.{i}") for i in range(3)]
        stream = streaming.StreamPhase(mock.Mock(), units, 3)  # its loader waits for the plan
        self.assertTrue(stream.thread.is_alive())
        runtime = self.bare_runtime(stream)
        runtime.close()
        stream.thread.join(timeout=5)
        self.assertFalse(stream.thread.is_alive())
        self.assertIsNone(runtime.dit)


class FakePinned:
    """Stands for PinnedBuffer: records what was pinned and released."""
    live = []
    fail_after = None

    def __init__(self, nbytes):
        if FakePinned.fail_after is not None and len(FakePinned.live) >= FakePinned.fail_after:
            raise RuntimeError("cudaHostRegister failed (simulated)")
        self.nbytes = nbytes
        self.tensor = torch.zeros(nbytes, dtype=torch.uint8)
        FakePinned.live.append(self)

    def close(self):
        if self in FakePinned.live:
            FakePinned.live.remove(self)
        self.tensor = None


class PinnedRelease(unittest.TestCase):
    """Pinned RAM is released on every path, also when a read or a pin fails half way."""

    def setUp(self):
        FakePinned.live, FakePinned.fail_after = [], None
        patch = mock.patch.object(streaming, "PinnedBuffer", FakePinned)
        patch.start()
        self.addCleanup(patch.stop)

    def engine(self):
        engine = streaming.Engine.__new__(streaming.Engine)
        engine.reader = mock.Mock()
        engine.host = streaming.HostPool(8, 2)
        engine.cache_plan, engine.cache = {"u"}, {}
        engine.stats = streaming.Stats()
        return engine

    def test_a_failed_read_into_a_new_cache_entry_unpins_it(self):
        engine = self.engine()
        engine.reader.read.side_effect = OSError(errno.EIO, "read error (simulated)")
        with self.assertRaises(OSError):
            engine.fetch(FakeUnit("u"))
        self.assertEqual(engine.cache, {})
        self.assertEqual(len(FakePinned.live), 2)  # only the staging buffers
        engine.close()
        self.assertEqual(FakePinned.live, [])

    def test_close_releases_cache_and_staging(self):
        engine = self.engine()
        engine.fetch(FakeUnit("u"))
        self.assertEqual(len(FakePinned.live), 3)
        engine.close()
        engine.close()  # twice is harmless
        self.assertEqual(FakePinned.live, [])

    def test_a_pool_that_cannot_pin_every_buffer_releases_the_others(self):
        FakePinned.fail_after = 1
        with self.assertRaises(RuntimeError):
            streaming.HostPool(8, 3)
        self.assertEqual(FakePinned.live, [])


class FakeEngine:
    machine = mock.Mock(name="machine")
    fp8 = None

    def __init__(self, out):
        self.out = out
        self.calls = 0

    def defaults(self):
        return {"vram_gib": 5.0, "ram_gib": 8.0}

    def warm(self):
        pass

    def generate(self, request, progress, cancel):
        self.calls += 1
        result = Result(request=request, image=Image.new("RGB", (16, 16)), plan=PLAN, seconds={},
                        pixels_sha256="0" * 64, exact=True, memory={},
                        created=datetime.now().isoformat(timespec="seconds"))
        if self.calls == 1:  # the disk is full when the first PNG is written
            result.save = mock.Mock(side_effect=OSError(errno.ENOSPC, "No space left on device"))
        return result


class Worker(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_a_failed_save_does_not_stop_the_queue(self):
        app = App(FakeEngine(self.tmp), self.tmp)
        data = {"prompt": "a cat", "width": 256, "height": 256, "seed": 1, "vram_gib": 5.0, "ram_gib": 8.0,
                "mode": "exact"}
        first, second = app.submit(data), app.submit({**data, "seed": 2})
        deadline = time.monotonic() + 10
        while len(app.recent) < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        states = {job.id: job for job in app.recent}
        self.assertEqual(states[first].status, "failed")
        self.assertIn("No space left", states[first].error)
        self.assertEqual(states[second].status, "done")
        self.assertIsNone(app.current)
        self.assertEqual(len(list(self.tmp.glob("*.png"))), 1)


class Abort(BaseException):
    """Not an Exception: what only the worker's last guard catches."""


class AbortingEngine(FakeEngine):
    def generate(self, request, progress, cancel):
        self.calls += 1
        if self.calls == 1:
            raise Abort("stopped from below")
        return Result(request=request, image=Image.new("RGB", (16, 16)), plan=PLAN, seconds={"total": 1.0},
                      pixels_sha256="0" * 64, exact=True, memory={},
                      created=datetime.now().isoformat(timespec="seconds"))


class Jobs(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_a_save_error_is_the_jobs_failure(self):
        from zimage_consumer.server import Job
        app = App.__new__(App)
        app.engine, app.out, app.notify = FakeEngine(self.tmp), self.tmp, lambda: None
        job = Job(Request("a cat", 256, 256, 1, 5.0, 8.0, "exact"))
        app._run(job)  # the first save fails: no exception may leave _run
        self.assertEqual(job.status, "failed")
        self.assertIn("No space left", job.error)

    def test_the_worker_survives_anything(self):
        app = App(AbortingEngine(self.tmp), self.tmp)
        data = {"prompt": "a cat", "width": 256, "height": 256, "seed": 1, "vram_gib": 5.0, "ram_gib": 8.0}
        first, second = app.submit(data), app.submit({**data, "seed": 2})
        deadline = time.monotonic() + 10
        while len(app.recent) < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        states = {job.id: job for job in app.recent}
        self.assertEqual(states[first].status, "failed")
        self.assertEqual(states[second].status, "done")

    def test_a_convrot_retry_starts_the_steps_again(self):
        from zimage_consumer.server import Job
        seen = []

        class RetryingEngine(FakeEngine):
            def generate(self, request, progress, cancel):
                progress({"phase": "step", "step": 5})
                progress({"phase": "retry", "reason": "RuntimeError: launch failed"})
                seen.append((job.phase, job.step))
                self.calls = 1  # the PNG is written
                return super().generate(request, progress, cancel)

        app = App.__new__(App)
        app.engine, app.out, app.notify = RetryingEngine(self.tmp), self.tmp, lambda: None
        app.changed = threading.Condition()
        job = Job(Request("a cat", 256, 256, 1, 5.0, 8.0, "performance"))
        app._run(job)
        self.assertEqual(seen, [("retry", 0)])
        self.assertEqual(job.status, "done")

    def test_history_shows_only_checked_metadata(self):
        from PIL.PngImagePlugin import PngInfo
        from zimage_consumer.engine import PNG_KEY
        info = PngInfo()
        info.add_text(PNG_KEY, json.dumps({"request": {"prompt": "x", "mode": "<img src=x onerror=alert(1)>"},
                                           "profile": {}, "exact": True}))
        Image.new("RGB", (8, 8)).save(self.tmp / "evil.png", pnginfo=info)
        good = Result(request=Request("a cat", 256, 256, 2**63 - 1, 5.0, 8.0, "exact"),
                      image=Image.new("RGB", (8, 8)), plan=PLAN, seconds={"total": 1.0}, pixels_sha256="0" * 64,
                      exact=True, created="2026-12-05T10:00:00")
        good.save(self.tmp)
        app = App.__new__(App)
        app.out = self.tmp
        items = {item["file"]: item["metadata"] for item in app.history()}
        self.assertIsNone(items["evil.png"])
        (clean,) = [m for f, m in items.items() if f != "evil.png"]
        self.assertEqual(clean["request"]["seed"], str(2**63 - 1))


class AtomicPng(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def result(self):
        return Result(request=Request("a cat", 256, 256, 1, 5.0, 8.0, "exact"), image=Image.new("RGB", (16, 16)),
                      plan=PLAN, seconds={}, pixels_sha256="0" * 64, exact=True, memory={},
                      created="2026-12-05T10:00:00")

    def test_interrupted_write_leaves_nothing(self):
        original = Image.Image.save

        def half_then_fail(image, path, *args, **kwargs):
            Path(path).write_bytes(b"\x89PNG partial")
            raise OSError(errno.ENOSPC, "No space left on device")

        with mock.patch.object(Image.Image, "save", half_then_fail), self.assertRaises(OSError):
            self.result().save(self.tmp)
        self.assertEqual(list(self.tmp.iterdir()), [])
        path = self.result().save(self.tmp)
        self.assertEqual([p.name for p in self.tmp.iterdir()], [path.name])
        self.assertIs(Image.Image.save, original)


if __name__ == "__main__":
    unittest.main()
