"""The input images in the server (docs/img2img.md): what it keeps of them, the one gate to
the RAM they take beside an image being made, and what a job keeps once it is over."""

from datetime import datetime
from contextlib import contextmanager
import gc
import http.client
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock
import weakref

from PIL import Image

from zimage_consumer import budget, img2img, server
from zimage_consumer.engine import Cancelled, Request, Result, pixels_sha256

MiB = budget.MiB
GOOD = {"prompt": "a cat", "width": 256, "height": 256, "seed": 1, "vram_gib": 5.5, "ram_gib": 4.0, "mode": "exact"}


def picture(size=(256, 256)):
    return Image.effect_noise(size, 60).convert("RGB")


def file_of(image, kind="PNG"):
    file = io.BytesIO()
    image.save(file, kind)
    file.seek(0)
    return file


class Engine:
    """Makes an image when told to: ``generate`` waits for ``go``, after its plan when ``plans``."""
    machine = mock.Mock(name="machine")
    fp8 = None
    peak = 3 * 1024  # MiB of the 4 GiB asked

    def __init__(self):
        self.go, self.running, self.seen, self.plans, self.ends = threading.Event(), threading.Event(), [], True, None

    def defaults(self):
        return {"vram_gib": 5.5, "ram_gib": 8.0}

    def warm(self):
        pass

    def plan_now(self, progress):
        progress({"phase": "plan", "plan": {"request": {"ram_GiB": 4.0}, "memory": {"ram_peak_MiB": self.peak, "held_MiB": 0}}})

    def generate(self, request, progress, cancel):
        self.seen.append(request)
        if self.plans:
            self.plan_now(progress)
        self.progress = progress
        self.running.set()
        if not self.go.wait(20):
            raise TimeoutError
        if self.ends is not None:
            raise self.ends
        return Result(request=request.released(), image=Image.new("RGB", (16, 16)), seconds={"total": 1.0},
                      plan={"profile": {"dit": "bf16", "text": "bf16", "decode": "exact"}, "seconds": {"total": 1.0}},
                      pixels_sha256="0" * 64, exact=True, created=datetime.now().isoformat(timespec="seconds"))


KEPT = img2img.kept_bytes((512, 512))


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patch = mock.patch.object(server, "summarize", lambda plan: {})
        patch.start()
        self.addCleanup(patch.stop)
        self.engine = Engine()
        self.app = server.App(self.engine, tmp.name)
        self.addCleanup(self.finish)

    def finish(self):
        """The jobs over, before their directory goes."""
        self.engine.go.set()
        self.until(lambda: self.app.current is None and not self.app.queue)

    def start(self, **change):
        """A job up to its ``generate``."""
        job = self.app.submit({**GOOD, **change})
        self.assertTrue(self.engine.running.wait(10))
        return job

    def until(self, what, seconds=10):
        deadline = time.monotonic() + seconds
        while not what():
            self.assertLess(time.monotonic(), deadline, "waited too long")
            time.sleep(0.005)

    def background(self, call):
        """``call`` in a thread: its (done, answer)."""
        done, answer = threading.Event(), []

        def run():
            try:
                answer.append(call())
            except Exception as error:
                answer.append(error)
            done.set()
        threading.Thread(target=run, daemon=True).start()
        return done, answer

    def waits(self, done):
        """The call waits for RAM, and goes on doing so."""
        self.until(lambda: self.app.inputs_waiting)
        self.assertFalse(done.wait(0.1))


class Kept(Base):
    def add(self, image):
        return self.app.add_image(file_of(image))

    def test_an_image_sent_is_the_requests(self):
        image = picture((512, 256))
        answer = self.add(image)
        self.assertEqual((answer["width"], answer["height"]), (512, 256))
        made, source = self.app.request({**GOOD, "width": 512, "image": answer["image"], "strength": 0.25})
        self.assertEqual((made.image, made.image_sha256, made.steps), (None, "", 2))  # its pixels: when it runs
        self.assertEqual(source.at(512, 256).tobytes(), image.tobytes())
        self.assertEqual(source.at(256, 256).size, (256, 256))
        again, _ = self.app.request({**GOOD, "width": 512, "image": answer["image"]})
        self.assertEqual(again.image_sha256, pixels_sha256(image))
        self.assertEqual(self.app.request(GOOD), (Request.from_dict(GOOD), None))
        with Image.open(io.BytesIO(source.small)) as small:
            self.assertEqual((small.format, small.size), ("JPEG", (320, 160)))

    def test_the_job_runs_those_pixels(self):
        image = picture()
        key = self.add(image)["image"]
        self.engine.go.set()
        self.start(image=key, strength=0.5)
        self.until(lambda: self.app.recent)
        self.assertEqual(self.engine.seen[0].image.tobytes(), image.tobytes())
        metadata = self.app.recent[0].result["metadata"]["request"]
        self.assertEqual((metadata["image_sha256"], metadata["strength"]), (pixels_sha256(image), 0.5))

    def test_an_image_the_server_does_not_have_is_refused_never_ignored(self):
        with self.assertRaises(ValueError):
            self.app.request({**GOOD, "image": "0" * 64})
        first = self.add(picture((64, 64)))["image"]
        for side in range(80, 80 + 16 * server.IMAGES_KEPT, 16):
            self.add(picture((side, side)))
        self.assertEqual(len(self.app.images), server.IMAGES_KEPT)
        with self.assertRaises(ValueError):
            self.app.request({**GOOD, "image": first})

    def test_a_result_as_the_input_and_nothing_outside_the_results(self):
        picture().save(self.app.out / "r.png")
        self.assertEqual(self.app.add_image({"file": "r.png"})["width"], 256)
        for name in ("../r.png", "a/r.png", 3, ".zic"):
            with self.assertRaises(ValueError):
                self.app.add_image({"file": name})

    def test_the_metadata_shown(self):
        def shown(**change):
            public = Request(**GOOD, image=picture(), strength=0.5).check().public()
            return server.public_metadata({
                "request": {**public, **change}, "exact": True, "pixels_sha256": "0" * 64,
                "profile": {"dit": "bf16", "text": "bf16", "decode": "exact"}, "seconds": {"total": 1},
                "predicted_seconds": 1})
        self.assertEqual(shown()["request"]["strength"], 0.5)
        self.assertEqual(shown()["request"]["seed"], "1")
        self.assertIsNone(shown(strength="<b>"))
        self.assertIsNone(shown(image_sha256="<b>"))


class OneGate(Base):
    """``App.input_memory`` (external review of 0.3.0, P1-2): an input image that arrives while
    an image is made stays within what that image's plan leaves, or waits for its end."""

    def test_what_fits_the_room_goes_on(self):
        self.start()
        room = self.app.current.room
        # 4 GiB asked, 3 of peak, less the image's own (64 MiB, and 36 bytes a pixel)
        self.assertEqual(room, 1024 * MiB - 64 * MiB - 36 * 256 * 256)
        self.app.add_image(file_of(picture((512, 512))))
        self.assertEqual(self.app.current.room, room - KEPT)  # what it keeps
        with self.assertRaises(ValueError):
            self.app.add_image(io.BytesIO(b"not an image"))
        self.assertEqual((self.app.current.room, self.app.input_busy), (room - KEPT, False))

    def test_what_does_not_waits_for_the_images_end(self):
        self.engine.peak = 4 * 1024 - 256  # the planner's margin: 128 MiB or so for the rest
        opened = []
        with mock.patch.object(img2img, "open_image", side_effect=lambda source, room, keep: self.hold(room, opened, keep)):
            self.start()
            done, answer = self.background(lambda: self.app.add_image(file_of(picture())))
            self.waits(done)
            self.assertEqual(opened, [])
            second = self.app.submit({**GOOD, "seed": 2})
            self.engine.go.set()
            self.assertTrue(done.wait(10))
        self.assertEqual(opened, [None])  # no image was being made: the next one waited for it
        self.until(lambda: len(self.app.recent) == 2)
        self.assertEqual(self.app.recent[0].id, second)
        self.assertEqual(answer[0]["width"], 256)

    def hold(self, room, opened, keep):
        with room(300 * MiB, 4 * 256 * 256):
            opened.append(self.app.current)
            time.sleep(0.05)
            return keep(picture())

    def test_an_image_is_among_those_held_before_the_next_is_let_in(self):
        # External review of 034d0bb, P1-2: the small copy was made, and the image counted,
        # after the gate had let the next one in.
        kept, small, leave = [], server.InputImage, self.app.input_memory

        @contextmanager
        def gate(need, keeps=0, wait=True):
            with leave(need, keeps, wait):
                yield
                kept.append((len(made), len(self.app.images)))
        made = []
        with mock.patch.object(self.app, "input_memory", gate), \
                mock.patch.object(server, "InputImage", lambda pixels: made.append(1) or small(pixels)):
            self.app.add_image(file_of(picture()))
        self.assertEqual(kept, [(0, 0), (1, 1)])  # the header, the pixels

    def test_the_images_held_and_not_planned_are_taken_from_the_room(self):
        key = self.app.add_image(file_of(picture((512, 512))))["image"]
        self.start(image=key)
        own = 64 * MiB + 44 * 256 * 256
        self.assertEqual(self.app.current.room, 1024 * MiB - own - KEPT)

    def test_before_the_plan_nothing_is_let_in(self):
        self.engine.plans = False
        self.start()
        done, _ = self.background(lambda: self.app.add_image(file_of(picture())))
        self.waits(done)
        self.engine.plan_now(self.engine.progress)
        self.assertTrue(done.wait(10))
        self.assertIsNotNone(self.app.current)

    def test_a_retry_is_planned_with_no_image_on_its_way(self):
        self.start()
        inside, leave = threading.Event(), threading.Event()

        def read():
            with self.app.input_memory(MiB):
                inside.set()
                leave.wait(10)
        self.background(read)
        self.assertTrue(inside.wait(10))
        retried, _ = self.background(lambda: self.engine.progress({"phase": "retry"}))
        self.assertFalse(retried.wait(0.1))
        leave.set()
        self.assertTrue(retried.wait(10))
        done, _ = self.background(lambda: self.app.add_image(file_of(picture())))
        self.waits(done)  # until the new plan
        self.engine.plan_now(self.engine.progress)
        self.assertTrue(done.wait(10))

    def test_what_was_freed_leaves_the_process_before_the_next_is_let_in(self):
        # On Linux the C heap kept 100 MiB after three photos, which nothing counted.
        seen = []
        with mock.patch.object(server, "trim_heap", lambda: seen.append(self.app.input_busy)):
            self.app.add_image(file_of(picture()))
            with self.assertRaises(ValueError):
                self.app.add_image(io.BytesIO(b"not an image"))
        self.assertEqual(seen, [True] * 3)  # the header and the pixels, and the file refused

    def test_one_at_a_time(self):
        inside, most = [], []

        def read():
            with self.app.input_memory(MiB):
                inside.append(1)
                most.append(len(inside))
                time.sleep(0.01)
                inside.pop()
        calls = [self.background(read)[0] for _ in range(5)]
        self.assertTrue(all(done.wait(10) for done in calls))
        self.assertEqual(most, [1] * 5)

    def test_an_image_starts_after_the_input_being_read(self):
        with self.app.input_memory(MiB):
            self.app.submit(GOOD)
            self.assertFalse(self.engine.running.wait(0.1))
        self.assertTrue(self.engine.running.wait(10))

    def test_the_check_of_a_results_source_never_waits_for_the_job(self):
        # External review of 034d0bb, P2-6: it fitted when asked, not after the image being read
        # then, and waited for the end of the job, the page's plan with it.
        image = picture((512, 512))
        key = self.app.add_image(file_of(image))["image"]
        data = {**GOOD, "image": key, "made_from": [pixels_sha256(image), 512, 512]}
        self.start()
        inside, leave = threading.Event(), threading.Event()
        room = self.app.current.room

        def read():
            with self.app.input_memory(MiB, room - MiB // 4):
                inside.set()
                leave.wait(10)
        self.background(read)
        self.assertTrue(inside.wait(10))
        done, answer = self.background(lambda: self.app.request(data))
        self.waits(done)  # for the one being read only
        leave.set()
        self.assertTrue(done.wait(5))
        self.assertIsInstance(answer[0], server.NotReady)
        self.assertIsNotNone(self.app.current)
        self.assertEqual((self.app.inputs_waiting, self.app.input_busy), (0, False))

    def test_a_check_refused_lets_the_next_image_start(self):
        # The next image waits until no input image does (_after_inputs): one that gives up says so.
        with self.app.changed:
            self.app.input_busy, self.app.current = True, mock.Mock(room=0)

        def check():
            with self.app.input_memory(MiB, wait=False):
                pass
        done, answer = self.background(check)
        self.waits(done)
        said, say = [], self.app.changed.notify_all
        with mock.patch.object(self.app.changed, "notify_all", lambda: said.append(self.app.inputs_waiting) or say()):
            with self.app.changed:
                self.app.input_busy = False
                say()
            self.assertTrue(done.wait(5))
        self.app.current = None
        self.assertIsInstance(answer[0], server.NotReady)
        self.assertEqual(said, [0])

    def test_the_check_of_a_results_source(self):
        # A plan with ``made_from`` may make the image at that size: it does not wait for the job.
        image = picture((512, 512))
        key = self.app.add_image(file_of(image))["image"]
        data = {**GOOD, "image": key, "made_from": [pixels_sha256(image), 512, 512]}
        self.engine.peak = 4 * 1024 - 64
        self.start()
        with self.assertRaises(server.NotReady):
            self.app.request(data)
        self.engine.go.set()
        self.until(lambda: self.app.current is None)
        self.assertEqual(self.app.request(data)[0].steps, 6)
        self.engine.go.clear()
        self.engine.running.clear()
        self.start()
        self.app.request(data)  # hashed before: nothing to make
        self.assertFalse(self.app.input_busy)


class MadeFrom(Base):
    """P2-2: "Use these settings" of a result made from another image is refused."""

    def test_only_the_image_the_result_started_from(self):
        one, two = picture((512, 512)), picture((512, 512))
        first, second = (self.app.add_image(file_of(image))["image"] for image in (one, two))
        made_from = [pixels_sha256(img2img.fit(one, 256, 256)), 256, 256]
        self.assertIsNotNone(self.app.request({**GOOD, "width": 512, "image": first, "made_from": made_from})[1])
        for change in ({"image": second}, {}):
            for call in (self.app.request, self.app.submit, self.app.plan):
                with self.subTest(change=change, call=call.__name__), self.assertRaises(server.OtherSource):
                    call({**GOOD, **change, "made_from": made_from})
        self.assertIsNotNone(self.app.request({**GOOD, "image": second})[1])
        for wrong in ([], ["x"], ["x", 250, 256], ["x", 10**6, 256], 7):
            with self.subTest(made_from=wrong), self.assertRaises((ValueError, TypeError)):
                self.app.request({**GOOD, "image": first, "made_from": wrong})
        self.assertFalse(self.app.input_busy)


class Over(Base):
    """P2-3: a job over keeps the digest of its input image, not the pixels; one in the queue
    keeps the image sent, once, whatever the jobs made from it."""

    def job_over(self):
        sent = file_of(picture())
        image = self.app.add_image(sent)["image"]
        source = weakref.ref(self.app.images[image])
        job = self.app.submit({**GOOD, "image": image})
        self.app.images.clear()
        return job, source

    def gone(self, source):
        def free():
            gc.collect()
            return source() is None
        self.engine.seen.clear()
        self.until(free)
        job = self.app.recent[0]
        self.assertEqual((job.source, job.request.image, job.request.from_image), (None, None, True))
        json.dumps(self.app.state())
        return job

    def test_however_it_ends(self):
        for ends, status in ((None, "done"), (budget.Infeasible("no", {}), "refused"), (Cancelled(), "cancelled"),
                             (RuntimeError("a bug"), "failed")):
            with self.subTest(status=status), mock.patch("traceback.print_exc"):
                self.engine.ends = ends
                self.engine.go.set()
                _, source = self.job_over()
                self.until(lambda: self.app.recent and self.app.current is None and not self.app.queue)
                self.engine.ends = None
                self.assertEqual(self.gone(source).status, status)
                self.app.recent.clear()

    def test_cancelled_in_the_queue(self):
        self.start()
        job, source = self.job_over()
        self.assertIsNotNone(source())
        self.assertTrue(self.app.cancel(job))
        self.assertEqual(self.gone(source).status, "cancelled")


class Uploads(Base):
    def setUp(self):
        super().setUp()
        self.httpd = server.Server(("127.0.0.1", 0), server.Handler)
        self.port = self.httpd.server_address[1]
        patch = mock.patch.multiple(server.Handler, app=self.app, hosts={f"127.0.0.1:{self.port}"}, create=True)
        patch.start()
        self.addCleanup(patch.stop)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, path, body, kind="application/octet-stream", length=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        self.addCleanup(connection.close)
        connection.putrequest("POST", path)
        connection.putheader("Content-Length", str(len(body) if length is None else length))
        if kind:
            connection.putheader("Content-Type", kind)
        connection.endheaders()
        connection.send(body)
        return connection

    def answer(self, *args, **options):
        response = self.post(*args, **options).getresponse()
        return response.status, json.loads(response.read())

    def test_a_file_as_it_is(self):
        image = picture((512, 256))
        status, answer = self.answer("/api/image", file_of(image).getvalue())
        self.assertEqual((status, answer["width"], answer["height"]), (200, 512, 256))
        self.assertEqual(self.app.images[answer["image"]].at(512, 256).tobytes(), image.tobytes())

    def test_a_body_too_large_is_refused_unread(self):
        # The length alone: none of the body is sent.
        for path, kind, most in (("/api/image", "application/octet-stream", server.MAX_FILE),
                                 ("/api/image", "application/json", server.MAX_JSON),
                                 ("/api/plan", "application/json", server.MAX_JSON),
                                 ("/api/generate", "application/json", server.MAX_JSON)):
            with self.subTest(path=path, kind=kind):
                status, answer = self.answer(path, b"", kind, length=most + 1)
                self.assertEqual(status, 400)
                self.assertIn(f"{most >> 20} MB", answer["error"])
        self.assertEqual(self.answer("/api/image", b"")[0], 400)
        self.assertEqual(self.answer("/api/image", b"", length=-1)[0], 400)
        for kind in ("text/plain", None, "multipart/form-data; boundary=x"):  # what a cross-site form can send
            self.assertEqual(self.answer("/api/image", b"{}", kind)[0], 400, kind)

    def test_an_upload_cut_short_leaves_nothing(self):
        raw = file_of(picture()).getvalue()
        connection = self.post("/api/image", raw[:1000], length=len(raw))
        connection.sock.close()
        time.sleep(0.1)
        with self.assertRaises(ValueError):
            self.app.receive_image(io.BytesIO(raw[:1000]), len(raw))
        self.assertEqual((len(self.app.images), self.app.input_busy, self.app.inputs_waiting), (0, False, 0))
        self.assertEqual(self.answer("/api/image", raw)[0], 200)

    def test_the_page_is_told_why(self):
        key = self.app.add_image(file_of(picture()))["image"]
        data = {**GOOD, "image": key, "made_from": ["0" * 64, 256, 256]}
        status, answer = self.answer("/api/plan", json.dumps(data).encode(), "application/json")
        self.assertEqual((status, answer["other_source"]), (400, True))
        status, answer = self.answer("/api/plan", json.dumps({**GOOD, "image": "0"}).encode(), "application/json")
        self.assertEqual((status, answer["other_source"]), (400, False))


if __name__ == "__main__":
    unittest.main()
