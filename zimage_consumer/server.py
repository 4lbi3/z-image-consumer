"""The local web UI: a page and a small JSON API over ``Engine``, standard library only.

Images run one at a time on a worker thread, in the order they were asked for.
The page follows them through ``/api/events`` (server-sent events: the whole
state, sent again at every change). Plans are answered at once, from any thread,
so the time estimate follows the sliders.

The server listens on 127.0.0.1 by default. Requests must name this host
(against DNS rebinding) and POSTs must carry JSON or, for an image's file,
application/octet-stream (a cross-site form can send neither), so other web pages
cannot start images.

    GET  /                  the page
    GET  /api/info          machine, defaults, sizes
    GET  /api/defaults      the budgets free now (VRAM others do not use, RAM available)
    POST /api/plan          {prompt, width, height, vram_gib, ram_gib, mode, image?, strength?, made_from?}
                            -> plan or refusal
    POST /api/image         the file's bytes (application/octet-stream) or {file: a result's name}
                            -> {image: its id, width, height}: an input image (image to image), kept in
                            memory; GET /api/image/ID is a small JPEG of it
    POST /api/generate      same body plus seed -> {job}
    POST /api/cancel        {job} -> cancels it, running or queued
    GET  /api/events        server-sent events with the state
    GET  /api/history       the PNGs of the output directory, newest first, with their metadata
    GET  /outputs/NAME      a PNG; /outputs/NAME?thumb=1 a small JPEG of it

The models (docs/models.md):

    GET  /api/models            every component's state, the packs, the running task's progress
    POST /api/models/install    {target: component id or "pack:exact" / "pack:performance"} -> {task}
    POST /api/models/cancel     {task?} -> cancels it (partial downloads are kept, to resume)
    POST /api/models/verify     {component} -> {task}: hashes its files
    POST /api/models/triton     {} -> {task}: installs and checks Triton (ConvRot)
    POST /api/models/calibrate  {} -> {task}: measures this computer (tools/calibrate.py)
    POST /api/models/compile    {} -> {task}: compiles ConvRot's blocks (zimage_consumer.precompile)

These POSTs are answered only when the server listens on the loopback address (the
default): elsewhere the host is not checked, and they download, install and use the GPU.

The server starts without models: the page then shows what to download, and the
engine is built once the base files, some weights and the machine profile are there.
"""

from collections import OrderedDict, deque
import contextlib
from dataclasses import replace
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import itertools
import json
from pathlib import Path
import re
import tempfile
import sys
import threading
import time
import traceback
from urllib.parse import parse_qs, urlparse
import os
import webbrowser

from . import budget, img2img
from .engine import STEPS, Cancelled, Request, pixels_sha256, read_metadata, trim_heap

SETUP_DEFAULTS = {"vram_gib": 5.5, "ram_gib": 8.0, "device_total_gib": 6.0, "ram_total_gib": 16.0,
                  "ram_available_gib": 8.0}  # before the engine exists: only to draw the sliders

PAGE = Path(__file__).with_name("ui") / "index.html"
PLAN_PLACEHOLDER = "a photograph"  # planning before a prompt is typed: a short prompt's tokens
SIZES = [  # (label, width, height)
    ("512²", 512, 512), ("768²", 768, 768), ("1024²", 1024, 1024), ("1536²", 1536, 1536), ("2048²", 2048, 2048),
    ("3:4", 896, 1184), ("4:3", 1184, 896), ("2:3", 832, 1248), ("3:2", 1248, 832),
    ("9:16", 720, 1280), ("16:9", 1280, 720),
]
IMAGES_KEPT = 4  # input images held in memory
MAX_JSON = 2**20  # bytes of a request's body
MAX_FILE = 64 * 2**20  # bytes of an input image's file
NAME = re.compile(r"^[\w.-]+\.png$")


def summarize(plan):
    """What the page shows of a plan."""
    s, m, l = plan["seconds"], plan["memory"], plan["layout"]
    return {
        "ok": True, "total": s["total"], "range": s["total_range"],
        "seconds": {"load": s.get("rebuild", 0.0), "compile": s.get("compile", 0.0), "encode": s["encode"],
                    "transformer_load": s["load"],
                    "denoise": s["denoise"], "decode": s["decode"], "step": s["step"]},
        "profile": plan["profile"], "exact": plan["exact"], "bound": plan["bound"],
        "gives_up": budget.gives_up(plan["profile"]), "compile": s.get("compile", 0.0),
        "memory": {"vram_peak_gib": round(m["vram_peak_MiB"] / 1024, 2),
                   "ram_peak_gib": round(m["ram_peak_MiB"] / 1024, 2),
                   "ram_cache_gib": round(l["ram_cache_MiB"] / 1024, 2),
                   "decode_host_gib": round(m["decode_host_MiB"] / 1024, 2)},
        "layout": {"resident_blocks": l["resident_blocks"], "slots": l["slots"], "tokens": l["tokens"],
                   "cached_dit_blocks": l["cached_dit_blocks"], "cached_text_layers": l["cached_text_layers"]},
        "alternatives": plan.get("alternatives", []),
        "text": budget.format_plan(plan),
    }


def own_ram(request):
    """Of the RAM an image's plan leaves within its budget (``budget.RAM_MARGIN`` at least), what
    stays for the image itself: its pixels from the GPU to the PNG (34 bytes each, measured at
    2048 x 2048), the two copies of its input image, and 64 MiB for the rest. The input images
    that arrive meanwhile may take what is left (``App.input_memory``)."""
    return (64 << 20) + (36 + (8 if request.from_image else 0)) * request.width * request.height


HEX64 = re.compile(r"^[0-9a-f]{64}$")
WEIGHTS = ("bf16", "lossless", "fp8", "convrot")  # a profile's weights (budget.profile_of)


def request_view(request):
    """A request as the page gets it: the seed as a decimal string (exact past 2^53)."""
    return {**request.public(), "seed": str(request.seed)}


def public_metadata(raw):
    """The metadata of a PNG as the page may show it, or None.

    A PNG in the output directory may come from anywhere, so its text chunk is read
    against a fixed schema: known keys, checked types and values, numbers as numbers,
    the seed as a decimal string. Nothing else reaches the page."""
    try:
        r, profile, seconds = raw["request"], raw["profile"], raw["seconds"]
        request = Request.from_dict({k: r[k] for k in ("prompt", "width", "height", "seed", "vram_gib", "ram_gib",
                                                       "mode")})
        view = request_view(request)
        if "image_sha256" in r:  # image to image: the input image itself is not in the PNG
            if not isinstance(r["image_sha256"], str) or not HEX64.match(r["image_sha256"]):
                return None
            view.update(strength=replace(request, strength=r["strength"]).check().strength,
                        image_sha256=r["image_sha256"])
        clean_profile = {"dit": profile["dit"], "text": profile["text"], "decode": profile["decode"]}
        steps = profile.get("step_cache")
        if steps:
            if not isinstance(steps, list) or not all(type(v) is int and 1 <= v <= 8 for v in steps):
                return None
            clean_profile["step_cache"] = list(steps)
        if clean_profile["dit"] not in WEIGHTS or clean_profile["text"] not in WEIGHTS                 or clean_profile["decode"] not in ("exact", "tiles"):
            return None
        sha = raw["pixels_sha256"]
        if not isinstance(sha, str) or not HEX64.match(sha) or not isinstance(raw["exact"], bool):
            return None
        total, predicted = float(seconds["total"]), float(raw["predicted_seconds"])
        created = raw.get("created", "")
        return {"request": view, "profile": clean_profile, "exact": raw["exact"],
                "pixels_sha256": sha, "seconds": {"total": total}, "predicted_seconds": predicted,
                "created": created if isinstance(created, str) else ""}
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


def refusal(error):
    return {"ok": False, "reason": error.reason, "needs": error.needs}


class Job:
    ids = itertools.count(1)

    def __init__(self, request, source=None):
        self.id = next(self.ids)
        self.request = request
        self.source = source  # the InputImage it starts from, until it ends
        self.room = None  # RAM that input images may take while it runs (App.input_memory); None: not planned yet
        self.status = "queued"  # running, done, failed, cancelled, refused
        self.phase = None
        self.step = 0
        self.plan = None
        self.started = self.finished = None
        self.result = None  # {file, metadata} when done
        self.error = None
        self.cancel = False

    def end(self, status):
        """Over: what it keeps is a record (``App.recent``), not the pixels it started from."""
        self.status, self.source, self.request = status, None, self.request.released()

    def state(self):
        return {"id": self.id, "status": self.status, "phase": self.phase, "step": self.step, "steps": self.request.steps,
                "request": request_view(self.request), "plan": self.plan, "result": self.result, "error": self.error,
                "elapsed": round((self.finished or time.monotonic()) - self.started, 2) if self.started else None}


class InputImage:
    """An input image as the server keeps it: its pixels (``img2img.open_image``), a small
    JPEG, and the SHA-256 of the pixels it gave at each size asked for."""

    def __init__(self, pixels):
        self.pixels, self.digests = pixels, {}
        self.nbytes = img2img.kept_bytes(pixels.size)
        small = io.BytesIO()
        pixels.resize([max(1, round(side * min(1, 320 / max(pixels.size)))) for side in pixels.size],
                      reducing_gap=2.0).save(small, "JPEG", quality=85)
        self.small = small.getvalue()

    def at(self, width, height):
        made = img2img.fit(self.pixels, width, height)
        self.digests[width, height] = pixels_sha256(made)
        return made


class OtherSource(ValueError):
    """The settings are of a result made from another input image than the one chosen."""


class NotReady(Exception):
    """No engine yet: the models or the machine profile are missing (HTTP 409)."""


class App:
    inputs_waiting = 0  # input images that wait for RAM (input_memory)
    input_busy = False  # one is being read

    def __init__(self, engine, out, manager=None, make_engine=None, can_build=None):
        """``engine`` may be None (no models yet): ``make_engine`` builds it once
        ``can_build()`` says the base files and the machine profile are there, after a
        task of ``manager`` (downloads.Manager) has finished."""
        self.engine = engine
        self.manager = manager
        self.make_engine = make_engine
        self.can_build = can_build or (lambda: False)
        self.engine_error = None
        self.building = False
        self.engine_lock = threading.Lock()
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.queue = deque()
        self.current = None
        self.recent = deque(maxlen=20)  # finished jobs
        self.images = OrderedDict()  # InputImage by id, the last used last
        self.images_lock = threading.Lock()
        # Held while an image is made, and while a task of the manager that must not run
        # beside one does (a conversion, the Triton test, the measure): see exclusive().
        self.gpu_lock = threading.Lock()
        self.version = 0
        self.changed = threading.Condition()
        self.ready = engine is None  # the planner has run once (nothing to warm without an engine)
        self.defaults = engine.defaults() if engine is not None else dict(SETUP_DEFAULTS)
        if engine is not None:
            threading.Thread(target=self._warm, daemon=True).start()
        threading.Thread(target=self._work, daemon=True).start()
        if manager is not None:
            manager.on_change = self._models_changed
            manager.exclusive = self.exclusive
            self._models_idle = manager.current is None and not manager.queue

    # ---- models ---------------------------------------------------------------------

    def _models_changed(self):
        """After a task of the manager: build the engine, or tell it which weights are there."""
        manager = self.manager
        idle = manager.current is None and not manager.queue
        if idle and not self._models_idle:
            threading.Thread(target=self.refresh_engine, daemon=True).start()
        self._models_idle = idle

    @contextlib.contextmanager
    def exclusive(self, task, drop=False):
        """For a task of the manager: waits until no image is being made or queued, then
        keeps new images waiting until it is done. ``drop``: the engine's runtime is dropped
        first, its weights on the GPU and its pinned RAM cache (the Triton test, the measure,
        and the RAM-heavy steps: conversions, the bf16 cast, the ConvRot import). Cancelling
        the task stops the wait."""
        from .downloads import Cancelled as TaskCancelled
        said = False
        while True:
            if task.cancel.is_set():
                raise TaskCancelled()
            if self.gpu_lock.acquire(timeout=0.2):
                with self.changed:
                    idle = self.current is None and not self.queue
                if idle:
                    break
                self.gpu_lock.release()  # the images first
                time.sleep(0.2)
            if not said:
                said = True
                task.phase = "waiting"
                task.log.append("waiting for the images being made")
                self.manager.changed()
        try:
            engine = self.engine
            if drop and engine is not None:
                with engine.lock:
                    engine.drop_runtime()
            yield
        finally:
            self.gpu_lock.release()

    def refresh_engine(self):
        built = False
        with self.engine_lock:
            if self.engine is not None:
                errors = []
                # Each step on its own: a failed refresh does not keep the new profile out,
                # and a success clears what an earlier failure said.
                for step in (self.engine.refresh_weights, self.engine.reload_machine):  # a measure writes a profile
                    try:
                        step()
                    except Exception as error:
                        errors.append(f"{type(error).__name__}: {error}")
                try:
                    self.defaults = self.engine.defaults()
                except Exception as error:
                    errors.append(f"{type(error).__name__}: {error}")
                self.engine_error = "; ".join(errors) or None
            elif self.make_engine is not None and self.can_build():
                self.building = True
                self.notify()
                try:
                    # The engine measures its start and checks the decoders on the GPU:
                    # not beside a task that has the GPU (the measure, a conversion, the
                    # compile). No image runs without an engine, and nothing that holds
                    # ``gpu_lock`` takes ``engine_lock``.
                    with self.gpu_lock:
                        engine = self.make_engine()
                    self.defaults = engine.defaults()
                    self.engine, self.engine_error = engine, None
                except (Exception, SystemExit) as error:
                    self.engine_error = f"{type(error).__name__}: {error}"
                finally:
                    self.building = False
                built = self.engine is not None
        self.notify()
        if built:
            self._warm()
        elif self.engine is not None:  # DF11, Triton or the compile may have just been installed
            self._prepare_decoders()
            self._warm_compiled()

    def _prepare_decoders(self):
        """Compressed weights installed while the server runs: their decoder is compiled and
        checked on the GPU with ``gpu_lock`` (never beside an image, a conversion or the
        measure), and only then offered to the planner (``Engine.prepare_decoders``; until
        then the refreshed inventory holds them back). Before 0.2.0's external review 7 the
        next page's plan did it, beside a running image."""
        prepare = getattr(self.engine, "prepare_decoders", None)
        if prepare is None:
            return
        try:
            with self.gpu_lock:
                prepare()
        except Exception:  # never stop the server for it: the bf16 weights still work
            traceback.print_exc()
        self.notify()

    def models(self):
        if self.manager is None:
            raise NotReady("no model manager in this server")
        state = self.manager.state()
        engine = self.engine
        modes = self.modes()
        restart = bool(getattr(engine, "triton_restart", False))
        state["engine"] = {"ready": engine is not None, "building": self.building, "error": self.engine_error,
                           "modes": modes, "triton_restart": restart,
                           "convrot_error": getattr(engine, "convrot_error", None)}
        if engine is not None:
            # A pack whose files are all there is ready only if this engine can run its mode:
            # Triton installed after the server started needs a restart (docs/models.md).
            for name, pack in state["packs"].items():
                if pack["ready"] and not modes.get(name, True):
                    pack["ready"] = False
                    pack["restart"] = restart
                    convrot_error = getattr(engine, "convrot_error", None)
                    if name == "performance" and convrot_error and not restart:
                        # ConvRot failed here and no other transformer is installed: nothing
                        # to download for the pack, so the page says what helps instead.
                        pack["convrot_failed"] = convrot_error
        return state

    def modes(self):
        engine = self.engine
        if engine is None:
            return {"exact": False, "performance": False}
        return {mode: bool(engine.mode_ready(mode)) for mode in ("exact", "performance")}

    def models_post(self, path, data):
        from .downloads import Refused
        manager = self.manager
        if manager is None:
            raise NotReady("no model manager in this server")
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        try:
            if path == "/api/models/install":
                return {"task": manager.install(data.get("target")).id}
            if path == "/api/models/cancel":
                task = data.get("task")
                return {"cancelled": manager.cancel(None if task is None else int(task))}
            if path == "/api/models/verify":
                return {"task": manager.verify(data.get("component")).id}
            if path in ("/api/models/triton", "/api/models/calibrate", "/api/models/compile"):
                with self.changed:
                    making = self.current is not None or bool(self.queue)
                if making:  # they need the GPU to themselves
                    raise NotReady("an image is being made: try again when it is done")
                if path == "/api/models/triton":
                    return {"task": manager.install_triton().id}
                if path == "/api/models/compile":
                    return {"task": manager.precompile().id}
                return {"task": manager.calibrate().id}
        except Refused as error:
            raise NotReady(str(error)) from None
        raise KeyError(path)

    # ---- state ----------------------------------------------------------------------

    def notify(self):
        with self.changed:
            self.version += 1
            self.changed.notify_all()

    def state(self):
        return {"version": self.version, "ready": self.ready, "engine": self.engine is not None,
                "warming": self.warming(),
                "current": self.current.state() if self.current else None,
                "queue": [job.state() for job in self.queue],
                "recent": [job.state() for job in self.recent]}

    def info(self):
        engine = self.engine
        common = {"sizes": [{"label": label, "width": w, "height": h} for label, w, h in SIZES], "steps": STEPS,
                  "out": str(self.out.resolve()), "models": self.manager is not None, "modes": self.modes()}
        if engine is None:  # setup: nothing touches the GPU yet
            return {**common, "setup": True, "device": None, "machine": None, "defaults": self.defaults,
                    "fp8_available": False, "lossless_available": False, "error": self.engine_error}
        import torch
        self.defaults = engine.defaults()  # what is free now, not at start
        return {**common, "setup": False, "device": torch.cuda.get_device_name(0), "machine": engine.machine.name,
                "defaults": self.defaults, "fp8_available": engine.fp8 is not None,
                "lossless_available": engine.lossless is not None,
                "convrot_available": engine.convrot is not None and "convrot" in (engine.allowed or {}).get("dit", ())}

    def _warm(self):
        self.engine.warm()
        self.ready = True
        self.notify()
        self._warm_compiled()

    def _warm_compiled(self):
        """ConvRot's graph loaded before the first image (``Engine.warm_compiled``): the
        page says "warming up" meanwhile, and an image asked for waits for it. It runs on
        the GPU as an image does: with ``gpu_lock``, taken before the engine's lock as the
        worker takes them, so that a task that needs the GPU alone (the measure, a
        conversion, the compile: ``exclusive``) never runs beside it (0.2.0's Codex
        review: a calibration could start while ConvRot warmed up)."""
        warm = getattr(self.engine, "warm_compiled", None)
        if warm is None:
            return
        try:
            with self.gpu_lock:
                warm(on_change=self.notify)
        except Exception:  # never stop the server for it: the first image loads the graph
            traceback.print_exc()
        self.notify()

    def warming(self):
        engine = self.engine
        return engine is not None and (getattr(engine, "warm_state", None) or {}).get("state") == "warming"

    # ---- the input image (image to image, docs/img2img.md) ----------------------------

    @contextlib.contextmanager
    def input_memory(self, need, keeps=0, wait=True):
        """The one way to the RAM an input image takes: ``need`` bytes at most inside,
        ``keeps`` of them after. One at a time, and never beyond the budget of the image
        being made: what its plan leaves (``Job.room``) is all there is until it ends. With
        more to take, wait for its end (the next image starts after, and is planned with
        what this one kept), or raise NotReady when not to ``wait``: only for the one being
        read then, which takes what it needs of the room first."""
        def allowed():
            job = self.current
            return job is None or job.room is not None and need <= job.room

        with self.changed:
            self.inputs_waiting += 1
            try:
                self.changed.wait_for(lambda: not self.input_busy and (allowed() or not wait))
            finally:
                self.inputs_waiting -= 1
            if not allowed():
                self.changed.notify_all()  # it no longer waits: the next image may start (_after_inputs)
                raise NotReady("the input image is checked when the image being made is done")
            self.input_busy = True
        kept = 0
        try:
            yield
            kept = keeps
        finally:
            trim_heap()  # what was freed leaves the process before the next is let in
            with self.changed:
                self.input_busy = False
                if self.current is not None and self.current.room is not None:
                    self.current.room -= kept
                self.changed.notify_all()

    def _after_inputs(self):
        """Wait, holding ``changed``, until no input image is being read or waits to be: an
        image is planned from the RAM the process holds, which must not grow meanwhile."""
        self.changed.wait_for(lambda: not self.input_busy and not self.inputs_waiting)

    def _inputs_held(self):
        """RAM of the input images: the last few, and those of the jobs not run yet."""
        with self.changed:
            held = {job.source for job in (self.current, *self.queue) if job is not None and job.source is not None}
        with self.images_lock:
            held.update(self.images.values())
        return sum(source.nbytes for source in held)

    def add_image(self, source, key=None):
        """Keep an input image, in memory only: ``source`` is a binary file, or {file: a
        result's name}. ``key``: the file's SHA-256, when known. Returns its id and the size
        proposed for the result."""
        if isinstance(source, dict):
            if not isinstance(source.get("file"), str) or not NAME.match(source["file"]):
                raise ValueError("not the name of a result")
            with open(self.out / source["file"], "rb") as file:
                return self.add_image(file)
        key = key or hashlib.file_digest(source, "sha256").hexdigest()
        with self.images_lock:
            entry = self.images.get(key)

        def keep(entry):
            with self.images_lock:
                entry = self.images.setdefault(key, entry)
                self.images.move_to_end(key)
                while len(self.images) > IMAGES_KEPT:
                    self.images.popitem(last=False)
            return entry

        if entry is not None:
            keep(entry)
        else:  # its small copy made and itself among those held (_inputs_held) before the gate frees
            entry = img2img.open_image(source, self.input_memory, lambda pixels: keep(InputImage(pixels)))
        width, height = img2img.fit_size(*entry.pixels.size)
        return {"image": key, "width": width, "height": height}

    def receive_image(self, stream, length):
        """``add_image`` of a request's body, through a temporary file: none of it stays in RAM."""
        if not 0 < length <= MAX_FILE:
            raise ValueError(f"the image's file must be of {MAX_FILE >> 20} MB at most, and not empty")
        digest = hashlib.sha256()
        with tempfile.TemporaryFile() as file:
            while length:
                part = stream.read(min(length, 2**20))
                if not part:
                    raise ValueError("the image did not arrive whole")
                digest.update(part)
                file.write(part)
                length -= len(part)
            return self.add_image(file, digest.hexdigest())

    def image(self, key):
        with self.images_lock:
            if key not in self.images:
                raise ValueError("the input image is no longer on the server: choose it again")
            self.images.move_to_end(key)
            return self.images[key]

    def request(self, data):
        """``(request, source)`` of the page's JSON. ``image`` is the id ``add_image`` gave:
        the request is then without pixels (``Request.image_sha256``; "" when they were not
        made at this size yet), and ``source`` is the ``InputImage`` to make them from, when
        it runs (``_run``). ``made_from`` ([SHA-256, width, height]: what an earlier result
        started from, as its PNG says) refuses any other input image, or none."""
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        data = dict(data)
        key, made_from = data.pop("image", None), data.pop("made_from", None)
        request = Request.from_dict(data)
        source = None if key is None else self.image(key)
        if made_from is not None:
            self._check_source(source, *made_from)
        if source is None:
            return request, None
        digest = source.digests.get((request.width, request.height), "")
        return replace(request, image_sha256=digest).check(), source

    def _check_source(self, source, digest, width, height):
        if source is None:
            raise OtherSource("these settings are of a result that started from an image: choose that image too")
        replace(Request("a size to check"), width=width, height=height).check()
        if (width, height) not in source.digests:
            # the image at that size, and 6 bytes a pixel to hash it (two copies of the RGB)
            need = img2img.fit_bytes(source.pixels.size, width, height) + 6 * width * height
            with self.input_memory(need, wait=False):
                source.at(width, height)
        if source.digests[width, height] != digest:
            raise OtherSource("these settings are of a result that started from another image: choose that one")

    # ---- planning -------------------------------------------------------------------

    def plan(self, data):
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        data = dict(data)
        prompt = data.get("prompt")
        if prompt is None or isinstance(prompt, str) and not prompt.strip():
            data["prompt"] = PLAN_PLACEHOLDER
        request, _ = self.request(data)
        if self.engine is None:
            return {"ok": False, "reason": "the models are not installed yet, or this computer is not measured",
                    "needs": {"models": request.mode}, "minimum": {}}
        try:
            answer = summarize(self.engine.plan(request))
        except budget.Infeasible as error:
            answer = refusal(error)
        answer["minimum"] = self.minimum(request)
        return answer

    def minimum(self, request):
        """The least VRAM (with RAM to spare) and the least RAM (with the VRAM asked
        for, or the whole device when that does not fit) for this request: the least
        that any profile asks for, so that the RAM found fits with the VRAM asked for."""
        engine = self.engine
        if hasattr(engine, "mode_ready") and not engine.mode_ready(request.mode):
            return {}
        device = engine.machine.device_total / 2**30
        least = {}
        for key, probes in (("vram", [dict(vram_gib=0.1, ram_gib=1024.0)]),
                            ("ram", [dict(ram_gib=0.1), dict(ram_gib=0.1, vram_gib=device)])):
            for probe in probes:
                trial = replace(request, **probe)
                try:
                    # The real plan's inventories and constraints (ConvRot among them),
                    # only without the check of the VRAM free now.
                    engine.plan_budgets([trial])
                except budget.Infeasible as error:
                    needs = [e.needs[f"{key}_GiB"] for e in getattr(error, "refusals", [error])
                             if f"{key}_GiB" in e.needs]
                    if needs:
                        least[key] = min(needs)
                        break

        return least

    # ---- jobs -----------------------------------------------------------------------

    def submit(self, data):
        request, source = self.request(data)
        if self.engine is None:
            raise NotReady("install the models first (Models)")
        job = Job(request, source)
        with self.changed:
            self.queue.append(job)
            self.changed.notify_all()
        self.notify()
        return job.id

    def cancel(self, job_id):
        with self.changed:
            if self.current is not None and self.current.id == job_id:
                self.current.cancel = True
                return True
            for job in self.queue:
                if job.id == job_id:
                    self.queue.remove(job)
                    job.end("cancelled")
                    self.recent.appendleft(job)
                    break
            else:
                return False
        self.notify()
        return True

    def _work(self):
        while True:
            with self.changed:
                while not self.queue:
                    self.changed.wait()
            with self.gpu_lock:  # not beside a conversion, the Triton test or the measure
                with self.changed:
                    self._after_inputs()
                    if not self.queue:  # cancelled while waiting
                        continue
                    job = self.current = self.queue.popleft()
                job.status, job.started = "running", time.monotonic()
                self.notify()
                try:
                    self._run(job)
                except BaseException as error:  # the worker outlives any job
                    traceback.print_exc()
                    job.status, job.error = "failed", f"{type(error).__name__}: {error}"
                job.finished = time.monotonic()
                job.end(job.status)
                with self.changed:
                    self.current = None
                    self.recent.appendleft(job)
            self.notify()

    def _run(self, job):
        def progress(event):
            job.phase = event["phase"]
            if event["phase"] == "plan":
                plan = event["plan"]
                job.plan = summarize(plan)
                # The input images held are in the plan, unless they are little (engine.HELD_SLACK).
                inputs = 0 if plan["memory"].get("held_MiB") else self._inputs_held()
                job.room = (int(plan["request"]["ram_GiB"] * 2**30) - plan["memory"]["ram_peak_MiB"] * 2**20
                            - own_ram(job.request) - inputs)
            elif event["phase"] == "step":
                job.step = event["step"]
            elif event["phase"] == "retry":  # ConvRot failed: the image starts over without it
                job.step = 0
                with self.changed:  # planned again
                    job.room = None
                    self.changed.wait_for(lambda: not self.input_busy)
            self.notify()

        try:
            if self.warming():  # generate waits for the warm-up's end
                progress({"phase": "warming"})
            request = job.request
            if job.source is not None:  # its pixels, before its plan: the plan counts the RAM they take
                request = replace(request, image=job.source.at(request.width, request.height)).check()
                job.request = request.released()
            result = self.engine.generate(request, progress, cancel=lambda: job.cancel)
            path = result.save(self.out)
        except budget.Infeasible as error:
            job.status, job.error = "refused", error.reason
            return
        except Cancelled:
            job.status = "cancelled"
            return
        except Exception as error:
            traceback.print_exc()
            job.status, job.error = "failed", f"{type(error).__name__}: {error}"
            return
        job.status = "done"
        job.result = {"file": path.name, "metadata": public_metadata(result.metadata())}

    def history(self, limit=200):
        items = []
        for path in sorted(self.out.glob("*.png"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]:
            try:
                metadata = public_metadata(read_metadata(path))
            except Exception:
                metadata = None
            items.append({"file": path.name, "metadata": metadata})
        return items

    def thumbnail(self, path):
        cache = self.out / ".thumbs" / (path.stem + ".jpg")
        if not cache.exists() or cache.stat().st_mtime < path.stat().st_mtime:
            from PIL import Image
            cache.parent.mkdir(exist_ok=True)
            with Image.open(path) as image:
                image = image.convert("RGB")
                image.thumbnail((320, 320))
                image.save(cache, quality=85)
        return cache.read_bytes()


class Handler(BaseHTTPRequestHandler):
    app = None
    hosts = ()
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):  # quiet: the page polls nothing, but SSE reconnects
        pass

    def _allowed(self):
        host = (self.headers.get("Host") or "").lower()
        if self.hosts and host not in self.hosts:
            self._send(HTTPStatus.FORBIDDEN, {"error": "unknown host"})
            return False
        return True

    def _send(self, status, body, content_type="application/json", headers=None):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def _json(self):
        if not (self.headers.get("Content-Type") or "").startswith("application/json"):
            raise ValueError("expected application/json")
        length = self._length()
        if not 0 <= length <= MAX_JSON:
            raise ValueError(f"the request's body must be of {MAX_JSON >> 20} MB at most")
        return json.loads(self.rfile.read(length) or b"{}")

    def _length(self):
        return int(self.headers.get("Content-Length") or 0)

    def do_GET(self):
        if not self._allowed():
            return
        try:
            self._get()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            raise  # the page went away (Server.handle_error)
        except Exception as error:  # a bug or a race with the disk: answer it rather than drop the connection
            self._send(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(error).__name__}: {error}"})

    def _get(self):
        url = urlparse(self.path)
        app = self.app
        if url.path == "/":
            self._send(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif url.path == "/api/info":
            self._send(HTTPStatus.OK, app.info())
        elif url.path == "/api/defaults":
            if app.engine is not None:
                app.defaults = app.engine.defaults()
            self._send(HTTPStatus.OK, app.defaults)
        elif url.path == "/api/models":
            try:
                self._send(HTTPStatus.OK, app.models())
            except NotReady as error:
                self._send(HTTPStatus.CONFLICT, {"error": str(error)})
        elif url.path == "/api/history":
            self._send(HTTPStatus.OK, app.history())
        elif url.path == "/api/events":
            self._events()
        elif url.path.startswith("/api/image/"):  # a small JPEG of an input image
            try:
                small = app.image(url.path.removeprefix("/api/image/")).small
            except ValueError as error:
                self._send(HTTPStatus.NOT_FOUND, {"error": str(error)})
                return
            self._send(HTTPStatus.OK, small, "image/jpeg")
        elif url.path.startswith("/outputs/"):
            name = url.path.removeprefix("/outputs/")
            path = app.out / name
            if not NAME.match(name) or not path.is_file():
                self._send(HTTPStatus.NOT_FOUND, {"error": "not found"})
            elif parse_qs(url.query).get("thumb"):
                self._send(HTTPStatus.OK, app.thumbnail(path), "image/jpeg")
            else:
                self._send(HTTPStatus.OK, path.read_bytes(), "image/png")
        else:
            self._send(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self):
        if not self._allowed():
            return
        app = self.app
        try:
            if self.path == "/api/image" and self.headers.get("Content-Type") == "application/octet-stream":
                self._send(HTTPStatus.OK, app.receive_image(self.rfile, self._length()))
                return
            data = self._json()
            if self.path == "/api/plan":
                self._send(HTTPStatus.OK, app.plan(data))
            elif self.path == "/api/generate":
                self._send(HTTPStatus.OK, {"job": app.submit(data)})
            elif self.path == "/api/image":
                self._send(HTTPStatus.OK, app.add_image(data))
            elif self.path == "/api/cancel":
                self._send(HTTPStatus.OK, {"cancelled": app.cancel(int(data["job"]))})
            elif self.path.startswith("/api/models/"):
                if not self.hosts:  # listening beyond this computer: downloads, pip and the GPU stay local
                    self._send(HTTPStatus.FORBIDDEN, {"error": "the models are installed only from this computer: "
                                                               "start the server on 127.0.0.1"})
                    return
                self._send(HTTPStatus.OK, app.models_post(self.path, data))
            else:
                self._send(HTTPStatus.NOT_FOUND, {"error": "not found"})
        except NotReady as error:
            self._send(HTTPStatus.CONFLICT, {"error": str(error)})
        except (ValueError, KeyError, TypeError, OverflowError) as error:
            self.close_connection = True  # a body refused for its size is still on the way
            self._send(HTTPStatus.BAD_REQUEST, {"error": str(error), "other_source": isinstance(error, OtherSource)})
        except Exception as error:  # a bug: answer it rather than drop the connection
            self._send(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(error).__name__}: {error}"})

    def _events(self):
        app = self.app
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        seen = -1
        try:
            while True:
                with app.changed:
                    if app.version == seen:
                        app.changed.wait(timeout=15)
                    version = app.version
                if version == seen:
                    self.wfile.write(b": keep-alive\n\n")
                else:
                    seen = version
                    self.wfile.write(f"data: {json.dumps(app.state())}\n\n".encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return


class Server(ThreadingHTTPServer):
    """Holds its port alone. On Windows, SO_REUSEADDR (which the standard library's HTTP
    server sets) lets a second server bind a port the first is listening on, without an
    error: two z-image-consumers would share 7860. There it is not set: the bind of a
    port in use fails. Elsewhere it only lets a restart reuse a port in TIME_WAIT."""
    daemon_threads = True
    allow_reuse_address = os.name != "nt"

    def handle_error(self, request, client_address):
        """A page that closes its connection while an answer is written (a reload, a
        closed tab, a poll cut short) is not an error of the server: without this, each
        one printed a 30-line traceback in the start.bat window (0.2.0's laptop
        acceptance). Anything else is printed as before."""
        if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            return
        super().handle_error(request, client_address)


def start_app(make_engine, out, manager=None, can_build=None):
    """The ``App``, with its engine when the models and the machine profile are there.
    With the model manager, an engine that fails to start (a profile truncated by a
    cancelled measure, a damaged file) does not stop the server: it starts in setup mode
    with the error on the page, from where a measure or a repair can fix it."""
    ready = can_build is None or can_build()
    engine, error = None, None
    if ready:
        try:
            engine = make_engine()
        except (Exception, SystemExit) as failure:
            if manager is None:  # nothing the page could do about it
                raise
            error = f"{type(failure).__name__}: {failure}"
            print(f"z-image-consumer: starting without the engine: {error}", flush=True)
    app = App(engine, out, manager=manager, make_engine=make_engine, can_build=can_build)
    app.engine_error = error
    return app


def serve(make_engine, host="127.0.0.1", port=7860, out="outputs", open_browser=False, manager=None,
          can_build=None):
    """The web UI. ``make_engine`` builds the engine, once the port is held: a busy port
    is said before any CUDA work. With ``manager`` (downloads.Manager) the page also
    installs the models; when ``can_build()`` is false (no models or no machine profile
    yet) the server starts without an engine and builds it after the downloads."""
    local = host in ("127.0.0.1", "localhost", "::1")
    Handler.hosts = {f"{name}:{port}" for name in ("127.0.0.1", "localhost", "[::1]")} if local else ()
    try:
        server = Server((host, port), Handler)
    except OSError as error:
        raise SystemExit(f"cannot listen on {host}:{port}: {error}\n"
                         f"Another program may be using port {port} (another z-image-consumer, or a web UI "
                         f"such as AUTOMATIC1111, Forge or ComfyUI). Start on another port: --port {port + 1} "
                         f"(start.bat --port {port + 1}).") from None
    try:
        app = start_app(make_engine, out, manager, can_build)
    except BaseException:
        server.server_close()
        raise
    Handler.app = app
    url = f"http://{'127.0.0.1' if local else host}:{port}/"
    print(f"z-image-consumer: {url}  (outputs in {app.out.resolve()}; Ctrl+C to stop)", flush=True)
    if open_browser:
        webbrowser.open(url)
    stopping = threading.Lock()

    def stop():
        # The models' task stopped, every process it started with it, and waited for: a
        # compile left running kept the GPU and wrote the shared cache after the server
        # exited (0.2.0's external reviews 5 and 6). Once, from whichever exit comes first.
        if manager is None or not stopping.acquire(blocking=False):
            return
        if manager.current is not None:
            with contextlib.suppress(OSError):  # its terminal closed (SIGHUP): no word, the stop all the same
                print("z-image-consumer: stopping the models' task", flush=True)
        manager.shutdown()

    # Every way out leads to stop(): the end of serve_forever, an error, Ctrl+C, SIGTERM
    # and SIGHUP (POSIX), the console window closed (Windows): downloads.stopped_on_exit.
    from .downloads import stopped_on_exit
    with stopped_on_exit(stop):
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
