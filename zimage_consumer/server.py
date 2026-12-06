"""The local web UI: a page and a small JSON API over ``Engine``, standard library only.

Images run one at a time on a worker thread, in the order they were asked for.
The page follows them through ``/api/events`` (server-sent events: the whole
state, sent again at every change). Plans are answered at once, from any thread,
so the time estimate follows the sliders.

The server listens on 127.0.0.1 by default. Requests must name this host
(against DNS rebinding) and POSTs must carry JSON (a cross-site form cannot), so
other web pages cannot start images.

    GET  /                  the page
    GET  /api/info          machine, defaults, sizes
    GET  /api/defaults      the budgets free now (VRAM others do not use, RAM available)
    POST /api/plan          {prompt, width, height, vram_gib, ram_gib, mode} -> plan or refusal
    POST /api/generate      same body plus seed -> {job}
    POST /api/cancel        {job} -> cancels it, running or queued
    GET  /api/events        server-sent events with the state
    GET  /api/history       the PNGs of the output directory, newest first, with their metadata
    GET  /outputs/NAME      a PNG; /outputs/NAME?thumb=1 a small JPEG of it
"""

from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import itertools
import json
from pathlib import Path
import re
import threading
import time
import traceback
from urllib.parse import parse_qs, urlparse
import os
import webbrowser

from . import budget
from .engine import STEPS, Cancelled, Request, read_metadata

PAGE = Path(__file__).with_name("ui") / "index.html"
PLAN_PLACEHOLDER = "a photograph"  # planning before a prompt is typed: a short prompt's tokens
SIZES = [  # (label, width, height)
    ("512²", 512, 512), ("768²", 768, 768), ("1024²", 1024, 1024), ("1536²", 1536, 1536), ("2048²", 2048, 2048),
    ("3:4", 896, 1184), ("4:3", 1184, 896), ("2:3", 832, 1248), ("3:2", 1248, 832),
    ("9:16", 720, 1280), ("16:9", 1280, 720),
]
NAME = re.compile(r"^[\w.-]+\.png$")


def summarize(plan):
    """What the page shows of a plan."""
    s, m, l = plan["seconds"], plan["memory"], plan["layout"]
    return {
        "ok": True, "total": s["total"], "range": s["total_range"],
        "seconds": {"load": s.get("rebuild", 0.0), "encode": s["encode"], "transformer_load": s["load"],
                    "denoise": s["denoise"], "decode": s["decode"], "step": s["step"]},
        "profile": plan["profile"], "exact": plan["exact"], "bound": plan["bound"],
        "memory": {"vram_peak_gib": round(m["vram_peak_MiB"] / 1024, 2),
                   "ram_peak_gib": round(m["ram_peak_MiB"] / 1024, 2),
                   "ram_cache_gib": round(l["ram_cache_MiB"] / 1024, 2),
                   "decode_host_gib": round(m["decode_host_MiB"] / 1024, 2)},
        "layout": {"resident_blocks": l["resident_blocks"], "slots": l["slots"], "tokens": l["tokens"],
                   "cached_dit_blocks": l["cached_dit_blocks"], "cached_text_layers": l["cached_text_layers"]},
        "alternatives": plan.get("alternatives", []),
        "text": budget.format_plan(plan),
    }


HEX64 = re.compile(r"^[0-9a-f]{64}$")
WEIGHTS = ("bf16", "lossless", "fp8")  # a profile's weights (budget.profile_of)


def request_view(request):
    """A request as the page gets it: the seed as a decimal string (exact past 2^53)."""
    return {**vars(request), "seed": str(request.seed)}


def public_metadata(raw):
    """The metadata of a PNG as the page may show it, or None.

    A PNG in the output directory may come from anywhere, so its text chunk is read
    against a fixed schema: known keys, checked types and values, numbers as numbers,
    the seed as a decimal string. Nothing else reaches the page."""
    try:
        r, profile, seconds = raw["request"], raw["profile"], raw["seconds"]
        request = Request.from_dict({k: r[k] for k in ("prompt", "width", "height", "seed", "vram_gib", "ram_gib",
                                                       "mode")})
        clean_profile = {"dit": profile["dit"], "text": profile["text"], "decode": profile["decode"]}
        if clean_profile["dit"] not in WEIGHTS or clean_profile["text"] not in WEIGHTS                 or clean_profile["decode"] not in ("exact", "tiles"):
            return None
        sha = raw["pixels_sha256"]
        if not isinstance(sha, str) or not HEX64.match(sha) or not isinstance(raw["exact"], bool):
            return None
        total, predicted = float(seconds["total"]), float(raw["predicted_seconds"])
        created = raw.get("created", "")
        return {"request": request_view(request), "profile": clean_profile, "exact": raw["exact"],
                "pixels_sha256": sha, "seconds": {"total": total}, "predicted_seconds": predicted,
                "created": created if isinstance(created, str) else ""}
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


def refusal(error):
    return {"ok": False, "reason": error.reason, "needs": error.needs}


class Job:
    ids = itertools.count(1)

    def __init__(self, request):
        self.id = next(self.ids)
        self.request = request
        self.status = "queued"  # running, done, failed, cancelled, refused
        self.phase = None
        self.step = 0
        self.plan = None
        self.started = self.finished = None
        self.result = None  # {file, metadata} when done
        self.error = None
        self.cancel = False

    def state(self):
        return {"id": self.id, "status": self.status, "phase": self.phase, "step": self.step, "steps": STEPS,
                "request": request_view(self.request), "plan": self.plan, "result": self.result, "error": self.error,
                "elapsed": round((self.finished or time.monotonic()) - self.started, 2) if self.started else None}


class App:
    def __init__(self, engine, out):
        self.engine = engine
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.queue = deque()
        self.current = None
        self.recent = deque(maxlen=20)  # finished jobs
        self.version = 0
        self.changed = threading.Condition()
        self.ready = False  # the planner has run once
        self.defaults = engine.defaults()
        threading.Thread(target=self._warm, daemon=True).start()
        threading.Thread(target=self._work, daemon=True).start()

    # ---- state ----------------------------------------------------------------------

    def notify(self):
        with self.changed:
            self.version += 1
            self.changed.notify_all()

    def state(self):
        return {"version": self.version, "ready": self.ready,
                "current": self.current.state() if self.current else None,
                "queue": [job.state() for job in self.queue],
                "recent": [job.state() for job in self.recent]}

    def info(self):
        import torch
        engine = self.engine
        self.defaults = engine.defaults()  # what is free now, not at start
        return {"device": torch.cuda.get_device_name(0), "machine": engine.machine.name,
                "defaults": self.defaults, "fp8_available": engine.fp8 is not None,
                "lossless_available": engine.lossless is not None,
                "sizes": [{"label": label, "width": w, "height": h} for label, w, h in SIZES],
                "steps": STEPS, "out": str(self.out.resolve())}

    def _warm(self):
        self.engine.warm()
        self.ready = True
        self.notify()

    # ---- planning -------------------------------------------------------------------

    def plan(self, data):
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        data = dict(data)
        prompt = data.get("prompt")
        if prompt is None or isinstance(prompt, str) and not prompt.strip():
            data["prompt"] = PLAN_PLACEHOLDER
        request = Request.from_dict(data)
        try:
            answer = summarize(self.engine.plan(request))
        except budget.Infeasible as error:
            answer = refusal(error)
        answer["minimum"] = self.minimum(request)
        return answer

    def minimum(self, request):
        """The least VRAM (with RAM to spare) and the least RAM (with the VRAM asked
        for, or the whole device when that does not fit) for this request."""
        engine = self.engine
        device = engine.machine.device_total / 2**30
        least = {}
        for key, probes in (("vram", [dict(vram_gib=0.1, ram_gib=1024.0)]),
                            ("ram", [dict(ram_gib=0.1), dict(ram_gib=0.1, vram_gib=device)])):
            for probe in probes:
                trial = Request(**{**vars(request), **probe})
                try:
                    budget.plan(engine.inventory, engine.machine, trial.width, trial.height, trial.vram_gib,
                                trial.ram_gib, mode=trial.mode, caption_tokens=engine.caption_tokens(trial.prompt),
                                fp8=engine.fp8 if trial.mode == "performance" else None,
                                prompt_cache_entries=engine.prompt_cache[0], lossless=engine.lossless)
                except budget.Infeasible as error:
                    if f"{key}_GiB" in error.needs:
                        least[key] = error.needs[f"{key}_GiB"]
                        break

        return least

    # ---- jobs -----------------------------------------------------------------------

    def submit(self, data):
        request = Request.from_dict(data)
        job = Job(request)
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
                    job.status = "cancelled"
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
                job = self.current = self.queue.popleft()
            job.status, job.started = "running", time.monotonic()
            self.notify()
            try:
                self._run(job)
            except BaseException as error:  # the worker outlives any job
                traceback.print_exc()
                job.status, job.error = "failed", f"{type(error).__name__}: {error}"
            job.finished = time.monotonic()
            with self.changed:
                self.current = None
                self.recent.appendleft(job)
            self.notify()

    def _run(self, job):
        def progress(event):
            job.phase = event["phase"]
            if event["phase"] == "plan":
                job.plan = summarize(event["plan"])
            elif event["phase"] == "step":
                job.step = event["step"]
            self.notify()

        try:
            result = self.engine.generate(job.request, progress, cancel=lambda: job.cancel)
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
        length = int(self.headers.get("Content-Length") or 0)
        if length < 0:
            raise ValueError("negative Content-Length")
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self):
        if not self._allowed():
            return
        url = urlparse(self.path)
        app = self.app
        if url.path == "/":
            self._send(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif url.path == "/api/info":
            self._send(HTTPStatus.OK, app.info())
        elif url.path == "/api/defaults":
            app.defaults = app.engine.defaults()
            self._send(HTTPStatus.OK, app.defaults)
        elif url.path == "/api/history":
            self._send(HTTPStatus.OK, app.history())
        elif url.path == "/api/events":
            self._events()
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
            data = self._json()
            if self.path == "/api/plan":
                self._send(HTTPStatus.OK, app.plan(data))
            elif self.path == "/api/generate":
                self._send(HTTPStatus.OK, {"job": app.submit(data)})
            elif self.path == "/api/cancel":
                self._send(HTTPStatus.OK, {"cancelled": app.cancel(int(data["job"]))})
            else:
                self._send(HTTPStatus.NOT_FOUND, {"error": "not found"})
        except (ValueError, KeyError, TypeError, OverflowError) as error:
            self._send(HTTPStatus.BAD_REQUEST, {"error": str(error)})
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


def serve(make_engine, host="127.0.0.1", port=7860, out="outputs", open_browser=False):
    """The web UI. ``make_engine`` builds the engine, once the port is held: a busy port
    is said before any CUDA work."""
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
        app = App(make_engine(), out)
    except BaseException:
        server.server_close()
        raise
    Handler.app = app
    url = f"http://{'127.0.0.1' if local else host}:{port}/"
    print(f"z-image-consumer: {url}  (outputs in {app.out.resolve()}; Ctrl+C to stop)", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
