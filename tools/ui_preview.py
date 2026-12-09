"""The web UI with the planner only: no GPU, no weights, no model manager.

    python tools/ui_preview.py [--port 7861] [--out DIR] [--vram-free 5.4] [--ram-available 8] [--ram-total 16]
                               [--delay SECONDS]

Serves ``zimage_consumer/ui/index.html`` over the real ``server.Handler`` and ``App``, with an
``Engine`` that plans from the synthetic inventories of the tests (``tests/data``: the
weights' sizes of bf16, DF11, FP8 and ConvRot) and the laptop's calibrated profile. It never
imports CUDA: the VRAM the GPU has free and the RAM available are given (``--vram-free``,
``--ram-available``; the RAM defaults to what this computer has available now). Generate is
refused ("planner preview"). ``--out`` points the history strip at a directory of PNGs.
``GET /preview/state?settings=JSON&advanced=1`` opens the page with these saved settings and
Advanced settings open (``PreviewHandler``): ``tools/ui_screenshots.py`` takes the docs'
screenshots through it. ``--delay`` holds every answer of ``/api/plan`` and ``/api/defaults``
that long, to watch the page wait for a late plan (Generate disabled, "Planning…").

For looking at the page beside a running server (another port), and for the README's
screenshots: the header and the plan name the profile ``laptop``, never this computer.
"""

import argparse
import json
from collections import OrderedDict
from dataclasses import replace
import math
from pathlib import Path
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from zimage_consumer import budget, server  # noqa: E402
from zimage_consumer.engine import Engine  # noqa: E402
import synthetic  # noqa: E402

GiB = 2**30


def fp8_of(inventory):
    """The inventory with both components marked FP8 (work buffers), as budget.fp8_inventory gives."""
    def mark(items):
        return [replace(item, work_bytes=item.device_bytes, dequant_bytes=item.device_bytes) for item in items]

    return budget.Inventory(mark(inventory.text), mark(inventory.dit), mark(inventory.refiners), inventory.base,
                            inventory.vae, inventory.vae_config)


def preview_engine(vram_free_gib=5.4, ram_available_gib=None, device_total_gib=6.0, machine=None, compiled=False,
                   ram_total_gib=None):
    """An ``Engine`` that plans as the real one with every kind of weights installed, and
    reads no GPU: ``vram_free_gib`` is what the GPU has free for it, ``ram_available_gib``
    the RAM (None: this computer's, now), ``ram_total_gib`` all of it (None: this computer's).
    ``compiled``: ConvRot's graphs are in the cache."""
    engine = Engine.__new__(Engine)
    root = Path(tempfile.mkdtemp(prefix="zic-preview-"))
    engine.root = root
    engine.snapshot = root / "Z-Image-Turbo"
    engine.fp8_dir, engine.lossless_dir, engine.convrot_dir = (root / name for name in ("fp8", "lossless", "convrot"))
    engine.compile_dir = root / ".zic-compile"
    engine.lossless_wanted = True
    engine.machine_path = Path(machine) if machine else synthetic.DATA / "laptop-machine.json"
    engine.machine = budget.Machine.load(engine.machine_path)
    engine.inventory = synthetic.inventory()
    engine.fp8 = fp8_of(engine.inventory)
    engine.lossless = synthetic.lossless()
    engine.convrot = synthetic.convrot()
    engine._codec_ok = True  # the DF11 decoder is not compiled here
    engine.allowed = {"dit": {"bf16", "lossless", "fp8", "convrot"}, "text": {"bf16", "fp8"}}
    engine.compiled_keys = set()
    engine.prompt_cache = (16, None)
    engine.runtime = engine.loaded = None
    engine.cached_now = set()
    engine.encoded = OrderedDict()
    engine.lock = threading.Lock()
    engine.busy = False
    # About 4 characters a token, as Qwen's tokenizer gives for English prose.
    engine.caption_tokens = lambda prompt: max(1, math.ceil(len(prompt) / 4))
    # The key the planner looks for (budget.compile_keys): the one dynamic graph, compiled at install.
    engine.compiled_cached = (lambda: {budget.COMPILED_GRAPH}) if compiled else (lambda: set())
    engine.refresh_weights = lambda: None
    engine.vram_others_bytes = lambda: (max(0, round((device_total_gib - vram_free_gib) * GiB)),
                                        round(device_total_gib * GiB))

    def defaults():
        import psutil
        others, total = engine.vram_others_bytes()
        memory = psutil.virtual_memory()
        available = memory.available / GiB if ram_available_gib is None else ram_available_gib
        return {"vram_gib": math.floor((total - others) / GiB * 10 - 2) / 10,
                "ram_gib": max(0.5, math.floor((available - 1.0) * 2) / 2),
                "device_total_gib": round(total / GiB, 2),
                "ram_total_gib": round(memory.total / GiB if ram_total_gib is None else ram_total_gib, 1),
                "ram_available_gib": round(available, 1)}

    engine.defaults = defaults
    if ram_available_gib is not None:  # the admission's RAM room (Engine.ram_room_gib) from the RAM given
        from zimage_consumer.engine import _rss_gib
        engine.ram_room_gib = lambda: math.floor((_rss_gib() + ram_available_gib - budget.RAM_MARGIN / GiB) * 100) / 100
    return engine


class PreviewApp(server.App):
    """``App`` without a GPU: the device is named, images are refused."""

    device = "GPU (planner preview)"
    delay = 0.0  # seconds each plan and each read of the free memory waits (--delay)
    # One plan at a time: the planner's first call imports diffusers lazily, and two at once
    # (the page's first plan and the one after its first event, made concurrent by --delay)
    # raced on it ("cannot import name 'AutoencoderKL'"). The real server has imported it.
    plan_lock = threading.Lock()

    def plan(self, data):
        time.sleep(self.delay)
        with self.plan_lock:
            return super().plan(data)

    def info(self):
        common = {"sizes": [{"label": label, "width": w, "height": h} for label, w, h in server.SIZES],
                  "steps": server.STEPS, "out": str(self.out.resolve()), "models": False, "modes": self.modes()}
        self.defaults = self.engine.defaults()
        return {**common, "setup": False, "device": self.device, "machine": self.engine.machine.name,
                "defaults": self.defaults, "fp8_available": True, "lossless_available": True,
                "convrot_available": True, "preview": True}

    def submit(self, data):
        server.Request.from_dict(data)
        raise server.NotReady("planner preview: no GPU here, images are made by `serve`")


# What an inline script must not hold as such: "</script>" or "<!--" would end or change the
# script element, and U+2028 and U+2029 end a line in older JavaScript.
SCRIPT_ESCAPES = {"<": r"\u003c", ">": r"\u003e", "&": r"\u0026", "\u2028": r"\u2028", "\u2029": r"\u2029"}


def script_literal(text):
    """``text`` as a JavaScript string literal safe inside an HTML ``<script>`` element: the
    caller's settings come from the URL, so they must not close the script and run their own."""
    literal = json.dumps(text)
    for char, escape in SCRIPT_ESCAPES.items():
        literal = literal.replace(char, escape)
    return literal


class PreviewHandler(server.Handler):
    """``server.Handler`` and ``GET /preview/state?settings=JSON&advanced=0|1``: a page that
    puts these in the page's ``localStorage`` (what the page remembers) and opens ``/``, so
    that a headless browser can take a screenshot of a given state. ``events = False``: the
    event stream answers 204, which the page's EventSource does not retry (a headless
    browser's screenshot waits for the page to be idle, which an open stream never is)."""

    events = True

    def _get(self):
        url = server.urlparse(self.path)
        if url.path == "/api/events" and not self.events:
            self.send_response(server.HTTPStatus.NO_CONTENT)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if url.path == "/api/defaults":
            time.sleep(self.app.delay)
        if url.path != "/preview/state":
            return super()._get()
        query = server.parse_qs(url.query)
        settings = json.loads(query.get("settings", ["{}"])[0])
        if not isinstance(settings, dict):
            raise ValueError("settings: a JSON object")
        advanced = "1" if query.get("advanced", ["0"])[0] == "1" else "0"
        page = ("<!DOCTYPE html><script>"
                f"localStorage.setItem('zic.settings', {script_literal(json.dumps(settings))});"
                f"localStorage.setItem('zic.advanced', '{advanced}');location.replace('/');</script>")
        self._send(server.HTTPStatus.OK, page.encode(), "text/html; charset=utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--out", type=Path, help="PNGs for the history strip (default: an empty directory)")
    parser.add_argument("--vram-free", type=float, default=5.4, help="GiB the GPU has free (default 5.4)")
    parser.add_argument("--device-total", type=float, default=6.0, help="GiB on the GPU (default 6.0)")
    parser.add_argument("--ram-available", type=float, help="GiB of RAM available (default: this computer's)")
    parser.add_argument("--ram-total", type=float, help="GiB of RAM in all (default: this computer's)")
    parser.add_argument("--device", default=PreviewApp.device, help="the GPU's name on the page")
    parser.add_argument("--compiled", action="store_true", help="ConvRot's graphs already compiled")
    parser.add_argument("--delay", type=float, default=0.0,
                        help="seconds every /api/plan and /api/defaults answer waits (default 0)")
    args = parser.parse_args(argv)
    engine = preview_engine(args.vram_free, args.ram_available, args.device_total, compiled=args.compiled,
                            ram_total_gib=args.ram_total)
    out = args.out or engine.root / "outputs"
    PreviewApp.device = args.device
    httpd = server.Server(("127.0.0.1", args.port), PreviewHandler)
    PreviewHandler.hosts = {f"{name}:{args.port}" for name in ("127.0.0.1", "localhost", "[::1]")}
    PreviewHandler.app = PreviewApp(engine, out)
    PreviewHandler.app.delay = args.delay
    print(f"planner preview: http://127.0.0.1:{args.port}/  (history from {Path(out).resolve()}; Ctrl+C to stop)",
          flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
