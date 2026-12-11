"""The web UI's screenshots in the docs, from the planner-only preview (``tools/ui_preview.py``).

    python tools/ui_screenshots.py --outputs DIR [--browser PATH]

Starts the preview with the laptop's numbers (RTX 3060 Laptop 6 GB with 5.7 GiB free, 16 GB
of RAM with 8.5 GiB available, its calibrated profile from ``tests/data``) on a free port,
and takes with a headless Chrome or Edge:

- ``docs/images/ui-page.png``: the page at 1280×720 (1920×1080 at 150%, less the browser's
  bars), Advanced settings closed;
- ``docs/images/ui-advanced.png``: the request panel with Advanced settings open, in the
  performance mode.

``--outputs`` is a directory of the web UI's PNGs for the history strip (the README's gallery
images). The page shows the profile's name (``laptop``) and the GPU's model only: no
computer, user or GPU UUID.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ui_preview  # noqa: E402
from zimage_consumer import server  # noqa: E402

OUT = ROOT / "docs" / "images"
PROMPT = ("A misty pine forest with a wooden cabin by a still lake at dawn, reflections on the water, "
          "watercolor illustration, muted greens and blues")
BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            "google-chrome", "chromium", "chromium-browser", "microsoft-edge"]


def browser(given):
    for candidate in [given] if given else BROWSERS:
        found = shutil.which(candidate) or (candidate if Path(candidate).is_file() else None)
        if found:
            return found
    sys.exit("no Chrome or Edge found: --browser PATH")


def shoot(exe, url, path, width, height):
    with tempfile.TemporaryDirectory(prefix="zic-shot-") as profile:
        subprocess.run([exe, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
                        f"--user-data-dir={profile}", "--force-device-scale-factor=1",
                        f"--window-size={width},{height}", "--virtual-time-budget=15000",
                        f"--screenshot={path}", url], check=True, capture_output=True, timeout=120)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs", type=Path, required=True, help="the web UI's PNGs, for the history strip")
    parser.add_argument("--browser", help="Chrome or Edge")
    args = parser.parse_args()
    exe = browser(args.browser)
    engine = ui_preview.preview_engine(vram_free_gib=5.7, ram_available_gib=8.5, ram_total_gib=15.7)
    ui_preview.PreviewApp.device = "NVIDIA GeForce RTX 3060 Laptop GPU"
    httpd = server.Server(("127.0.0.1", 0), ui_preview.PreviewHandler)
    port = httpd.server_address[1]
    ui_preview.PreviewHandler.hosts = {f"127.0.0.1:{port}"}
    ui_preview.PreviewHandler.events = False
    ui_preview.PreviewHandler.app = ui_preview.PreviewApp(engine, args.outputs)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        base = {"prompt": PROMPT, "width": 1024, "height": 1024, "seed": "42", "newSeed": False, "preset": "balanced"}

        def url(settings, advanced):
            return (f"http://127.0.0.1:{port}/preview/state?advanced={int(advanced)}"
                    f"&settings={quote(json.dumps(settings))}")

        OUT.mkdir(parents=True, exist_ok=True)
        shoot(exe, url({**base, "mode": "exact"}, False), OUT / "ui-page.png", 1280, 720)
        from PIL import Image
        with tempfile.TemporaryDirectory() as work:
            tall = Path(work) / "tall.png"
            shoot(exe, url({**base, "mode": "performance"}, True), tall, 1280, 1640)
            with Image.open(tall) as image:
                image.crop((0, 0, 410, image.height)).save(OUT / "ui-advanced.png", optimize=True)
        for name in ("ui-page.png", "ui-advanced.png"):
            print(f"docs/images/{name}")
    finally:
        httpd.shutdown()
        httpd.server_close()
        shutil.rmtree(engine.root, True)


if __name__ == "__main__":
    main()
