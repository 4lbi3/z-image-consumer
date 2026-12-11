"""Laptop: start the server, watch its state (ready, warming), then ask for images in turn.

    python server_check.py REPO SNAPSHOT PROFILE OUTDIR OUT.jsonl [--port 7861] [--during]

One JSON line per event: the server's start, ready, warming on/off (seconds since
the server was started), then one line per image (its seconds, memory, pixels). With
--during the first image is asked for as soon as the page shows the warm-up.
No prompt text, path or host name is written: the items are named by their corpus ids.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.request

ITEMS = (("cat-1024-s42", "cat"), ("hanfu-1024-s42", "hanfu"), ("portrait-1024-s42", "portrait"),
         ("landscape-1024-s42", "landscape"))


def main():
    parser = argparse.ArgumentParser()
    for name in ("repo", "snapshot", "profile", "outdir", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--during", action="store_true")
    parser.add_argument("--images", type=int, default=4)
    parser.add_argument("--vram", type=float, default=4.0)
    parser.add_argument("--ram", type=float, default=6.0)
    args = parser.parse_args()
    corpus = json.loads((args.repo / "benchmarks" / "corpus.json").read_text(encoding="utf-8"))
    base = f"http://127.0.0.1:{args.port}"
    out = open(args.out, "a", encoding="utf-8")

    def write(record):
        out.write(json.dumps(record) + "\n")
        out.flush()
        print(json.dumps(record), flush=True)

    started = time.monotonic()
    server = subprocess.Popen([sys.executable, "-m", "zimage_consumer", "serve", "--snapshot", str(args.snapshot),
                               "--machine", str(args.profile), "--out", str(args.outdir), "--port", str(args.port)],
                              cwd=args.repo, stdout=subprocess.DEVNULL, stderr=open(args.out.with_suffix(".server.log"), "w"))
    write({"event": "server started", "mode": "during" if args.during else "after"})
    states = []
    seen = {"ready": False, "warming": False, "warming_seen": False}
    changed = threading.Condition()

    def events():
        while True:
            try:
                with urllib.request.urlopen(base + "/api/events", timeout=60) as stream:
                    for raw in stream:
                        line = raw.decode().strip()
                        if not line.startswith("data: "):
                            continue
                        state = json.loads(line[6:])
                        with changed:
                            t = round(time.monotonic() - started, 2)
                            if state["ready"] != seen["ready"]:
                                write({"event": "ready" if state["ready"] else "not ready", "t": t})
                            if state.get("warming") != seen["warming"]:
                                write({"event": "warming" if state.get("warming") else "warming over", "t": t})
                                seen["warming_seen"] |= bool(state.get("warming"))
                            seen["ready"], seen["warming"] = state["ready"], bool(state.get("warming"))
                            states.append(state)
                            changed.notify_all()
            except Exception:
                if server.poll() is not None:
                    return
                time.sleep(0.2)

    threading.Thread(target=events, daemon=True).start()
    try:
        with changed:
            if args.during:
                changed.wait_for(lambda: seen["warming"], timeout=900)
            else:
                # ready, and the warm-up over (or never started within 30 s of ready)
                changed.wait_for(lambda: seen["ready"], timeout=900)
                changed.wait_for(lambda: seen["warming_seen"] and not seen["warming"], timeout=20)
        info = json.loads(urllib.request.urlopen(base + "/api/info", timeout=30).read())
        write({"event": "info", "modes": info.get("modes")})
        for item_id, name in ITEMS[:args.images]:
            width, height = corpus["resolutions"]["1024"]
            body = json.dumps({"prompt": corpus["prompts"][name], "width": width, "height": height, "seed": 42,
                               "vram_gib": args.vram, "ram_gib": args.ram, "mode": "performance"}).encode()
            asked = time.monotonic()
            request = urllib.request.Request(base + "/api/generate", body, {"Content-Type": "application/json"})
            job = json.loads(urllib.request.urlopen(request, timeout=30).read())["job"]
            with changed:
                changed.wait_for(lambda: any(j["id"] == job and j["status"] in ("done", "failed", "cancelled")
                                             for s in states[-1:] for j in s["recent"]), timeout=1800)
                final = next(j for j in states[-1]["recent"] if j["id"] == job)
            metadata = {}
            if final.get("result"):  # the PNG's own record (the page's copy has no memory)
                from PIL import Image
                with Image.open(args.outdir / final["result"]["file"]) as image:
                    metadata = json.loads(image.text["z-image-consumer"])
            plan = final.get("plan") or {}
            write({"event": "image", "item": item_id, "status": final["status"], "error": final.get("error"),
                   "asked_t": round(asked - started, 2), "wall_s": round(time.monotonic() - asked, 2),
                   "elapsed_s": final.get("elapsed"),
                   "planned_s": plan.get("total"),
                   "planned_compile_s": plan.get("compile", 0.0),
                   "profile": plan.get("profile"), "seconds": metadata.get("seconds"),
                   "memory": metadata.get("memory"), "pixels_sha256": metadata.get("pixels_sha256")})
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
        out.close()


if __name__ == "__main__":
    main()
