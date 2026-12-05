"""After a recoverable error, the next images in the same process are right: on the GPU.

In one process, with the hanfu-1024-s42 item of the corpus:

1. **A transformer error.** A block raises in the middle of the first step, while the
   loader thread streams the next blocks. The engine must drop the runtime cleanly; then
   two images in a row must have the original's pixels (``--expect-pixels``, the SHA-256 of
   the RGB pixels of the original's run on this GPU).
2. **A write error.** Through the web UI's worker, the first PNG cannot be written (no
   space left); the job fails, no partial file is left, and the next two jobs are done with
   the original's pixels.

Exit status 1 when anything differs. A JSON report goes to ``--report``.

usage: recovery_check.py SNAPSHOT MACHINE.json --expect-pixels SHA256 [--report FILE]
"""

import argparse
import errno
import json
from pathlib import Path
import sys
import tempfile
import time
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


def item():
    from capture import expand_corpus
    spec = json.loads((ROOT / "benchmarks" / "corpus.json").read_text(encoding="utf-8"))
    return next(i for i in expand_corpus(spec) if i["id"] == "hanfu-1024-s42")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("machine", type=Path)
    parser.add_argument("--expect-pixels", required=True)
    parser.add_argument("--vram", type=float, default=5.5)
    parser.add_argument("--ram", type=float, default=9.0)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    import threading
    from diffusers.models.transformers import transformer_z_image
    from PIL import Image
    from zimage_consumer.engine import Engine, Request
    from zimage_consumer.server import App

    corpus = item()
    request = Request(corpus["prompt"], corpus["width"], corpus["height"], corpus["seed"], args.vram, args.ram)
    engine = Engine(args.snapshot, args.machine)
    report = {"item": corpus["id"], "expected_pixels": args.expect_pixels, "steps": []}
    problems = []

    def record(name, **values):
        report["steps"].append({"step": name, **values})
        print(json.dumps({"step": name, **values}), flush=True)

    # 1. A transformer block raises in the middle of the first step.
    original_forward = transformer_z_image.ZImageTransformerBlock.forward
    calls = {"n": 0}

    def failing_forward(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == 12:  # first step, after the refiners and a few layers
            raise RuntimeError("induced transformer error")
        return original_forward(self, *a, **k)

    threads_before = threading.active_count()
    with mock.patch.object(transformer_z_image.ZImageTransformerBlock, "forward", failing_forward):
        try:
            engine.generate(request, lambda event: None)
            problems.append("the induced transformer error did not surface")
        except RuntimeError as error:
            record("transformer error", error=str(error), runtime_dropped=engine.runtime is None,
                   threads_after=threading.active_count(), threads_before=threads_before)
            if engine.runtime is not None:
                problems.append("the runtime was not dropped after the error")
    for attempt in (1, 2):
        started = time.monotonic()
        result = engine.generate(request, lambda event: None)
        same = result.pixels_sha256 == args.expect_pixels
        record(f"image {attempt} after the transformer error", pixels=result.pixels_sha256, original=same,
               seconds=round(time.monotonic() - started, 1))
        if not same:
            problems.append(f"image {attempt} after the transformer error differs from the original")

    # 2. The web UI's worker: the first PNG cannot be written.
    out = Path(tempfile.mkdtemp(prefix="zic-recovery-"))
    original_save = Image.Image.save
    saves = {"n": 0}

    def failing_save(image, path, *a, **k):
        saves["n"] += 1
        if saves["n"] == 1:
            Path(path).write_bytes(b"\x89PNG partial")
            raise OSError(errno.ENOSPC, "No space left on device (induced)")
        return original_save(image, path, *a, **k)

    with mock.patch.object(Image.Image, "save", failing_save):
        app = App(engine, out)
        data = {"prompt": request.prompt, "width": request.width, "height": request.height,
                "seed": str(request.seed), "vram_gib": args.vram, "ram_gib": args.ram, "mode": "exact"}
        jobs = [app.submit(data) for _ in range(3)]
        deadline = time.monotonic() + 900
        while len(app.recent) < 3 and time.monotonic() < deadline:
            time.sleep(0.5)
    states = {job.id: job for job in app.recent}
    first = states.get(jobs[0])
    record("write error", status=first and first.status, error=first and first.error,
           files=sorted(p.name for p in out.iterdir()))
    if first is None or first.status != "failed":
        problems.append("the job whose PNG could not be written did not fail")
    if any(p.name.endswith(".part") for p in out.iterdir()):
        problems.append("a partial PNG was left")
    for index, job_id in enumerate(jobs[1:], 1):
        job = states.get(job_id)
        pixels = job and job.result and job.result["metadata"] and job.result["metadata"]["pixels_sha256"]
        record(f"job {index} after the write error", status=job and job.status, pixels=pixels,
               original=pixels == args.expect_pixels)
        if job is None or job.status != "done" or pixels != args.expect_pixels:
            problems.append(f"job {index} after the write error is not the original's image")
    pngs = [p for p in out.glob("*.png")]
    if len(pngs) != 2:
        problems.append(f"{len(pngs)} PNG files written, 2 expected")

    report["problems"] = problems
    report["ok"] = not problems
    if args.report:
        args.report.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("ok" if not problems else "FAILED: " + "; ".join(problems), flush=True)
    sys.exit(0 if not problems else 1)


if __name__ == "__main__":
    main()
