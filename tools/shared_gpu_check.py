"""The VRAM contract on a GPU shared with another program: on the GPU.

Another process takes ``--others-gib`` of VRAM and keeps it. Then, in this process, with
the hanfu-1024-s42 item of the corpus:

1. **The default budget.** ``Engine.defaults()`` leaves room for the other program; the
   image runs at that budget, the runtime gives PyTorch's allocator the cap the plan
   announced, and the pixels are the original's.
2. **The announced minimum.** The least VRAM the web UI announces for this request
   (``App.minimum``), rounded up as the page does: the image runs and is the original's.
   The prompt cache is off (``Engine(prompt_cache_entries=0)``), so every image runs the
   text encoder: the minimum is the one of a prompt seen for the first time.
3. **The same at 256x256,** where the text encoder, not the transformer, sets the
   minimum: the image at the announced minimum has the pixels of the same request at the
   default budget (exact mode gives the same pixels at every budget).
4. **An insufficient budget.** 0.2 GiB under each minimum is refused before anything
   runs, with what it needs; a budget above what the GPU has free now is refused too.

Exit status 1 when anything differs. A JSON report goes to ``--report``.

usage: shared_gpu_check.py SNAPSHOT MACHINE.json --expect-pixels SHA256 [--others-gib 1]
"""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

HOLD = """
import sys, time, torch
block = torch.empty(int(float(sys.argv[1]) * 2**30), dtype=torch.uint8, device="cuda")
torch.cuda.synchronize()
print("holding", flush=True)
sys.stdin.read()
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("machine", type=Path)
    parser.add_argument("--expect-pixels", required=True)
    parser.add_argument("--others-gib", type=float, default=1.0)
    parser.add_argument("--ram", type=float, default=9.0)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    from capture import expand_corpus
    from zimage_consumer import budget
    from zimage_consumer.engine import Engine, Request
    from zimage_consumer.server import App

    spec = json.loads((ROOT / "benchmarks" / "corpus.json").read_text(encoding="utf-8"))
    corpus = next(i for i in expand_corpus(spec) if i["id"] == "hanfu-1024-s42")
    other = subprocess.Popen([sys.executable, "-c", HOLD, str(args.others_gib)], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True)
    report = {"item": corpus["id"], "others_GiB": args.others_gib, "steps": []}
    problems = []

    def record(name, **values):
        report["steps"].append({"step": name, **values})
        print(json.dumps({"step": name, **values}), flush=True)

    try:
        if other.stdout.readline().strip() != "holding":
            raise SystemExit("the other process could not take its VRAM")
        engine = Engine(args.snapshot, args.machine, prompt_cache_entries=0)

        def request(vram, size=None):
            width, height = size or (corpus["width"], corpus["height"])
            return Request(corpus["prompt"], width, height, corpus["seed"], vram, args.ram)

        def run(name, vram, size=None, expect=args.expect_pixels):
            plans = []
            started = time.monotonic()
            result = engine.generate(request(vram, size),
                                     lambda e: plans.append(e["plan"]) if e["phase"] == "plan" else None)
            planned = plans[0]["layout"]["allocator_cap_MiB"]
            actual = engine.runtime.allocator_cap // 2**20
            same = result.pixels_sha256 == expect
            record(name, vram_gib=vram, size=list(size or (corpus["width"], corpus["height"])),
                   prompt_cached=plans[0]["request"].get("prompt_cached"), planned_cap_MiB=planned,
                   runtime_cap_MiB=actual, pixels=result.pixels_sha256, expected=same, peak_vram_MiB=torch_peak(),
                   seconds=round(time.monotonic() - started, 1))
            if planned != actual:
                problems.append(f"{name}: the runtime's cap {actual} MiB is not the plan's {planned} MiB")
            if expect is not None and not same:
                problems.append(f"{name}: the pixels are not the expected ones")
            if plans[0]["request"].get("prompt_cached"):
                problems.append(f"{name}: planned with the prompt cached; the encoder must run")
            return result.pixels_sha256

        defaults = engine.defaults()
        others = engine.vram_others_bytes()[0] / 2**30
        record("defaults", vram_gib=defaults["vram_gib"], ram_gib=defaults["ram_gib"],
               others_seen_GiB=round(others, 2), free_now_GiB=engine.vram_free_gib())
        if others < args.others_gib * 0.9:
            problems.append(f"the other program's {args.others_gib} GiB were seen as {others:.2f} GiB")
        run("default budget", defaults["vram_gib"])

        app = App.__new__(App)
        app.engine = engine
        small = (256, 256)
        small_pixels = run("256x256 at the default budget", defaults["vram_gib"], small, expect=None)
        refusals = [("above what is free", round(engine.vram_free_gib() + 0.3, 1), None)]
        for label, size, expect in (("", None, args.expect_pixels), ("256x256 ", small, small_pixels)):
            least = app.minimum(request(defaults["vram_gib"], size)).get("vram")
            announced = math.ceil(least * 10) / 10  # as the page rounds it
            record(f"{label}announced minimum", minimum_gib=least, announced_gib=announced)
            run(f"{label}at the announced minimum", announced, size, expect)
            refusals.append((f"{label}under the minimum", round(announced - 0.2, 1), size))

        for name, vram, size in refusals:
            try:
                engine.plan(request(vram, size))
                problems.append(f"{name}: {vram} GiB was not refused")
                record(name, vram_gib=vram, refused=False)
            except budget.Infeasible as error:
                record(name, vram_gib=vram, refused=True, reason=error.reason, needs=error.needs)
    finally:
        other.stdin.close()
        other.wait(timeout=30)

    report["problems"] = problems
    report["ok"] = not problems
    if args.report:
        args.report.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("ok" if not problems else "FAILED: " + "; ".join(problems), flush=True)
    sys.exit(0 if not problems else 1)


def torch_peak():
    import torch
    return torch.cuda.max_memory_reserved() // 2**20


if __name__ == "__main__":
    main()
