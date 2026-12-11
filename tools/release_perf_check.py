"""The performance mode's profiles through the engine, on a real GPU (docs/performance.md,
"Profiles"): what the planner chooses, its time against the measured one, the peak
VRAM against the budget and the compiles, then the quality of ConvRot with the step
cache against the exact references.

    python tools/release_perf_check.py matrix SNAPSHOT PROFILE OUT.jsonl
    python tools/release_perf_check.py quality SNAPSHOT PROFILE OUT.jsonl --refs DIR... [--probe DIR]
    python tools/release_perf_check.py ram SNAPSHOT PROFILE OUT.jsonl [--sizes ITEM...] [--modes ...]

``matrix``: three sizes (the corpus's hanfu-512-s42, hanfu-1024-s42 and
neon_sign-wide-s42 prompts) under three budgets, each request twice: the first may
compile, the second must not.

``quality``: the items of ``--items`` in the performance mode at 5.5/8 GiB, each
against ``DIR/ITEM/image.png`` (the exact runtime's image) and, with ``--probe``,
against ``tools/compiled_probe.py``'s image of the same item (docs/convrot-step-cache.md).

``ram``: the close RAM budgets (4/6 and 5.5/8 GiB) in both modes, at 1024² and 2048²
(``ITEM-2048-sSEED``: the corpus's prompt at 2048×2048), each image's three RAM
figures against the budget: the RSS peak (on Windows the working set), the private
peak (Windows' commit charge) and the RSS when the image started
(docs/performance.md#memory).

One JSON line per image. Weights, prompts and images are not written to OUT: the
items are named by their corpus ids.

The VRAM figures are the allocator's: ``vram_allocator_peak_gib`` is PyTorch's reserved
peak plus the context, and ``within_vram_allocator`` compares it with the budget. They are
not the device's: a decode that maps host memory can reserve more than the GPU holds
(external review 8: 4.14 GiB reserved at a 4 GiB budget, 3.57 GiB on the device). The
physical verdict is ``docs/evidence/ram-peak/held_check.py --exclusive``'s (NVML, on a GPU
the run has to itself); each summary says so (``vram_physical``)."""

# Where the physical VRAM verdict comes from: none of these figures is one.
PHYSICAL = "not measured here: docs/evidence/ram-peak/held_check.py --exclusive"

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
SIZES = ("hanfu-512-s42", "hanfu-1024-s42", "neon_sign-wide-s42")
BUDGETS = ((5.5, 8.0), (4.0, 6.0), (5.5, 4.0))
RAM_BUDGETS = ((4.0, 6.0), (5.5, 8.0))
RAM_SIZES = ("cat-1024-s7", "cat-2048-s7")
# Sizes the corpus does not hold, for the RAM matrix only.
EXTRA_RESOLUTIONS = {"2048": (2048, 2048)}
QUALITY_ITEMS = ("cat-1024-s42", "hanfu-1024-s42", "neon_sign-wide-s42", "hanfu-1024-s7")


def corpus():
    data = json.loads((REPO / "benchmarks" / "corpus.json").read_text(encoding="utf-8"))
    items = {}
    for name, prompt in data["prompts"].items():
        for resolution, (width, height) in {**data["resolutions"], **EXTRA_RESOLUTIONS}.items():
            for seed in list(data["seeds"]) + data["extra_seeds"].get(name, []):
                items[f"{name}-{resolution}-s{seed}"] = {"prompt": prompt, "width": width, "height": height,
                                                         "seed": seed}
    return items


def engine_for(args):
    from zimage_consumer.engine import Engine
    engine = Engine(args.snapshot, args.profile)
    return engine, engine.machine


def compiles():
    from torch._dynamo.utils import counters
    return counters["stats"]["unique_graphs"]


def run(engine, machine, item, item_id, vram, ram, mode="performance"):
    import torch
    from zimage_consumer import budget
    from zimage_consumer.engine import Request
    before = compiles()
    request = Request(item["prompt"], item["width"], item["height"], item["seed"], vram, ram, mode)
    started = time.monotonic()
    result = engine.generate(request)
    measured = time.monotonic() - started
    plan = result.plan
    peak = torch.cuda.max_memory_reserved() + machine.context_bytes
    return result, {
        "item": item_id, "vram_gib": vram, "ram_gib": ram, "profile": budget.profile_code(plan["profile"]),
        "gives_up": budget.gives_up(plan["profile"]), "predicted_s": plan["seconds"]["total"],
        "predicted_compile_s": plan["seconds"].get("compile", 0.0), "measured_s": round(measured, 2),
        "phases_s": result.seconds, "compiles": compiles() - before,
        "graphs_planned": len(plan.get("compile", [])), "resident_blocks": plan["layout"]["resident_blocks"],
        # The allocator's, not the device's (the module's docstring).
        "vram_allocator_peak_gib": round(peak / 2**30, 2), "within_vram_allocator": peak <= vram * 2**30,
        # The RSS sampled during the image (every 50 ms), and after it; before 0.2.0's review
        # only the latter was recorded, and called a peak (docs/performance.md).
        "rss_peak_gib": result.memory.get("process_rss_peak_GiB"), "rss_gib": result.memory.get("process_rss_GiB"),
        "within_ram": max(result.memory.get("process_rss_peak_GiB") or 0, result.memory.get("process_rss_GiB", 0))
        <= ram,
        # What the RSS is here (Windows: the working set), what the process held when the
        # image started, and the private memory's peak (Windows: the commit charge).
        "rss_metric": result.memory.get("rss_metric"), "rss_start_gib": result.memory.get("process_rss_start_GiB"),
        "private_peak_gib": result.memory.get("process_private_peak_GiB"),
        "within_ram_private": (result.memory.get("process_private_peak_GiB") or 0) <= ram}


def matrix(args):
    engine, machine = engine_for(args)
    items = corpus()
    records = []
    with open(args.out, "a", encoding="utf-8") as out:
        for item_id in args.sizes:
            for vram, ram in BUDGETS:
                for repeat in range(args.repeat):
                    _, record = run(engine, machine, items[item_id], item_id, vram, ram)
                    record["repeat"] = repeat
                    records.append(record)
                    out.write(json.dumps(record) + "\n")
                    out.flush()
                    print(json.dumps(record), flush=True)
    warm = [r for r in records if r["repeat"] > 0]
    errors = [abs(r["measured_s"] - r["predicted_s"]) / r["measured_s"] for r in warm]
    summary = {"summary": True, "images": len(records), "warm_images": len(warm),
               "warm_median_error": round(statistics.median(errors), 3) if errors else None,
               "warm_compiles": sum(r["compiles"] for r in warm),
               "all_within_vram_allocator": all(r["within_vram_allocator"] for r in records),
               "vram_physical": PHYSICAL,
               "all_within_ram": all(r["within_ram"] for r in records)}
    with open(args.out, "a", encoding="utf-8") as out:
        out.write(json.dumps(summary) + "\n")
    print(json.dumps(summary), flush=True)


def ram_matrix(args):
    """``ram``: one JSON line per image, then a summary; a refused budget is a line too."""
    from zimage_consumer import budget
    engine, machine = engine_for(args)
    items = corpus()
    records = []
    with open(args.out, "a", encoding="utf-8") as out:
        for item_id in args.sizes:
            for mode in args.modes:
                for vram, ram in RAM_BUDGETS:
                    try:
                        result, record = run(engine, machine, items[item_id], item_id, vram, ram, mode)
                        record["planned_ram_peak_gib"] = round(result.plan["memory"]["ram_peak_MiB"] / 1024, 2)
                        record["held_mib"] = result.plan["memory"].get("held_MiB")
                    except budget.Infeasible as error:
                        record = {"item": item_id, "vram_gib": vram, "ram_gib": ram, "refused": str(error)[:200]}
                    record["mode"] = mode
                    records.append(record)
                    out.write(json.dumps(record) + "\n")
                    out.flush()
                    print(json.dumps(record), flush=True)
    made = [r for r in records if "refused" not in r]
    summary = {"summary": True, "images": len(made), "refused": len(records) - len(made),
               "all_within_vram_allocator": all(r["within_vram_allocator"] for r in made),
               "vram_physical": PHYSICAL,
               "all_within_ram": all(r["within_ram"] for r in made),
               "all_within_ram_private": all(r["within_ram_private"] for r in made),
               "rss_metric": made[0]["rss_metric"] if made else None}
    with open(args.out, "a", encoding="utf-8") as out:
        out.write(json.dumps(summary) + "\n")
    print(json.dumps(summary), flush=True)


def quality(args):
    import numpy as np
    sys.path.insert(0, str(REPO / "tools"))
    from quality import load, psnr, ssim
    engine, machine = engine_for(args)
    items = corpus()
    with open(args.out, "a", encoding="utf-8") as out:
        for item_id in args.items:
            result, record = run(engine, machine, items[item_id], item_id, 5.5, 8.0)
            image = np.asarray(result.image.convert("RGB"))
            exact = load(next(d / item_id / "image.png" for d in args.refs if (d / item_id / "image.png").is_file()))
            record["vs_exact"] = {"psnr_db": round(psnr(image, exact), 2), "ssim": round(ssim(image, exact), 4)}
            if args.probe:
                probe = load(Path(args.probe) / item_id / "image.png")
                record["vs_probe"] = {"psnr_db": round(psnr(image, probe), 2), "ssim": round(ssim(image, probe), 4)}
                record["probe_vs_exact"] = {"psnr_db": round(psnr(probe, exact), 2),
                                            "ssim": round(ssim(probe, exact), 4)}
            out.write(json.dumps(record) + "\n")
            out.flush()
            print(json.dumps(record), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("matrix", "quality", "ram"):
        p = sub.add_parser(name)
        p.add_argument("snapshot", type=Path)
        p.add_argument("profile", type=Path)
        p.add_argument("out", type=Path)
    m = sub.choices["matrix"]
    m.add_argument("--sizes", nargs="+", default=list(SIZES))
    m.add_argument("--repeat", type=int, default=2)
    r = sub.choices["ram"]
    r.add_argument("--sizes", nargs="+", default=list(RAM_SIZES))
    r.add_argument("--modes", nargs="+", default=["exact", "performance"], choices=["exact", "performance"])
    q = sub.choices["quality"]
    q.add_argument("--items", nargs="+", default=list(QUALITY_ITEMS))
    q.add_argument("--refs", type=Path, nargs="+", required=True, help="directories searched in order")
    q.add_argument("--probe", type=Path)
    args = parser.parse_args()
    {"matrix": matrix, "quality": quality, "ram": ram_matrix}[args.command](args)


if __name__ == "__main__":
    main()
