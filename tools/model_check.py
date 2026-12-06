"""Fit a machine profile from measured runs, and check the planner's predictions against them.

usage:
  model_check.py fit   SNAPSHOT RUNS.jsonl PROFILE.json [--name NAME] [--h2d-gbps X] [--runs PATTERN ...]
  model_check.py check SNAPSHOT RUNS.jsonl PROFILE.json [--runs PATTERN ...]

``RUNS.jsonl`` comes from ``tools/collect_runs.py``. ``fit`` takes from the runs what
they measure directly (disk speed, block compute time, CUDA context, process RAM,
decode time) and writes a profile. ``check`` replays every image's configuration
through ``budget.evaluate`` and prints predicted against measured times and RAM.
"""

import argparse
import fnmatch
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zimage_consumer import budget  # noqa: E402
from zimage_consumer.budget import GiB, MiB  # noqa: E402

DEFAULT_WEIGHTS = "models/Z-Image-Turbo/"


def load(path, patterns):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if r["transformer"] is not None and r["options"].get("io") == "direct"
            and all(r["options"].get(key, DEFAULT_WEIGHTS + part).replace("\\", "/").endswith(DEFAULT_WEIGHTS + part)
                    for key, part in (("transformer_dir", "transformer"), ("text_encoder_dir", "text_encoder")))]
    if patterns:
        rows = [r for r in rows if any(fnmatch.fnmatch(r["run"], p) for p in patterns)]
    return rows


def caption_tokens(row):
    image = (row["height"] // 16) * (row["width"] // 16)
    tokens = row["transformer"]["tokens"]
    # Records before the padding was counted hold the unpadded image tokens.
    return tokens - (-(-image // 32) * 32 if (tokens - image) % 32 else image)


def fit_quadratic(points):
    """Least squares y = a*x + b*x^2 (through the origin), b >= 0."""
    sxx = sum(x * x for x, _ in points)
    sx3 = sum(x ** 3 for x, _ in points)
    sx4 = sum(x ** 4 for x, _ in points)
    sxy = sum(x * y for x, y in points)
    sx2y = sum(x * x * y for x, y in points)
    det = sxx * sx4 - sx3 * sx3
    if det <= 0:
        return sxy / sxx, 0.0
    a = (sxy * sx4 - sx2y * sx3) / det
    b = (sxx * sx2y - sx3 * sxy) / det
    if b < 0:
        return sxy / sxx, 0.0
    return a, b


def least_squares(rows, columns):
    """Coefficients minimizing |X c - y| for rows (x..., y): normal equations, small."""
    import numpy
    x = numpy.array([r[:-1] for r in rows], dtype=float)
    y = numpy.array([r[-1] for r in rows], dtype=float)
    coefficients, *_ = numpy.linalg.lstsq(x, y, rcond=None)
    return [float(c) for c in coefficients[:columns]]


def decode_host_MiB(vae):
    """Host RAM of an exact decode: the overflow pool's (earlier runs) or the planned
    decode's (decode.py)."""
    return (vae.get("overflow_peak_host_MiB", 0) or 0) + vae.get("host_peak_MiB", 0) + vae.get("scratch_peak_MiB", 0)


def fit(args, rows):
    machine = budget.Machine(name=args.name)
    machine.context_bytes = int(statistics.median(r["context_MiB"] for r in rows) * MiB)
    reads = [r["io"]["disk_bytes"] / r["io"]["disk_seconds"] for r in rows if r["io"]["disk_seconds"] > 1]
    machine.disk_Bps = statistics.median(reads)
    if args.h2d_gbps:
        machine.h2d_Bps = args.h2d_gbps * 1e9
    blocks = {}
    for r in rows:
        ms = r["transformer"].get("block_ms_measured")
        if ms:
            blocks.setdefault(r["transformer"]["tokens"], []).append(ms / 1000)
    machine.block_a, machine.block_b = fit_quadratic([(t, statistics.median(v)) for t, v in blocks.items()])
    # Decode in device memory: images whose exact decode stayed in VRAM, or non-exact
    # full-frame decodes; minus loading the decoder weights.
    decodes = {}
    for r in rows:
        vae = r["vae"]
        if vae is None or vae.get("tiled") or vae.get("retried_tiled") or decode_host_MiB(vae):
            continue
        decodes.setdefault(r["width"] * r["height"] / 1e6, []).append(r["seconds"]["decode"])
    machine.decode_extra_s = 0.0  # the fit below includes it in vae_c
    if len(decodes) >= 3:
        machine.vae_c, machine.vae_a, machine.vae_b = least_squares(
            [(1.0, p, p * p, statistics.median(v)) for p, v in decodes.items()], 3)
    elif decodes:
        machine.vae_c = 0.0
        machine.vae_a, machine.vae_b = fit_quadratic([(p, statistics.median(v)) for p, v in decodes.items()])
    # Process RAM besides the weight cache and the exact decode's host memory.
    rest = [r["memory"]["process_peak_rss_GiB"] * GiB - (r["ram_cache_MiB"] or 0) * MiB
            - decode_host_MiB(r["vae"] or {}) * MiB for r in rows]
    machine.base_rss = int(statistics.median(rest))
    fills = [r["io"]["pin_seconds"] / (r["io"]["cache_fill_bytes"] / GiB) for r in rows
             if r["io"].get("cache_fill_bytes", 0) > GiB]
    if fills:
        machine.pin_s_per_GiB = statistics.median(fills)
    # What the pipeline adds to the simulated phases, from the warm images.
    inventory = budget.Inventory.from_snapshot(args.snapshot)
    machine.step0_extra_s = machine.text_extra_s = machine.other_s = 0.0
    step, first, text, other = [], [], [], []
    for r in rows:
        predicted, cold = replay(inventory, machine, r)
        if cold:
            continue
        steps = r["step_seconds"]
        if predicted["bound"] == "compute":  # the disk-bound steps measure the simulation, not this
            step.append(statistics.median(steps[1:]) - predicted["seconds"]["step"])
        first.append(steps[0] - predicted["seconds"]["first_step"])
        if r["prompt_cache"] not in ("memory", "disk") and r["seconds"].get("encode"):
            text.append(r["seconds"]["encode"] - predicted["seconds"]["encode"])
        other.append(r["seconds"]["total"] - sum(r["seconds"].get(k, 0) for k in ("encode", "denoise", "decode"))
                     - predicted["seconds"]["load"])
    machine.step_extra_s = max(0.0, statistics.median(step))
    machine.step0_extra_s = max(0.0, statistics.median(first) - machine.step_extra_s)
    machine.text_extra_s = max(0.0, statistics.median(text)) if text else 0.1
    machine.other_s = max(0.0, statistics.median(other))
    machine.measured = {"runs": sorted({r["run"] for r in rows}), "images": len(rows),
                        "block_s_by_tokens": {t: statistics.median(v) for t, v in sorted(blocks.items())},
                        "decode_s_by_mpix": {round(p, 3): statistics.median(v) for p, v in sorted(decodes.items())},
                        "disk_GBps_samples": len(reads)}
    machine.save(args.profile)
    print(json.dumps({k: v for k, v in machine.__dict__.items() if k != "measured"}, indent=1))


def replay(inventory, machine, row):
    """Predicted result of a measured image, with the configuration it ran with."""
    options = row["options"]
    transformer = row["transformer"]
    ram_cache = int(options.get("ram_cache_gib", 0) * GiB)
    # The cache fills while the first image of a process runs.
    cold = bool(ram_cache) and (row["position"] == 0 or row["io"].get("cache_fill_bytes", 0) > GiB)
    need = transformer.get("dit_cache_need") or 0
    if options.get("cache_policy", "dit-first") == "dit-first" and row["ram_cache_plan"]:
        need = row["ram_cache_plan"]["dit_blocks"]
    if row.get("plan"):  # planned mode: the cache the planner gave the runtime
        ram_cache = int(row["plan"]["runtime"]["ram_cache_gib"] * GiB)
        need = row["plan"]["runtime"]["dit_cache_blocks"]
        cold = row["io"].get("cache_fill_bytes", 0) > GiB
    result = budget.evaluate(
        inventory, machine, row["width"], row["height"], options["vram_budget_gib"], ram_cache, need,
        prompt_cached=row["prompt_cache"] in ("memory", "disk"), caption_tokens=caption_tokens(row),
        first_image=cold, slots=transformer.get("slots") or options["slots"], resident=options.get("resident"),
        vae_tiling=options.get("vae_tiling", "auto"))
    return result, cold


def check(args, rows):
    inventory = budget.Inventory.from_snapshot(args.snapshot)
    machine = budget.Machine.load(args.profile)
    errors = {"step": [], "denoise": [], "encode": [], "decode": [], "total": [], "rss": []}
    print(f"{'run':22} {'image':22} {'pos':>3} | {'step':>11} | {'denoise':>11} | {'encode':>9} | "
          f"{'decode':>11} | {'total':>11} | {'RSS GiB':>9} | layout")
    for row in rows:
        predicted, cold = replay(inventory, machine, row)
        steps = row["step_seconds"]
        measured = {"step": statistics.median(steps[1:]) if len(steps) > 1 else steps[0],
                    "denoise": row["seconds"].get("denoise"), "encode": row["seconds"].get("encode", 0.0),
                    "decode": row["seconds"].get("decode"), "total": row["seconds"]["total"],
                    "rss": row["memory"]["process_peak_rss_GiB"]}
        p = dict(predicted["seconds"], rss=predicted["memory"]["ram_peak_MiB"] / 1024)
        if row["prompt_cache"] in ("memory", "disk"):
            measured["encode"] = 0.0
        for key in errors:
            if measured[key]:
                errors[key].append((p[key] - measured[key]) / measured[key])
        layout = predicted["layout"]
        mismatch = ""
        if layout["resident_blocks"] != row["transformer"]["resident_blocks"]:
            mismatch += f" resident {layout['resident_blocks']}!={row['transformer']['resident_blocks']}"
        if layout["slots"] != row["transformer"].get("slots", 3):
            mismatch += f" slots {layout['slots']}!={row['transformer'].get('slots')}"

        def pair(key, width=5, digits=1):
            return f"{p[key]:{width}.{digits}f}/{measured[key] or 0:<{width}.{digits}f}"

        print(f"{row['run'][:22]:22} {row['id'][:22]:22} {row['position']:>3} | {pair('step', 5, 2)} | "
              f"{pair('denoise')} | {pair('encode', 4)} | {pair('decode')} | {pair('total')} | "
              f"{pair('rss', 4)} | {'cold ' if cold else ''}{layout['resident_blocks']}r "
              f"{layout['cached_dit_blocks']}c{mismatch}")
    print("\nrelative error of the prediction (median, 90th percentile of |error|):")
    for key, values in errors.items():
        if values:
            absolute = sorted(abs(v) for v in values)
            print(f"  {key:8} {statistics.median(values):+6.1%}  {absolute[int(0.9 * (len(absolute) - 1))]:6.1%}"
                  f"  ({len(values)} images)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["fit", "check"])
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--runs", dest="patterns", nargs="*", help="run directory names (glob patterns)")
    parser.add_argument("--name", default="unknown")
    parser.add_argument("--h2d-gbps", type=float)
    args = parser.parse_args()
    rows = load(args.runs, args.patterns)
    (fit if args.command == "fit" else check)(args, rows)


if __name__ == "__main__":
    main()
