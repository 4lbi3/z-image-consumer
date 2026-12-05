"""Time model of the planned exact decode, from tools/decode_matrix.sh's results.

For every planned decode: its dry run (``budget.decode_plan``, what the planner
sees) must make the decisions the real decode made, and the time beyond the decode
in VRAM is fitted as

    pinned * pin_s_per_GiB + moved / move_Bps + read / read_Bps
        + written / write_Bps + scratch * scratch_s_per_GiB

with ``pin_s_per_GiB`` from the machine profile and the other four coefficients
non-negative. Prints the coefficients and the error of the prediction; ``--out``
writes them into a copy of the profile.

usage: decode_fit.py SNAPSHOT MATRIX.jsonl PROFILE.json [--out PROFILE.json]
"""

import argparse
import itertools
import json
from pathlib import Path
import statistics
import sys

import numpy

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from zimage_consumer import budget  # noqa: E402

GiB = 1 << 30
MiB = 1 << 20
SHAPES = {512 * 512: (512, 512), 1024 * 1024: (1024, 1024), 1344 * 768: (1344, 768),
          1536 * 1536: (1536, 1536), 2048 * 2048: (2048, 2048)}
FEATURES = ["moved_bytes", "host_read_bytes", "host_write_bytes", "scratch_bytes"]


def nonnegative_least_squares(a, y):
    """Best fit over the subsets of columns whose coefficients all come out >= 0."""
    best = (numpy.inf, numpy.zeros(a.shape[1]))
    for size in range(a.shape[1] + 1):
        for columns in itertools.combinations(range(a.shape[1]), size):
            x = numpy.zeros(a.shape[1])
            if columns:
                solution, *_ = numpy.linalg.lstsq(a[:, columns], y, rcond=None)
                if (solution < 0).any():
                    continue
                x[list(columns)] = solution
            error = float(((a @ x - y) ** 2).sum())
            if error < best[0]:
                best = (error, x)
    return best[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--no-fit", action="store_true", help="only check the profile's own coefficients")
    args = parser.parse_args()
    machine = budget.Machine.load(args.profile)
    config = json.dumps(json.loads((args.snapshot / "vae" / "config.json").read_text(encoding="utf-8")),
                        sort_keys=True)
    rows = [json.loads(line) for line in args.matrix.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"{sum(r['equal'] for r in rows)}/{len(rows)} decodes equal to the reference")
    reference = {}
    for r in rows:
        if r["method"] == "reference":
            reference.setdefault(r["pixels"], []).append(r["seconds"])
    base = {p: statistics.median(v) for p, v in reference.items()}
    planned = [r for r in rows if r["method"] == "planned"]
    mismatched = 0
    a, y = [], []
    for r in planned:
        width, height = SHAPES[r["pixels"]]
        dry = budget._decode_plan(config, width // 8, height // 8, int(r["limit_gib"] * GiB) // MiB)
        r["dry"] = dry
        differs = {k: (r[k] >> 20, dry[k] >> 20) for k in ("host_peak_bytes", "moved_bytes", "scratch_bytes")
                   if abs(r[k] - dry[k]) > 64 * MiB}
        if differs:
            mismatched += 1
            print(f"  dry run differs: {r['item']} {r['limit_gib']} GiB {differs}")
        extra = r["seconds"] - base[r["pixels"]] - machine.pin_s_per_GiB * dry["pinned_bytes"] / GiB
        a.append([dry[k] / GiB for k in FEATURES])
        y.append(extra)
    print(f"dry runs matching the real decisions: {len(planned) - mismatched}/{len(planned)}")
    if not args.no_fit:
        coef = nonnegative_least_squares(numpy.array(a), numpy.array(y))
        move, read, write, scratch = coef
        fitted = {"decode_move_Bps": GiB / move if move else 1e12, "decode_read_Bps": GiB / read if read else 1e12,
                  "decode_write_Bps": GiB / write if write else 1e12, "decode_scratch_s_per_GiB": float(scratch)}
        for key, value in fitted.items():
            setattr(machine, key, value)
    print(("profile: " if args.no_fit else "fitted: ") + ", ".join(
        f"{k} {getattr(machine, k) / 1e9:.2f} GB/s" if k.endswith("Bps") else f"{k} {getattr(machine, k):.2f}"
        for k in ("decode_move_Bps", "decode_read_Bps", "decode_write_Bps", "decode_scratch_s_per_GiB")))
    print(f"{'item':24} {'limit':>5} | {'measured':>8} {'predicted':>9} | host GiB real/dry | scratch")
    errors = []
    for r in planned:
        predicted = base[r["pixels"]] + budget.decode_seconds(r["dry"], machine)
        errors.append((predicted - r["seconds"]) / r["seconds"])
        print(f"{r['item']:24} {r['limit_gib']:5.1f} | {r['seconds']:8.1f} {predicted:9.1f} | "
              f"{r['host_peak_bytes'] / GiB:4.1f} / {r['dry']['host_peak_bytes'] / GiB:4.1f} | "
              f"{r['dry']['scratch_ops']} ({r['dry']['scratch_bytes'] / GiB:.1f} GiB)")
    absolute = sorted(abs(e) for e in errors)
    print(f"relative error: median {statistics.median(errors) * 100:+.1f}%, "
          f"90th percentile of |error| {absolute[int(0.9 * (len(absolute) - 1))] * 100:.1f}%")
    if args.out:
        machine.save(args.out)


if __name__ == "__main__":
    main()
