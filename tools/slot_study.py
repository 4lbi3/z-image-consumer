"""Predicted time per image with 1, 2 or 3 streaming slots and 1 or 2 staging buffers.

For every machine profile, resolution, VRAM budget and RAM budget, ``budget.plan``
is asked for the fastest configuration with the slot and staging counts fixed; the
VRAM a slot frees goes to resident blocks (``transformer_layout``), the RAM a
staging buffer frees goes to the cache (``_plan_profile``). The output is one JSON
line per budget with every combination's total and step, and a summary of where
fewer slots or one staging buffer beat the default (3 slots, 2 buffers).

    python tools/slot_study.py --snapshot models/Z-Image-Turbo \\
        --machine laptop=logs/laptop-calibrated3.json --machine vast=logs/vast-calibrated5.json \\
        --output slot-study.jsonl
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zimage_consumer import budget  # noqa: E402

SIZES = [512, 1024, 1536, 2048]
VRAMS = [2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0, 5.25, 5.5, 5.8]
RAMS = [4, 6, 8, 10, 12, 16]
COMBINATIONS = [(s, g) for s in (3, 2, 1) for g in (2, 1)] + [(None, 2)]  # None: the planner chooses
DEFAULT = (3, 2)


def study(inventory, machine, size, vram, ram, prompt_cached=False):
    row = {"size": size, "vram": vram, "ram": ram, "prompt_cached": prompt_cached, "options": {}}
    for slots, staging in COMBINATIONS:
        try:
            result = budget.plan(inventory, machine, size, size, vram, ram, prompt_cached=prompt_cached,
                                 slots=slots, staging=staging)
        except budget.Infeasible as error:
            row["options"][f"{slots or 'auto'}/{staging}"] = {"refused": error.reason}
            continue
        layout, seconds = result["layout"], result["seconds"]
        row["options"][f"{slots or 'auto'}/{staging}"] = {
            "slots": layout["slots"], "resident": layout["resident_blocks"],
            "cached_dit": layout["cached_dit_blocks"], "cached_text": layout["cached_text_layers"],
            "step": seconds["step"], "first_step": seconds["first_step"], "encode": seconds["encode"],
            "total": seconds["total"], "ram_peak_MiB": result["memory"]["ram_peak_MiB"]}
    return row


def summarize(name, rows, threshold):
    out = []
    feasible = [r for r in rows if "total" in r["options"].get("3/2", {})]
    wins = []
    for r in feasible:
        base = r["options"]["3/2"]
        best_key, best = min(((k, v) for k, v in r["options"].items() if "total" in v and k != "auto/2"),
                             key=lambda kv: kv[1]["total"])
        gain = 1 - best["total"] / base["total"]
        if gain > 0.0005 and best_key != "3/2":
            wins.append((gain, r, best_key, best, base))
    out.append(f"{name}: {len(feasible)} feasible budgets, {len(wins)} where another count is faster")
    for size in SIZES:
        gains = sorted(1 - r["options"]["auto/2"]["total"] / r["options"]["3/2"]["total"]
                       for r in feasible if r["size"] == size)
        chosen = [r["options"]["auto/2"]["slots"] for r in feasible if r["size"] == size]
        if gains:
            out.append(f"  {size}²: the planner's choice against 3 slots: median {gains[len(gains) // 2]:.1%}, "
                       f"max {gains[-1]:.1%}, min {gains[0]:.1%}; slots chosen 3/2/1: "
                       f"{chosen.count(3)}/{chosen.count(2)}/{chosen.count(1)}")
    by_key = {}
    for gain, r, key, best, base in wins:
        by_key.setdefault(key, []).append(gain)
    for key, gains in sorted(by_key.items()):
        big = [g for g in gains if g >= threshold]
        out.append(f"  best {key}: {len(gains)} budgets, gain median {sorted(gains)[len(gains) // 2]:.1%}, "
                   f"max {max(gains):.1%}, >= {threshold:.0%}: {len(big)}")
    for gain, r, key, best, base in sorted(wins, key=lambda w: -w[0]):
        if gain < threshold:
            break
        out.append(f"  {r['size']}² V{r['vram']} R{r['ram']}{' same prompt' if r['prompt_cached'] else ''}: "
                   f"{key} {best['total']:.1f} s (step {best['step']:.2f}, {best['resident']}r "
                   f"{best['cached_dit']}c) vs 3/2 {base['total']:.1f} s (step {base['step']:.2f}, "
                   f"{base['resident']}r {base['cached_dit']}c): -{gain:.1%}")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--snapshot", type=Path, default=Path("models/Z-Image-Turbo"))
    parser.add_argument("--machine", action="append", required=True, help="NAME=profile.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threshold", type=float, default=0.05)
    args = parser.parse_args(argv)
    inventory = budget.Inventory.from_snapshot(args.snapshot)
    lines = []
    output = args.output.open("w", encoding="utf-8") if args.output else None
    for spec in args.machine:
        name, path = spec.split("=", 1)
        machine = budget.Machine.load(path)
        rows = []
        for size in SIZES:
            for vram in VRAMS:
                for ram in RAMS:
                    for cached in (False, True):
                        row = study(inventory, machine, size, vram, ram, cached)
                        row["machine"] = name
                        rows.append(row)
                        if output:
                            output.write(json.dumps(row) + "\n")
        lines += summarize(name, rows, args.threshold)
    if output:
        output.close()
    print("\n".join(lines))


if __name__ == "__main__":
    main()
