"""Slot runs: the measured step and total against the time model, per image and per run.

usage: slot_report.py [--snapshot DIR --machine PROFILE] RUN_DIR [RUN_DIR ...]

One line per image: the transformer layout the runtime used (slots, resident blocks,
cached blocks), the steady-state step (median of steps 1-7) and the total, measured
and predicted, and the PNG hash prefix. The prediction is the plan the run was given;
with --snapshot and --machine it is the current model's (``budget.evaluate``) for the
configuration the image ran with, so a model change can be checked on old runs.

Then one line per run directory: the mean total of the images after the first of the
process (the first fills the RAM cache), measured and predicted, and its change
against the run of the same label with 3 slots (directories named LABEL-sN).
"""

import argparse
import json
from pathlib import Path
import re
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def rows(directories, model=None):
    for directory in directories:
        for path in sorted(Path(directory).glob("*/manifest.json"),
                           key=lambda p: json.loads(p.read_text(encoding="utf-8")).get("position_in_process", 0)):
            manifest = json.loads(path.read_text(encoding="utf-8"))
            plan = manifest.get("plan") or {}
            transformer = next(p for p in manifest["runtime_report"]["phases"] if p["phase"] == "transformer")
            predicted = plan.get("seconds", {})
            if model is not None and plan:
                from zimage_consumer import budget
                inventory, machine = model
                cold = manifest["runtime_report"]["io"].get("cache_fill_bytes", 0) > 2**30
                predicted = budget.evaluate(
                    inventory, machine, manifest["item"]["width"], manifest["item"]["height"],
                    plan["request"]["vram_GiB"], int(plan["runtime"]["ram_cache_gib"] * 2**30),
                    plan["runtime"]["dit_cache_blocks"], caption_tokens=plan["request"]["caption_tokens"],
                    first_image=cold, slots=transformer["slots"])["seconds"]
            steps = manifest["step_seconds"]
            yield {
                "run": Path(directory).name, "image": manifest["item"]["id"],
                "position": manifest.get("position_in_process", 0),
                "slots": transformer["slots"], "resident": transformer["resident_blocks"],
                "cached": plan.get("layout", {}).get("cached_dit_blocks"),
                "step": statistics.median(steps[1:]), "step_predicted": predicted.get("step"),
                "total": manifest["seconds"]["total"], "total_predicted": predicted.get("total"),
                "png": manifest["png_sha256"][:12]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--machine", type=Path)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    model = None
    if args.snapshot and args.machine:
        from zimage_consumer import budget
        model = budget.Inventory.from_snapshot(args.snapshot), budget.Machine.load(args.machine)
    print(f"{'run':24} {'image':20} pos | slots res cached | {'step meas/pred':>16} {'err':>6} | "
          f"{'total meas/pred':>16} {'err':>6} | png")
    warm = {}
    for r in rows(args.runs, model):
        def pair(key):
            predicted = r[f"{key}_predicted"]
            error = f"{predicted / r[key] - 1:+.1%}" if predicted else "-"
            return f"{r[key]:7.3f}/{predicted or 0:<8.3f} {error:>6}"
        print(f"{r['run'][:24]:24} {r['image'][:20]:20} {r['position']:3} | {r['slots']:5} {r['resident']:3} "
              f"{r['cached'] if r['cached'] is not None else '-':>6} | {pair('step')} | {pair('total')} | {r['png']}")
        if r["position"] > 0 and r["total_predicted"]:
            warm.setdefault(r["run"], []).append((r["total"], r["total_predicted"]))
    print("\nimages after the first of the process, mean total (change against 3 slots):")
    means = {run: [statistics.mean(v[i] for v in values) for i in (0, 1)] for run, values in warm.items()}
    for run, (measured, predicted) in means.items():
        match = re.match(r"(.*)-s(\d)$", run)
        base = means.get(f"{match.group(1)}-s3") if match else None
        change = (f"  measured {measured / base[0] - 1:+.1%}, predicted {predicted / base[1] - 1:+.1%}"
                  if base else "")
        print(f"  {run:24} measured {measured:6.2f} s, predicted {predicted:6.2f} s{change}")


if __name__ == "__main__":
    main()
