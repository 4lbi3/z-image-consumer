"""Planned runs: the plan's prediction against what happened.

usage: budget_report.py RUN_DIR [RUN_DIR ...]

Exit status 1 when a run's peak RSS went over its RAM budget, when an image has no plan
(its RAM budget unknown, it cannot be checked), or when no planned run was found at all.
"""

import json
from pathlib import Path
import sys


def main():
    print(f"{'run':18} {'image':22} | {'total s':>8} {'predicted':>16} | {'RSS GiB':>7} {'pred.':>5} {'budget':>6} | "
          f"{'cache GiB':>9} | layout | profile")
    planned = over = 0
    unplanned = []
    for directory in sys.argv[1:]:
        for path in sorted(Path(directory).glob("*/manifest.json")):
            manifest = json.loads(path.read_text(encoding="utf-8"))
            plan = manifest.get("plan")
            if plan is None:
                unplanned.append(f"{Path(directory).name}/{path.parent.name}")
                print(f"{Path(directory).name[:18]:18} {path.parent.name[:22]:22} | NO PLAN: its RAM is not checked")
                continue
            planned += 1
            seconds = plan["seconds"]
            low, high = seconds["total_range"]
            span = f"{seconds['total']:.0f}" + (f" ({low:.0f}-{high:.0f})" if high > seconds["total"] + 0.5 else "")
            rss = manifest["memory"]["process_peak_rss_GiB"]
            over += rss > plan["request"]["ram_GiB"]
            layout = plan["layout"]
            report = manifest["runtime_report"]
            print(f"{Path(directory).name[:18]:18} {manifest['item']['id'][:22]:22} | "
                  f"{manifest['seconds']['total']:8.1f} {span:>16} | {rss:7.2f} {plan['memory']['ram_peak_MiB'] / 1024:5.1f} "
                  f"{plan['request']['ram_GiB']:6.1f} | {report.get('ram_cache_MiB', 0) / 1024:9.1f} | "
                  f"{layout['resident_blocks']}r {layout['slots']}s {layout['cached_dit_blocks']}dit "
                  f"{layout['cached_text_layers']}txt | {profile(plan)}"
                  + ("  OVER BUDGET" if rss > plan["request"]["ram_GiB"] else ""))
    if not planned or over or unplanned:
        print(f"FAILED: {planned} planned runs, {over} over the RAM budget, {len(unplanned)} without a plan"
              + (f" ({', '.join(unplanned)})" if unplanned else ""))
        sys.exit(1)


def profile(plan):
    """Performance mode's weights and decode (exact mode: "exact")."""
    chosen = plan.get("profile")
    if not chosen or plan.get("exact", True) and chosen.get("decode", "exact") == "exact" and             chosen.get("dit") == chosen.get("text") == "bf16":
        return "exact"
    return f"DiT {chosen['dit']}, text {chosen['text']}, decode {chosen['decode']}" +         (f", +{plan['seconds']['rebuild']:.0f} s rebuild" if "rebuild" in plan["seconds"] else "")


if __name__ == "__main__":
    main()
