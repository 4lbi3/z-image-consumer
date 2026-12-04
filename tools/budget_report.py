"""Planned runs: the plan's prediction against what happened.

usage: budget_report.py RUN_DIR [RUN_DIR ...]
"""

import json
from pathlib import Path
import sys


def main():
    print(f"{'run':18} {'image':22} | {'total s':>8} {'predicted':>16} | {'RSS GiB':>7} {'pred.':>5} {'budget':>6} | "
          f"{'cache GiB':>9} | layout")
    for directory in sys.argv[1:]:
        for path in sorted(Path(directory).glob("*/manifest.json")):
            manifest = json.loads(path.read_text(encoding="utf-8"))
            plan = manifest.get("plan")
            if plan is None:
                continue
            seconds = plan["seconds"]
            low, high = seconds["total_range"]
            span = f"{seconds['total']:.0f}" + (f" ({low:.0f}-{high:.0f})" if high > seconds["total"] + 0.5 else "")
            rss = manifest["memory"]["process_peak_rss_GiB"]
            layout = plan["layout"]
            report = manifest["runtime_report"]
            print(f"{Path(directory).name[:18]:18} {manifest['item']['id'][:22]:22} | "
                  f"{manifest['seconds']['total']:8.1f} {span:>16} | {rss:7.2f} {plan['memory']['ram_peak_MiB'] / 1024:5.1f} "
                  f"{plan['request']['ram_GiB']:6.1f} | {report.get('ram_cache_MiB', 0) / 1024:9.1f} | "
                  f"{layout['resident_blocks']}r {layout['slots']}s {layout['cached_dit_blocks']}dit "
                  f"{layout['cached_text_layers']}txt" + ("  OVER BUDGET" if rss > plan["request"]["ram_GiB"] else ""))


if __name__ == "__main__":
    main()
