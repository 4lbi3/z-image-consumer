"""Times and memory of runs made with ``tools/capture.py --group`` (tools/group_matrix.sh).

For each run: its groups in process order, each with its measured and predicted time, the
time per image, the transformer step, the GPU allocator's peak and the process's peak RSS,
the transformer's weights the plan chose (bf16, or lossless: compressed, with
``--lossless-dir``) and the planner's prediction for the other weights;
then the whole run and its warm part (every group after the first, which also fills the
RAM cache and starts the GPU clocks).

usage: python tools/group_report.py RUN [RUN ...]
"""

import json
from pathlib import Path
import sys


def groups_of(run):
    manifests = sorted((json.loads(p.read_text(encoding="utf-8")) for p in Path(run).glob("*/manifest.json")),
                       key=lambda m: m["position_in_process"])
    groups = []
    for manifest in manifests:
        ids = tuple(manifest.get("group", {}).get("ids", [manifest["item"]["id"]]))
        if not groups or groups[-1]["ids"] != ids:
            groups.append({"ids": ids, "manifests": []})
        groups[-1]["manifests"].append(manifest)
    return groups


def row(group):
    first = group["manifests"][0]
    seconds = first["seconds"]
    count = len(group["manifests"])
    phases = [p for p in first.get("runtime_report", {}).get("phases", []) if p.get("phase") == "transformer"]
    steps = first.get("step_seconds", [])
    plan = first.get("plan", {})
    chosen = plan.get("profile", {}).get("dit", "?")
    other = [a["total"] for a in plan.get("alternatives", []) if a["dit"] != chosen and a["decode"] == "exact"]
    return {"weights": chosen, "other": min(other) if other else None,
"images": count, "measured": seconds["total"], "predicted": first.get("plan", {}).get("seconds", {}).get("total"),
            "per_image": seconds["total"] / count, "encode": seconds.get("encode"),
            "step": round(sum(steps[1:]) / max(1, len(steps) - 1), 3) if steps else None,
            "resident": phases[0].get("resident_blocks") if phases else None,
            "allocated_GiB": first["memory"]["torch_max_allocated_GiB"],
            "rss_GiB": max(m["memory"]["process_peak_rss_GiB"] for m in group["manifests"])}


def main(runs):
    for run in runs:
        groups = [row(g) for g in groups_of(run)]
        print(f"== {run}")
        if not groups:
            print("no images")
            continue
        print(f"{'images':>6} {'measured':>9} {'predicted':>9} {'per image':>9} {'encode':>7} {'step':>6} "
              f"{'resident':>8} {'alloc GiB':>9} {'RSS GiB':>8}  weights (other: predicted)")
        for g in groups:
            print(f"{g['images']:>6} {g['measured']:>9.1f} {g['predicted'] or 0:>9.1f} {g['per_image']:>9.2f} "
                  f"{g['encode'] or 0:>7.2f} {g['step'] or 0:>6.2f} {g['resident'] or 0:>8} "
                  f"{g['allocated_GiB']:>9.2f} {g['rss_GiB']:>8.2f}  {g['weights']}"
                  + (f" (other: {g['other']:.1f})" if g["other"] is not None else ""))
        total = sum(g["measured"] for g in groups)
        count = sum(g["images"] for g in groups)
        warm = groups[1:]
        warm_total = sum(g["measured"] for g in warm)
        warm_count = sum(g["images"] for g in warm)
        predicted = sum(g["predicted"] or 0 for g in groups)
        print(f"all {count} images: {total:.1f} s ({total / count:.2f} s per image), predicted {predicted:.1f} s")
        if warm_count:
            print(f"warm, after the first group: {warm_count} images in {warm_total:.1f} s "
                  f"({warm_total / warm_count:.2f} s per image)")


if __name__ == "__main__":
    main(sys.argv[1:])
