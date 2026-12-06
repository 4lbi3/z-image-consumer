"""Timing of the compressed transformer against bf16: paired runs of tools/capture.py.

usage: lossless_report.py RUN_DIR [RUN_DIR ...]   (directories named LABEL-bf16 and LABEL-lossless)

One line per image: the transformer layout the runtime used (slots, resident blocks,
transformer blocks in the RAM cache), the steady-state step (median of steps 1-7),
the total, the bytes read from disk and copied to the GPU, the time the GPU waited
for weights, and the PNG hash prefix. Then one line per label: the mean total of the
images after the first of the process (the first fills the RAM cache) with each kind
of weights, and the change.
"""

import json
from pathlib import Path
import statistics
import sys


def rows(directory):
    paths = sorted(Path(directory).glob("*/manifest.json"),
                   key=lambda p: json.loads(p.read_text(encoding="utf-8")).get("position_in_process", 0))
    for path in paths:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        report = manifest["runtime_report"]
        transformer = next(p for p in report["phases"] if p["phase"] == "transformer")
        io = report["io"]
        yield {"image": manifest["item"]["id"], "position": manifest.get("position_in_process", 0),
               "slots": transformer["slots"], "resident": transformer["resident_blocks"],
               "cached_dit": report["ram_cache_plan"]["dit_blocks"], "cache_MiB": report["ram_cache_MiB"],
               "step": statistics.median(manifest["step_seconds"][1:]), "total": manifest["seconds"]["total"],
               "disk_GB": io["disk_bytes"] / 1e9, "h2d_GB": io["h2d_bytes"] / 1e9, "wait_s": io["wait_seconds"],
               "png": manifest["png_sha256"][:12]}


def main():
    runs = {}
    for directory in sys.argv[1:]:
        name = Path(directory).name
        label, _, weights = name.rpartition("-")
        runs.setdefault(label, {})[weights] = list(rows(directory))
    print(f"{'run':28s} {'image':18s} {'slots':>5} {'res':>4} {'cDiT':>4} {'cache':>6} {'step':>6} {'total':>7} "
          f"{'disk':>6} {'h2d':>6} {'wait':>6}  png")
    for label, by_weights in runs.items():
        for weights, images in sorted(by_weights.items()):
            for r in images:
                print(f"{label + '-' + weights:28s} {r['image']:18s} {r['slots']:5d} {r['resident']:4d} "
                      f"{r['cached_dit']:4d} {r['cache_MiB']:6d} {r['step']:6.2f} {r['total']:7.2f} "
                      f"{r['disk_GB']:6.1f} {r['h2d_GB']:6.1f} {r['wait_s']:6.1f}  {r['png']}")
    print()
    for label, by_weights in runs.items():
        means = {w: statistics.mean(r["total"] for r in images[1:]) for w, images in by_weights.items()
                 if len(images) > 1}
        steps = {w: statistics.mean(r["step"] for r in images[1:]) for w, images in by_weights.items()
                 if len(images) > 1}
        line = f"{label:20s}" + "".join(f"  {w}: total {means[w]:6.2f} s, step {steps[w]:5.2f} s" for w in sorted(means))
        if {"bf16", "lossless"} <= set(means):
            line += f"   change {100 * (means['lossless'] / means['bf16'] - 1):+.1f}%"
            pngs = {w: [r["png"] for r in by_weights[w]] for w in ("bf16", "lossless")}
            line += "   PNGs " + ("identical" if pngs["bf16"] == pngs["lossless"] else "DIFFER")
        print(line)


if __name__ == "__main__":
    main()
