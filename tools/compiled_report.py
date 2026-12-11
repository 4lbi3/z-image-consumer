"""Tables of docs/compiled.md from the runs of ``tools/compiled_probe.py images``.

For each configuration: the cold first image, the warm median of the repeated item,
peaks, disk traffic and compiles after warm-up; then PSNR and SSIM of each item against
a reference configuration (``tools/quality.py``'s measures), and comparison sheets.

    python tools/compiled_report.py logs/compiled/images --reference performance \
        --configs performance fp8-dit compiled-bf16 compiled-w8a8 --out docs/evidence/compiled
"""

import argparse
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quality  # noqa: E402


def summary(run, warm_item):
    images = run["images"]
    warm = [r["seconds"] for r in images if r["item"] == warm_item and r["occurrence"] > 0]
    first = images[0]
    return {"config": run["config"], "build_s": run["build_s"], "first_image_s": first["seconds"],
            "first_compiles": first["compiles"],
            "compiles_by_item": {r["name"]: r["compiles"] for r in images},
            "warm": warm, "warm_median_s": round(statistics.median(warm), 2) if warm else None,
            "recompiles_after_warmup": sum(r["compiles"] for r in images if r["occurrence"] > 0),
            "device_peak_MiB": max(r["device_peak_MiB"] for r in images),
            "context_plus_reserved_MiB": max(r["context_MiB"] + r["torch_peak_reserved_MiB"] for r in images),
            "disk_GB_first": round(first["disk_bytes"] / 1e9, 2),
            "disk_GB_warm": [round(r["disk_bytes"] / 1e9, 2) for r in images
                             if r["item"] == warm_item and r["occurrence"] > 0],
            "steps_warm": [r["step_seconds"] for r in images if r["item"] == warm_item and r["occurrence"] > 0][-1:],
            "compiled": run.get("compiled"), "plan": run["plan"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", type=Path)
    parser.add_argument("--reference", default="performance")
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--warm-item", default="hanfu-1024-s42")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result = {"summary": {}, "quality": {}}
    reference = args.runs / args.reference
    for config in args.configs:
        run = json.loads((args.runs / config / "run.json").read_text(encoding="utf-8"))
        result["summary"][config] = summary(run, args.warm_item)
        if config == args.reference:
            continue
        rows, measures = [], {}
        for item in sorted(p.name for p in (args.runs / config).iterdir() if (p / "image.png").exists()):
            ref_path = reference / item / "image.png"
            if not ref_path.exists():
                continue
            a, b = quality.load(ref_path), quality.load(args.runs / config / item / "image.png")
            measures[item] = quality.measure(a, b)
            rows.append((a, b))
        result["quality"][config] = measures
        if rows:
            quality.grid(rows, args.out / f"grid-{config}.png", height=320)
    text = json.dumps(result, indent=1)
    (args.out / "summary.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    for config, s in result["summary"].items():
        print(config, {k: s[k] for k in ("build_s", "first_image_s", "first_compiles", "warm_median_s",
                                          "recompiles_after_warmup", "device_peak_MiB",
                                          "context_plus_reserved_MiB", "disk_GB_first", "disk_GB_warm")})
    for config, measures in result["quality"].items():
        for item, m in measures.items():
            print(config, item, m)


if __name__ == "__main__":
    main()
