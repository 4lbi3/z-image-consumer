"""Image quality of a run against a reference run, item by item.

For every ``<id>/image.png`` present in both directories:
- PSNR on 8-bit RGB (dB; ``inf`` when identical);
- SSIM on luma (Gaussian window 11, sigma 1.5, as in Wang et al. 2004);
- the mean absolute difference and the share of pixels whose largest channel
  difference exceeds 16 (of 255).

Writes ``quality.json`` in the candidate directory and prints medians per size.
With ``--grid``, writes a comparison sheet: reference, candidate and the
absolute difference amplified 4x, one row per item.

With ``--expect`` it is also the gate of performance mode: exit status 1 unless every
expected id has an image and a reference image, every ``--expect-refused`` id was refused
by the planner (``refused.json``), nothing else is in the run, and every image the plan
made with the exact profile (bf16 weights, exact decode) has the reference's pixels.
"""

import argparse
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def load(path):
    return np.asarray(Image.open(path).convert("RGB"))


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return math.inf if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)


def ssim(a, b):
    def luma(x):
        x = torch.from_numpy(x.astype(np.float64))
        return (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2])[None, None]

    x, y = luma(a), luma(b)
    coords = torch.arange(11, dtype=torch.float64) - 5
    g = torch.exp(-coords ** 2 / (2 * 1.5 ** 2))
    g = g / g.sum()

    def blur(t):
        # The 11x11 Gaussian window is g's outer product: two 1-D passes give the same
        # values. A 2-D float64 conv2d on the CPU made a ~0.9 GiB temporary at 1024²,
        # which the process could still hold when the next image's RAM was measured
        # (docs/evidence/ram-peak).
        return F.conv2d(F.conv2d(t, g[None, None, :, None]), g[None, None, None, :])

    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mx, my = blur(x), blur(y)
    vx, vy, cxy = blur(x * x) - mx ** 2, blur(y * y) - my ** 2, blur(x * y) - mx * my
    value = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))
    return value.mean().item()


def measure(a, b):
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return {"psnr_db": round(psnr(a, b), 2), "ssim": round(ssim(a, b), 5),
            "mean_abs": round(float(diff.mean()), 3),
            "share_over_16": round(float((diff.max(axis=-1) > 16).mean()), 5)}


def grid(rows, path, height=384):
    tiles = []
    for ref, cand in rows:
        diff = np.clip(np.abs(ref.astype(np.int16) - cand.astype(np.int16)) * 4, 0, 255).astype(np.uint8)
        width = round(ref.shape[1] * height / ref.shape[0])
        parts = [Image.fromarray(x).resize((width, height), Image.LANCZOS) for x in (ref, cand, diff)]
        row = Image.new("RGB", (3 * width + 16, height), "white")
        for index, part in enumerate(parts):
            row.paste(part, (index * (width + 8), 0))
        tiles.append(row)
    sheet = Image.new("RGB", (max(t.width for t in tiles), sum(t.height + 8 for t in tiles)), "white")
    y = 0
    for tile in tiles:
        sheet.paste(tile, (0, y))
        y += tile.height + 8
    sheet.save(path)


def exact_profile(manifest):
    """True when the plan chose the exact profile: such an image must equal the reference."""
    plan = (manifest or {}).get("plan") or {}
    chosen = plan.get("profile") or {}
    return (not chosen or chosen.get("dit") == chosen.get("text") == "bf16"
            and chosen.get("decode", "exact") == "exact")


def gate(reference, candidate, rows, expect, expect_refused=()):
    """The problems of a performance run: missing, unexpected, refused, or exact but different."""
    problems = []
    measured = {row["id"]: row for row in rows}
    produced = {p.parent.name for p in candidate.glob("*/image.png")}
    refusals = {p.parent.name for p in candidate.glob("*/refused.json")}
    expect, expect_refused = list(dict.fromkeys(expect)), list(dict.fromkeys(expect_refused))
    for item in expect:
        if item not in produced:
            problems.append(f"{item}: " + ("refused by the planner" if item in refusals else "no image"))
        elif item not in measured:
            problems.append(f"{item}: no reference image")
        else:
            path = candidate / item / "manifest.json"
            manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
            if manifest is None:
                problems.append(f"{item}: no manifest")
            elif exact_profile(manifest) and not measured[item]["identical"]:
                problems.append(f"{item}: exact profile but not the reference's pixels")
    for item in expect_refused:
        if item not in refusals or item in produced:
            problems.append(f"{item}: " + ("produced an image" if item in produced else "no refusal recorded"))
    for item in sorted((produced | refusals) - set(expect) - set(expect_refused)):
        problems.append(f"{item}: not expected in this run")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--grid", type=Path, help="Write a comparison sheet (PNG)")
    parser.add_argument("--grid-items", nargs="*", help="Items for the sheet (default: first 6)")
    parser.add_argument("--expect", nargs="*", metavar="ID", help="gate: ids the run must have produced")
    parser.add_argument("--expect-refused", nargs="*", default=[], metavar="ID",
                        help="gate: ids the planner must have refused")
    args = parser.parse_args()
    rows = []
    for path in sorted(args.candidate.glob("*/image.png")):
        reference = args.reference / path.parent.name / "image.png"
        if not reference.exists():
            continue
        a, b = load(reference), load(path)
        record = {"id": path.parent.name, "size": f"{a.shape[1]}x{a.shape[0]}",
                  "identical": a.shape == b.shape and bool((a == b).all()), **measure(a, b)}
        rows.append(record)
    (args.candidate / "quality.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    by_size = {}
    for row in rows:
        by_size.setdefault(row["size"], []).append(row)
    for size, group in sorted(by_size.items()):
        finite = [r["psnr_db"] for r in group if math.isfinite(r["psnr_db"])]
        identical = len(group) - len(finite)
        print(f"{size}: n={len(group)} identical={identical} "
              f"PSNR median {statistics.median(finite) if finite else math.inf:.2f} dB "
              f"(min {min(finite) if finite else math.inf:.2f}), "
              f"SSIM median {statistics.median(r['ssim'] for r in group):.4f} "
              f"(min {min(r['ssim'] for r in group):.4f}), "
              f"pixels >16: median {statistics.median(r['share_over_16'] for r in group):.4f}")
    if args.grid:
        names = args.grid_items or [r["id"] for r in rows[:6]]
        grid([(load(args.reference / n / "image.png"), load(args.candidate / n / "image.png")) for n in names],
             args.grid)
    if args.expect is not None or args.expect_refused:
        problems = gate(args.reference, args.candidate, rows, args.expect or [], args.expect_refused)
        for problem in problems:
            print(f"FAILED {problem}")
        print(f"gate: {'ok' if not problems else f'{len(problems)} problems'} in {args.candidate}")
        sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
