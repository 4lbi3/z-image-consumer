"""Image to image's times, through ``Engine.generate`` (docs/img2img.md).

    python tools/img2img_speed.py budgets    --images DIR --out FILE.json [--text-to-image]
    python tools/img2img_speed.py encoded    --images DIR --out FILE.json
    python tools/img2img_speed.py step-cache --images DIR --out FILE.json

``budgets``: a row of VRAM budgets in both modes, a new prompt at every image; the first
image at each budget is not counted (it fills the RAM cache). ``encoded``: the same image
with the input image's encoding kept from another seed's image (``runtime.ImageCache``) and
without it, at several seeds and strengths: exit code 1 when a pixel differs. ``step-cache``: the step cache, which
the planner never takes for image to image: ConvRot with every step skipped in turn, against
the exact mode. ``--images`` is the directory of tools/img2img_check.py."""

import argparse
import json
from pathlib import Path
import statistics
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from img2img_check import CAT  # noqa: E402
from quality import psnr, ssim  # noqa: E402
from zimage_consumer import img2img  # noqa: E402
from zimage_consumer.engine import STEPS, Engine, Request  # noqa: E402

INPUTS = [("cat-1024-s42", CAT),
          ("portrait-1024-s42", "an oil painting portrait, thick brush strokes"),
          ("landscape-1024-s42", "the same landscape in winter, covered in snow"),
          ("food-1024-s42", "a bowl of tomato soup with basil leaves, overhead shot"),
          ("neon_sign-1024-s42", "the same street in daylight, a blue neon sign that reads \"CLOSED\"")]
THINGS = ("red scarf", "green hat", "blue ribbon", "golden crown", "pair of glasses", "flower garland")


def open_engine(args):
    engine = Engine(args.snapshot, args.machine, fp8_dir=args.fp8_dir, convrot_dir=args.convrot_dir)
    engine.warm_compiled()
    return engine


def source(args, name, size=1024):
    return img2img.prepare(img2img.open_image(args.images / name / "image.png"), size, size)


def budgets(args):
    engine, image, rows, number = open_engine(args), source(args, "cat-1024-s42", args.size), [], 0
    for mode in args.modes.split(","):
        for vram in args.vram:
            kept = []
            for index in range(args.repeats + 1):
                number += 1
                prompt = f"a cat wearing a {THINGS[number % len(THINGS)]}, picture number {number}"
                kept.append(engine.generate(Request(prompt, args.size, args.size, number, vram, args.ram, mode,
                                                    None if args.text_to_image else image, args.strength)))
            last, kept = kept[-1], kept[1:]
            rows.append({"mode": mode, "vram_gib": vram, "ram_gib": args.ram, "size": args.size,
                         "image": not args.text_to_image, "steps": last.request.steps, "profile": last.plan["profile"],
                         "resident_blocks": last.plan["layout"]["resident_blocks"],
                         "seconds": statistics.median(r.seconds["total"] for r in kept),
                         "phases": {k: statistics.median(r.seconds[k] for r in kept)
                                    for k in ("encode", "denoise", "decode")},
                         "all": [r.seconds["total"] for r in kept], "planned": last.plan["seconds"]["total"],
                         "gpu_peak_GiB": max(r.memory["gpu_peak_GiB"] for r in kept),
                         "process_rss_peak_GiB": max(r.memory["process_rss_peak_GiB"] for r in kept)})
            print(json.dumps(rows[-1]), flush=True)
    return rows, True


def encoded(args):
    engine, rows = open_engine(args), []
    for mode in ("exact", "performance"):
        for name, prompt in INPUTS[:3]:
            image = source(args, name)
            for seed, strength in ((1, 0.5), (2, 0.5), (1, 0.75), (3, 1.0)):
                def make(seed, clear):
                    if clear and engine.runtime is not None:
                        engine.runtime.image_cache.memory.clear()
                    return engine.generate(Request(prompt, 1024, 1024, seed, 5.5, args.ram, mode, image, strength))

                # The encoding kept is another seed's: a seed kept with it would show.
                new = make(seed, True)
                make(seed + 100, True)
                kept = make(seed, False)
                rows.append({"mode": mode, "image": name, "seed": seed, "encoded_with_seed": seed + 100,
                             "strength": strength, "reused": kept.plan["seconds"]["encode"] == 0,
                             "same": new.pixels_sha256 == kept.pixels_sha256, "pixels_sha256": kept.pixels_sha256,
                             "encoded": {"seconds": new.seconds, "planned": new.plan["seconds"]["total"]},
                             "kept": {"seconds": kept.seconds, "planned": kept.plan["seconds"]["total"]}})
                print(json.dumps(rows[-1]), flush=True)
    return rows, all(row["same"] and row["reused"] for row in rows)


def step_cache(args):
    engine, rows = open_engine(args), []
    installed, admitted, skip = dict(engine.allowed), engine._admitted, []

    def with_skip(*arguments, **options):
        plan = admitted(*arguments, **options)
        if skip:
            plan["profile"]["step_cache"] = list(skip)
        return plan

    engine._admitted = with_skip
    cases = [(name, prompt, seed, steps) for name, prompt in INPUTS for seed in (1, 2) for steps in (5, 6, 7, 8)]

    def make(case, mode):
        name, prompt, seed, steps = case
        return engine.generate(Request(prompt, 1024, 1024, seed, 5.5, args.ram, mode, source(args, name), steps / STEPS))

    exact = {case: np.asarray(make(case, "exact").image) for case in cases}
    engine.allowed = {"dit": {"convrot"}, "text": installed["text"] & {"bf16"}}
    make(cases[0], "performance")  # the change of weights is not timed
    for case in cases:
        name, _, seed, steps = case
        for skipped in (None, *range(2, steps + 1)):
            skip[:] = [skipped] if skipped else []
            result = make(case, "performance")
            made = np.asarray(result.image)
            rows.append({"image": name, "seed": seed, "steps": steps, "skipped": skipped,
                         "psnr": round(float(psnr(exact[case], made)), 2), "ssim": round(float(ssim(exact[case], made)), 4),
                         "seconds": result.seconds["total"],
                         "transformer": round(result.seconds["denoise"] + result.seconds["decode"], 2)})
            if args.pictures:
                args.pictures.mkdir(parents=True, exist_ok=True)
                result.image.save(args.pictures / f"{name}-s{seed}-{steps}-{skipped or 'none'}.png")
            print(json.dumps(rows[-1]), flush=True)
    for steps in (5, 6, 7, 8):
        for skipped in (None, *range(2, steps + 1)):
            group = [r for r in rows if (r["steps"], r["skipped"]) == (steps, skipped)]
            print(steps, skipped, *(f"{key} {statistics.mean(r[key] for r in group):.4g} (worst {min(r[key] for r in group):.4g})"
                                    for key in ("psnr", "ssim")), f"{statistics.median(r['seconds'] for r in group)} s")
    return rows, True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("which", choices=["budgets", "encoded", "step-cache"])
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, default=Path("models/Z-Image-Turbo"))
    parser.add_argument("--machine", type=Path, default=Path("profile.json"))
    parser.add_argument("--fp8-dir", type=Path)
    parser.add_argument("--convrot-dir", type=Path, help="the directory that holds transformer/")
    parser.add_argument("--ram", type=float, default=8.0)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--strength", type=float, default=img2img.STRENGTH)
    parser.add_argument("--vram", type=float, nargs="+", default=[3, 3.5, 4, 4.5, 5, 5.5], help="budgets: the row")
    parser.add_argument("--modes", default="performance,exact", help="budgets")
    parser.add_argument("--repeats", type=int, default=3, help="budgets: images counted at each")
    parser.add_argument("--text-to-image", action="store_true", help="budgets: without the input image")
    parser.add_argument("--pictures", type=Path, help="step-cache: save the images here")
    args = parser.parse_args()
    rows, good = {"budgets": budgets, "encoded": encoded, "step-cache": step_cache}[args.which](args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
