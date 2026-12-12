"""Image to image against the original (docs/img2img.md).

    python tools/img2img_check.py reference --images DIR --out runs/img2img-reference
    python tools/img2img_check.py ours --images DIR --reference runs/img2img-reference --vram 5.5 --ram 9

``reference`` runs the unmodified diffusers ``ZImageImg2ImgPipeline`` (block-level group
offload, as tools/capture.py; ``--runtime disk``: the blocks read from disk, tools/oracle.py,
where the RAM cannot hold the weights) on every case; ``ours`` runs the same cases through
``Engine.generate`` and compares the pixels: exit code 1 when an image of the exact mode
differs. ``--images`` holds the inputs of ``CASES``, such as the images of
benchmarks/corpus.json made by tools/capture.py (``<name>/image.png``).

``--dit``, ``--text`` and ``--decode`` leave the planner only that choice, to run every
profile it may choose. Nothing of the product reads them."""

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import start_temperature  # noqa: E402
from zimage_consumer import budget, img2img  # noqa: E402
from zimage_consumer.engine import GUIDANCE, STEPS, Engine, Request, generator, pixels_sha256  # noqa: E402

CAT = "a watercolor painting of a cat wearing a red scarf"
CASES = [  # input, prompt, width, height, strength, seed
    *[("cat-1024-s42", CAT, 1024, 1024, k / 8, 42) for k in (2, 4, 5, 6, 7, 8)],
    ("portrait-512-s42", "an oil painting portrait, thick brush strokes", 512, 512, 0.6, 42),
    ("landscape-wide-s42", "the same landscape in winter, covered in snow", 1344, 768, 0.6, 7),
    ("food-1024-s42", "a pencil sketch of a plate of food", 1184, 880, 0.7, 1),  # cropped and resized
    ("cat-1024-s42", "a bronze statue of a cat in a garden", 2048, 2048, 0.6, 42),
    ("landscape-wide-s42", "the same landscape in winter, covered in snow", 1344, 768, 7 / 8, 7),
]


def name_of(case):
    item, _, width, height, strength, seed = case
    return f"{item}-{width}x{height}-{strength:g}-s{seed}"


def psnr(a, b):
    error = np.mean((np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) ** 2)
    return math.inf if error == 0 else 10 * math.log10(255 ** 2 / error)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("which", choices=["reference", "ours"])
    parser.add_argument("--snapshot", type=Path, default=Path("models/Z-Image-Turbo"))
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="the output of the reference run, to compare with")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--runtime", default="group", choices=["group", "disk"], help="reference: where the weights wait")
    parser.add_argument("--cases", default="", help="only the cases whose name contains one of these (commas between)")
    parser.add_argument("--machine", type=Path, default=Path("profile.json"))
    parser.add_argument("--convrot-dir", type=Path, help="the directory that holds transformer/")
    parser.add_argument("--fp8-dir", type=Path)
    parser.add_argument("--mode", default="exact", choices=["exact", "performance"])
    parser.add_argument("--vram", type=float, default=5.5)
    parser.add_argument("--ram", type=float, default=9.0)
    parser.add_argument("--dit", choices=["bf16", "lossless", "fp8", "convrot"], help="only this transformer")
    parser.add_argument("--text", choices=["bf16", "lossless", "fp8"], help="only this text encoder")
    parser.add_argument("--decode", choices=["exact", "tiles"], help="performance: only this decode, above 1024x1024")
    parser.add_argument("--start-temp", type=int, help="start each case with the GPU at this temperature, in °C "
                                                       "(tools/start_temperature.py): for times on a laptop")
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)

    if args.which == "reference":
        from diffusers import ZImageImg2ImgPipeline
        if args.runtime == "disk":
            import oracle
            pipe = oracle.load(args.snapshot, args.snapshot.with_name(args.snapshot.name + "-offload"))
            pipe = ZImageImg2ImgPipeline(**pipe.components)
        else:
            pipe = ZImageImg2ImgPipeline.from_pretrained(str(args.snapshot), torch_dtype=torch.bfloat16)
            pipe.enable_group_offload(onload_device=torch.device("cuda"), offload_type="block_level",
                                      num_blocks_per_group=1, use_stream=True)
    else:
        engine = Engine(args.snapshot, args.machine, fp8_dir=args.fp8_dir, convrot_dir=args.convrot_dir)
        if args.mode == "performance":
            engine.warm_compiled()  # ConvRot's graph, as the server loads it at its start
        for role, kind in (("dit", args.dit), ("text", args.text)):
            if kind:
                if kind not in engine.allowed[role]:
                    parser.error(f"--{role} {kind}: not installed, or not usable here")
                engine.allowed[role] = {kind}
        if args.decode:
            budget.LOSS["tiles"] = -1000 if args.decode == "tiles" else 1000
    results, differ = {}, 0
    for case in CASES:
        name = name_of(case)
        if not any(part in name for part in args.cases.split(",")):
            continue
        item, prompt, width, height, strength, seed = case
        image = img2img.prepare(img2img.open_image(args.images / item / "image.png"), width, height)
        start_temp = start_temperature.reach(args.start_temp) if args.start_temp else None
        started = time.monotonic()
        if args.which == "reference":
            with torch.inference_mode():
                made = pipe(prompt=prompt, image=image, strength=strength, height=height, width=width,
                            num_inference_steps=STEPS, guidance_scale=GUIDANCE, generator=generator(seed)).images[0]
            record = {"pixels_sha256": pixels_sha256(made)}
        else:
            result = engine.generate(Request(prompt, width, height, seed, args.vram, args.ram, args.mode, image, strength))
            made, record = result.image, result.metadata()
        record["wall_seconds"] = round(time.monotonic() - started, 2)
        if start_temp is not None:
            record["gpu_celsius"] = [start_temp, start_temperature.gpu_temperature()]
        line = f"{name}: {record['wall_seconds']} s"
        if args.which == "ours":
            line += (f" {record['seconds']} planned {record['predicted_seconds']} {record['profile']}"
                     f" memory {record['memory']}")
        if args.reference:
            from PIL import Image
            with Image.open(args.reference / f"{name}.png") as original:
                record["psnr"] = round(psnr(made, original.convert("RGB")), 2)
            record["same"] = record["pixels_sha256"] == pixels_sha256(Image.open(args.reference / f"{name}.png"))
            differ += not record["same"]
            line += " IDENTICAL" if record["same"] else f" differs, {record['psnr']} dB"
        print(line, flush=True)
        if args.out:
            made.save(args.out / f"{name}.png")
        results[name] = record
    if args.out:
        (args.out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    if args.reference and args.mode == "exact":
        sys.exit(1 if differ else 0)


if __name__ == "__main__":
    main()
