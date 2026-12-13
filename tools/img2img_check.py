"""Image to image against the original (docs/img2img.md).

    python tools/img2img_check.py reference --images DIR --out runs/img2img-reference
    python tools/img2img_check.py ours --images DIR --reference runs/img2img-reference --vram 5.5 --ram 9
    python tools/img2img_check.py encoder --images DIR --out runs/img2img-encoder
    python tools/img2img_check.py limits --images DIR --ram 14 --out runs/img2img-limits
    python tools/img2img_check.py groups --images DIR --ram 14 --out runs/img2img-groups

``reference`` runs the unmodified diffusers ``ZImageImg2ImgPipeline`` (block-level group
offload, as tools/capture.py; ``--runtime disk``: the blocks read from disk, tools/oracle.py,
where the RAM cannot hold the weights) on every case; ``ours`` runs the same cases through
``Engine.generate`` and compares the pixels: exit code 1 when an image of the exact mode
differs. ``encoder`` runs only the VAE encoder: the original's, then ours at every limit of
``LIMITS``, and compares the outputs. ``limits`` makes images at sizes where the VAE does not
fit the budget, and compares the VRAM and the host RAM of the encode and the decode with the
planner's. ``groups`` does so for the decode of text to image groups, which is the same code,
on both sides of a budget where it needs more host RAM, with the VRAM every image's latents
and prompt take then. All three: exit code 1 at a difference. ``--images`` holds the inputs of ``CASES``, such
as the images of benchmarks/corpus.json made by tools/capture.py (``<name>/image.png``).

``--dit``, ``--text`` and ``--decode`` leave the planner only that choice, to run every
profile it may choose. Nothing of the product reads them."""

import argparse
import hashlib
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
from zimage_consumer.runtime import ConsumerRuntime  # noqa: E402

CAT = "a watercolor painting of a cat wearing a red scarf"
CASES = [  # input, prompt, width, height, strength, seed
    *[("cat-1024-s42", CAT, 1024, 1024, k / 8, 42) for k in (2, 4, 5, 6, 7, 8)],
    ("portrait-512-s42", "an oil painting portrait, thick brush strokes", 512, 512, 0.6, 42),
    ("landscape-wide-s42", "the same landscape in winter, covered in snow", 1344, 768, 0.6, 7),
    ("food-1024-s42", "a pencil sketch of a plate of food", 1184, 880, 0.7, 1),  # cropped and resized
    ("cat-1024-s42", "a bronze statue of a cat in a garden", 2048, 2048, 0.6, 42),
    ("landscape-wide-s42", "the same landscape in winter, covered in snow", 1344, 768, 7 / 8, 7),
]
ENCODER_SIZES = [(512, 512), (768, 768), (1024, 1024), (1344, 768), (1536, 1536), (2032, 1712), (2048, 2048)]
LIMITS = (100, 512, 1024, 3072, 8192)  # MiB of VRAM beside the encoder's weights and its input


def encoder(args):
    """diffusers' ``Encoder.forward`` with all the VRAM, then ``decode.PlannedEncode`` at each limit."""
    from diffusers import AutoencoderKL
    from diffusers.image_processor import VaeImageProcessor
    from zimage_consumer.decode import PlannedEncode
    vae = AutoencoderKL.from_pretrained(str(args.snapshot), subfolder="vae", torch_dtype=torch.bfloat16)
    module, rows = vae.encoder.to("cuda").eval(), []
    source = img2img.open_image(args.images / "cat-1024-s42" / "image.png")
    digest = lambda tensor: hashlib.sha256(tensor.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()  # noqa: E731
    with torch.inference_mode():
        for width, height in ENCODER_SIZES:
            image = img2img.prepare(source, width, height)
            pixels = VaeImageProcessor(vae_scale_factor=16).preprocess(image).to("cuda", torch.bfloat16)
            expected = digest(module(pixels))
            for limit in LIMITS:
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                started = time.monotonic()
                planned = PlannedEncode(module)
                made = planned(pixels, limit << 20)
                torch.cuda.synchronize()
                seconds, report = time.monotonic() - started, planned.report()
                rows.append({"width": width, "height": height, "limit_MiB": limit, "original_sha256": expected,
                             "planned_sha256": digest(made), "seconds": round(seconds, 2),
                             "device_peak_MiB": report["device_peak_bytes"] >> 20,
                             "host_peak_MiB": budget.decode_host_bytes(report) >> 20})
                rows[-1]["same"] = rows[-1]["planned_sha256"] == expected
                del made, planned
                print(json.dumps(rows[-1]), flush=True)
    return rows


def limits(args):
    """One step at sizes where the VAE does not fit the budget: the VRAM limit and the host RAM
    of the encode and the decode, the planner's and the run's."""
    engine, rows, reports = Engine(args.snapshot, args.machine), [], []
    take = ConsumerRuntime.take_report
    ConsumerRuntime.take_report = lambda runtime: reports.append(take(runtime)) or reports[-1]
    engine.allowed = {role: {"bf16"} for role in engine.allowed}
    long = "a cat wearing a red scarf " * 90  # cut at 512 tokens, the longest prompt
    # At 2032x1712 the encode fits 2612 MiB; with 1 less, 849 go to host RAM. 3.12 and 3.136 GiB
    # are the two sides of it on the VAST, where the prompt's 2.5 MiB used to decide.
    for width, height, vram, mode in ((2032, 1712, 3.12, "exact"), (2032, 1712, 3.136, "exact"),
                                      (2032, 1712, 3.12, "performance"), (2032, 1712, 4, "performance"),
                                      (2048, 2048, 4, "exact"), (2048, 2048, 3, "exact"), (1024, 1024, 3, "exact")):
        budget.LOSS["tiles"] = -1000 if mode == "performance" else 1000
        image = img2img.prepare(img2img.open_image(args.images / "cat-1024-s42" / "image.png"), width, height)
        if engine.runtime is not None:
            engine.runtime.image_cache.memory.clear()
        result = engine.generate(Request(long, width, height, 42, vram, args.ram, mode, image, 1 / 8))
        phases = {p["phase"]: p for p in reports[-1]["phases"]}
        plan, config = result.plan, engine.inventory.vae_config
        cap = budget.allocator_cap(vram, engine.machine.context_bytes)
        limit = budget.vae_limit(cap, budget._encoder_bytes(config), budget._pixel_bytes(width, height)) >> 20
        encode = budget._encode_plan(config, width, height, limit)
        rows.append({"width": width, "height": height, "vram_gib": vram, "mode": mode, "profile": plan["profile"],
                     "encode": {"limit_MiB": [limit, phases["vae_encode"]["device_limit_MiB"]],
                                "host_MiB": [(encode["host_peak_bytes"] >> 20) + (encode["scratch_peak_bytes"] >> 20),
                                             phases["vae_encode"]["host_peak_MiB"]
                                             + phases["vae_encode"]["scratch_peak_MiB"]]},
                     "decode": {"limit_MiB": [budget.vae_limit(cap, engine.inventory.vae.device_bytes,
                                                               budget._latent_bytes(width, height)) >> 20,
                                              phases["vae"]["device_limit_MiB"]],
                                "host_MiB": [plan["decode_plan"]["host_peak_bytes"] + plan["decode_plan"]["scratch_peak_bytes"],
                                             phases["vae"]["host_peak_MiB"] + phases["vae"]["scratch_peak_MiB"]]},
                     "ram_peak_GiB": [round(plan["memory"]["ram_peak_MiB"] / 1024, 2), result.memory["process_rss_peak_GiB"]],
                     "gpu_peak_GiB": [vram, result.memory["gpu_peak_GiB"]]})
        # The tiled decode is planned with every tile held, so the run may have more VRAM and spill less.
        good = [rows[-1]["encode"], *([rows[-1]["decode"]] if plan["profile"]["decode"] == "exact" else [])]
        rows[-1]["same"] = (all(len(set(pair)) == 1 for phase in good for pair in phase.values())
                            and rows[-1]["decode"]["host_MiB"][1] <= rows[-1]["decode"]["host_MiB"][0])
        print(json.dumps(rows[-1]), flush=True)
    return rows


def groups(args):
    """Groups of 1024x1024 images with 512 tokens of prompt: what the allocator holds at each
    decode beside the VAE and its input (the most: the first image's), what ``budget.vae_live``
    leaves for it, the limit and the host RAM planned and run, and the pixels against the
    same image made alone."""
    engine, rows, seen = Engine(args.snapshot, args.machine), [], []
    engine.allowed = {role: {"bf16"} for role in engine.allowed}
    decode, side, ram = ConsumerRuntime.decode_exact, 1024, args.ram

    def noted(runtime, latents, record):
        live = torch.cuda.memory_allocated() - runtime.vae_unit.device_bytes - latents.nbytes
        result = decode(runtime, latents, record)
        seen.append((live, record["device_limit_MiB"], record["host_peak_MiB"] + record["scratch_peak_MiB"]))
        return result
    ConsumerRuntime.decode_exact = noted

    def host(images, vram):
        plan = budget.evaluate(engine.inventory, engine.machine, side, side, vram, 0, 0, images=images)["decode_plan"]
        return plan["host_peak_bytes"] + plan["scratch_peak_bytes"]  # MiB, in the plan
    alone = {}
    for images in (1, 2, 8):
        # The two budgets, 1 MiB apart, between which the decode moves more to host RAM.
        steps = range(2900, 1, -1)
        least = next(step for step in steps if host(images, (step - 1) / 1024) > host(images, step / 1024))
        for vram in (least / 1024, (least - 1) / 1024):
            seen.clear()
            requests = [Request(f"number {i}, " + "a cat wearing a red scarf " * 90, side, side, 42 + i, vram, ram, "exact")
                        for i in range(images)]
            results = engine.generate_group(requests)
            plan, latents = results[0].plan, budget._latent_bytes(side, side)
            limit = budget.vae_limit(budget.allocator_cap(vram, engine.machine.context_bytes),
                                     engine.inventory.vae.device_bytes, latents, images)
            for i, result in enumerate(results):
                alone.setdefault(i, result.pixels_sha256)  # image 0 alone, the others from the first group with them
            rows.append({"images": images, "vram_gib": round(vram, 4),
                         "live_MiB": [round(budget.vae_live(latents, images) / 2**20, 1), round(max(s[0] for s in seen) / 2**20, 1)],
                         "limit_MiB": [limit >> 20, sorted({s[1] for s in seen})],
                         "host_MiB": [plan["decode_plan"]["host_peak_bytes"] + plan["decode_plan"]["scratch_peak_bytes"],
                                      sorted({s[2] for s in seen})],
                         "ram_peak_GiB": [round(plan["memory"]["ram_peak_MiB"] / 1024, 2),
                                          results[-1].memory["process_rss_peak_GiB"]],
                         "pixels": all(result.pixels_sha256 == alone[i] for i, result in enumerate(results))})
            row = rows[-1]
            row["same"] = (row["pixels"] and row["live_MiB"][1] <= row["live_MiB"][0]
                           and all([pair[0]] == pair[1] for pair in (row["limit_MiB"], row["host_MiB"])))
            print(json.dumps(row), flush=True)
    return rows


def name_of(case):
    item, _, width, height, strength, seed = case
    return f"{item}-{width}x{height}-{strength:g}-s{seed}"


def psnr(a, b):
    error = np.mean((np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) ** 2)
    return math.inf if error == 0 else 10 * math.log10(255 ** 2 / error)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("which", choices=["reference", "ours", "encoder", "limits", "groups"])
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
    if args.which in ("encoder", "limits", "groups"):
        rows = {"encoder": encoder, "limits": limits, "groups": groups}[args.which](args)
        if args.out:
            (args.out / "results.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
        sys.exit(0 if all(row["same"] for row in rows) else 1)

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
