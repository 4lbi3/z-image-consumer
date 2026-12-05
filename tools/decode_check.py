"""Decode saved latents with one VAE decode method and compare with the original.

The latents come from ``capture.py --save-tensors`` runs (``vae.decode_input``),
the expected output from the reference runs' manifests (``vae.decode_output``,
SHA-256 of the bf16 tensor). Only the decoder runs, so a method can be tried at
many VRAM limits in minutes.

usage: decode_check.py SNAPSHOT --latents RUN [RUN ...] --reference RUN [RUN ...]
                       --method reference|pool|planned|tiles --limit-gib 0.8 2 4 ...

``tiles`` (the performance mode's decode) is compared with diffusers' own tiled
decode of the same latents, run first on the GPU without a limit.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from zimage_consumer.overflow import OverflowPool  # noqa: E402
from zimage_consumer.decode import PlannedDecode, combine_reports  # noqa: E402

# Methods: ``reference`` the decoder as diffusers runs it (no limit), ``pool`` the
# overflow pool of overflow.py (the earlier exact decode), ``planned`` decode.py,
# ``tiles`` diffusers' tiled decode with every tile decoded by decode.py.


def planned_tiles(vae, planned, latents, limit):
    """diffusers' tiled decode with each decoder call made by the planned decode."""
    reports = []

    def forward(z, *args, **kwargs):
        out = planned(z, max(0, limit - (torch.cuda.memory_allocated() - base)))
        reports.append(planned.report())
        return out

    base = torch.cuda.memory_allocated()
    vae.decoder.forward = forward
    try:
        output = vae.decode(latents).sample  # tiles only above one tile, as the runtime
    finally:
        del vae.decoder.forward
    return output, {"tiles": len(reports), **combine_reports(reports)}


def sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()).hexdigest()


def items(latent_runs, reference_runs):
    references = {}
    for run in reference_runs:
        for manifest in Path(run).glob("*/manifest.json"):
            references[manifest.parent.name] = json.loads(manifest.read_text())["tensors"]["vae.decode_output"]
    for run in latent_runs:
        for path in sorted([*Path(run).glob("*/latents.pt"), *Path(run).glob("*/tensors.pt")]):
            name = path.parent.name
            if name in references:
                yield name, path, references[name]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--latents", nargs="+", required=True)
    parser.add_argument("--reference", nargs="+", required=True)
    parser.add_argument("--method", choices=["reference", "pool", "planned", "tiles"], default="planned")
    parser.add_argument("--limit-gib", type=float, nargs="+", default=[100.0],
                        help="VRAM for the decode's tensors, beside the decoder weights")
    parser.add_argument("--items", nargs="*")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--json", type=Path, help="append one JSON line per decode")
    parser.add_argument("--profile", action="store_true", help="planned: time every operation (in --json)")
    args = parser.parse_args()

    torch.cuda.memory._set_allocator_settings("expandable_segments:True")  # as the runtime
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(args.snapshot, subfolder="vae", torch_dtype=torch.bfloat16)
    decoder = vae.decoder.to("cuda").eval()
    pool = OverflowPool() if args.method == "pool" else None
    planned = PlannedDecode(decoder) if args.method in ("planned", "tiles") else None
    if args.method == "tiles":
        vae.enable_tiling()
    if planned:
        planned.profile = args.profile
    failures = decodes = 0
    seen = set()
    for name, path, expected in items(args.latents, args.reference):
        if args.items and name not in args.items:
            continue
        if name in seen:
            continue  # the same latents in two runs: decoded once
        seen.add(name)
        latents = torch.load(path)["vae.decode_input"].to("cuda")
        if args.method == "tiles":  # the expected bits: diffusers' tiled decode as it is
            with torch.inference_mode():
                expected = {"sha256": sha(vae.decode(latents).sample)}
            torch.cuda.empty_cache()
        for limit_gib in args.limit_gib:
            limit = int(limit_gib * 2**30)
            for repeat in range(args.repeat):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                torch.cuda.synchronize()
                started = time.perf_counter()
                with torch.inference_mode():
                    if args.method == "reference":
                        output = decoder(latents)
                        report = {}
                    elif args.method == "tiles":
                        total = torch.cuda.get_device_properties(0).total_memory
                        planned.cap_fraction = min(1.0, (base + limit) / total)
                        torch.cuda.set_per_process_memory_fraction(planned.cap_fraction)
                        try:
                            output, report = planned_tiles(vae, planned, latents, limit)
                        finally:
                            torch.cuda.set_per_process_memory_fraction(1.0)
                    elif args.method == "pool":
                        output = pool.run(limit, lambda: decoder(latents))
                        report = pool.report()
                    else:
                        # VRAM cap as under a budget: a workspace that did not fit would
                        # make cuDNN choose another algorithm, and the bits would change.
                        total = torch.cuda.get_device_properties(0).total_memory
                        planned.cap_fraction = min(1.0, (base + limit) / total)
                        torch.cuda.set_per_process_memory_fraction(planned.cap_fraction)
                        try:
                            output = planned(latents, limit)
                        finally:
                            torch.cuda.set_per_process_memory_fraction(1.0)
                        report = planned.report()
                torch.cuda.synchronize()
                seconds = time.perf_counter() - started
                peak = (torch.cuda.max_memory_allocated() - base) / 2**30
                digest = sha(output)
                same = digest == expected["sha256"]
                decodes += 1
                failures += not same
                line = {"item": name, "pixels": latents.shape[-1] * latents.shape[-2] * 64,
                        "method": args.method, "limit_gib": limit_gib, "seconds": round(seconds, 2),
                        "equal": same, "peak_allocated_gib": round(peak, 2), **report}
                print(json.dumps(line), flush=True)
                if planned and args.profile:
                    line["ops"] = planned.log
                if args.json:
                    with open(args.json, "a") as f:
                        f.write(json.dumps(line) + "\n")
                del output
    missing = sorted(set(args.items or ()) - seen)
    print(f"{decodes} decodes, {failures} differ from the reference"
          + (f"; no latents or no reference for {missing}" if missing else ""))
    sys.exit(1 if failures or missing or decodes == 0 else 0)


if __name__ == "__main__":
    main()
