"""The planner's step estimate with other measured block times (docs/int8.md, docs/compiled.md).

The planner (``budget.plan``) simulates the streaming pipeline event by event: the
resident blocks, the slots, the copies, the disk reads and the context refiner's
sync. This tool gives it a measured block time in place of the profile's fit and
reports the step and the image it predicts, for the bf16 weights and for 8-bit
weights (the FP8 files: the same bytes as INT8 weights with per-row scales). The
measured block time of an FP8 path already includes its dequantization, and an
INT8 path has none, so for both the profile's dequantization time is set to zero.

    python tools/step_estimate.py --machine logs/df11-laptop/profile.json \
        --path bf16_eager=bf16:94.9 --path w8a8_compiled=int8:43.1 --ram 32
"""

import argparse
import dataclasses
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zimage_consumer import budget  # noqa: E402


def estimate(inventory, fp8, machine, kind, block_ms, tokens, width, height, vram, ram):
    """The plan of one path: ``kind`` bf16, fp8 (dequantized at each use) or int8."""
    scale = block_ms / 1000 / machine.block_seconds(tokens)
    changed = dataclasses.replace(machine, block_a=machine.block_a * scale, block_b=machine.block_b * scale)
    if kind != "bf16":  # measured with the dequantization (fp8), or without one (int8)
        changed = dataclasses.replace(changed, dequant_Bps=float("inf"))
    weights = inventory if kind == "bf16" else inventory.mixed(dit=fp8)
    result = budget.plan(weights, changed, width, height, vram, ram, prompt_cached=True)
    seconds = result["seconds"]
    return {"kind": kind, "block_ms": block_ms, "step_s": seconds["step"], "first_step_s": seconds["first_step"],
            "denoise_s": seconds["denoise"], "total_s": seconds["total"], "bound": result["bound"],
            "resident_blocks": result["layout"]["resident_blocks"], "slots": result["layout"]["slots"],
            "cached_dit_blocks": result["layout"]["cached_dit_blocks"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--snapshot", type=Path, default=Path("models/Z-Image-Turbo"))
    parser.add_argument("--fp8-dir", type=Path, help="default: SNAPSHOT-fp8")
    parser.add_argument("--machine", type=Path, required=True)
    parser.add_argument("--size", default="1024x1024")
    parser.add_argument("--vram", type=float, default=5.5)
    parser.add_argument("--ram", type=float, default=32.0)
    parser.add_argument("--path", action="append", required=True, help="NAME=KIND:BLOCK_MS, KIND bf16, fp8 or int8")
    args = parser.parse_args(argv)
    width, height = (int(v) for v in args.size.lower().split("x"))
    inventory = budget.Inventory.from_snapshot(args.snapshot)
    fp8 = budget.fp8_inventory(args.snapshot, args.fp8_dir)
    machine = budget.Machine.load(args.machine)
    tokens = budget.dit_tokens(width, height)
    out = {"size": args.size, "tokens": tokens, "vram_gib": args.vram, "ram_gib": args.ram, "paths": {}}
    for spec in args.path:
        name, rest = spec.split("=")
        kind, block_ms = rest.split(":")
        out["paths"][name] = estimate(inventory, fp8, machine, kind, float(block_ms), tokens, width, height,
                                      args.vram, args.ram)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
