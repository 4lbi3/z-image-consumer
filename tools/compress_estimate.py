"""Phase 2 estimate: what lossless compression would save, with the planner's time model.

Builds a compressed variant of the weight inventory from the exact compressed size of
every unit (``compress_probe.py ratios --json``), then asks ``budget.plan`` (exact
mode) for the best configuration under each budget, with and without compression.

Model of the compressed path (no runtime code yet):
* disk reads, RAM cache and host-to-device copies move the compressed bytes;
* every streamed unit is decoded on the GPU into its bf16 slot before its block runs:
  ``raw bytes / --decode-GBps`` added to its compute (measured: the decode overlaps
  little with the compute stream);
* each streaming slot is larger by the unit's largest compressed tensor, so the
  compressed bytes fit at its tail and are decoded in place: modelled as a fixed
  ``SLOTS * slack`` of VRAM (the planner's ``work_bytes``; FP8 dequantization, the
  other user of that field, is off in exact mode);
* resident blocks are kept decoded (bf16), as today.

Usage: compress_estimate.py SNAPSHOT MACHINE.json --transformer ratios-transformer.json
       [--text ratios-text.json] [--sizes 512x512 1024x1024] [--vram 3 4 5.5] [--ram 4 6 8 12 16]
"""

import argparse
import copy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zimage_consumer import budget  # noqa: E402

FILE_ALIGN = 4096


def compressed_units(path, prefix):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    units = {}
    for row in data["units"]:
        largest = max((t["ratio"] * 2 * t["shape"][0] * t["shape"][1] for t in row["tensors"].values()), default=0)
        units[prefix + row["unit"].removeprefix("model.")] = (row["compressed"], row["raw"], int(largest))
    return units


def compress_inventory(inventory, units):
    """A copy of ``inventory`` whose units listed in ``units`` move compressed bytes."""
    inventory = copy.deepcopy(inventory)
    raw_of = {}
    for item in inventory.text + inventory.dit + inventory.refiners:
        if item.name in units:
            compressed, raw, slack = units[item.name]
            item.host_bytes = (compressed + FILE_ALIGN - 1) // FILE_ALIGN * FILE_ALIGN
            item.work_bytes = budget.SLOTS * slack
            raw_of[item.host_bytes] = raw
    return inventory, raw_of


def patched_simulate(raw_of, decode_Bps):
    original = budget.simulate

    def simulate(units, slots, machine, steps=1, staging=budget.STAGING):
        units = [(where, nbytes, seconds + (raw_of[nbytes] / decode_Bps
                                             if where != "resident" and nbytes in raw_of else 0.0))
                 for where, nbytes, seconds in units]
        return original(units, slots, machine, steps=steps, staging=staging)
    return original, simulate


def run_plan(inventory, machine, size, vram, ram, raw_of=None, decode_Bps=None):
    width, height = map(int, size.split("x"))
    original = budget.simulate
    if raw_of:
        _, budget.simulate = patched_simulate(raw_of, decode_Bps)
    try:
        result = budget.plan(inventory, machine, width, height, vram, ram)
    except budget.Infeasible as error:
        return None, str(error)
    finally:
        budget.simulate = original
    return result, None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("snapshot")
    parser.add_argument("machine")
    parser.add_argument("--transformer", required=True)
    parser.add_argument("--text")
    parser.add_argument("--sizes", nargs="+", default=["512x512", "1024x1024"])
    parser.add_argument("--vram", nargs="+", type=float, default=[3.0, 4.0, 5.5])
    parser.add_argument("--ram", nargs="+", type=float, default=[4, 6, 8, 12, 16])
    parser.add_argument("--decode-GBps", type=float, default=70.0, help="bf16 bytes written per second")
    parser.add_argument("--disk-GBps", type=float, help="override the profile's disk speed")
    parser.add_argument("--json")
    args = parser.parse_args()
    machine = budget.Machine.load(args.machine)
    machine.dequant_Bps = float("inf")  # work_bytes carries the slot slack here, not FP8 work
    if args.disk_GBps:
        machine.disk_Bps = args.disk_GBps * 1e9
    base = budget.Inventory.from_snapshot(args.snapshot)
    units = compressed_units(args.transformer, "dit.")
    variants = {"dit": compress_inventory(base, units)}
    if args.text:
        units_all = {**units, **compressed_units(args.text, "text.")}
        variants["dit+text"] = compress_inventory(base, units_all)
    decode_Bps = args.decode_GBps * 1e9
    rows = []
    print(f"machine {machine.name}: disk {machine.disk_Bps / 1e9:.2f} GB/s, h2d {machine.h2d_Bps / 1e9:.2f} GB/s, "
          f"decode {args.decode_GBps:.0f} GB/s")
    header = f"{'size':>9} {'VRAM':>5} {'RAM':>4} | {'bf16':>14} |" + "".join(
        f" {name:>22} |" for name in variants)
    print(header)
    for size in args.sizes:
        for vram in args.vram:
            for ram in args.ram:
                result, refusal = run_plan(base, machine, size, vram, ram)
                row = {"size": size, "vram": vram, "ram": ram,
                       "bf16": summary(result, refusal)}
                cells = [cell(row["bf16"])]
                for name, (inventory, raw_of) in variants.items():
                    r, why = run_plan(inventory, machine, size, vram, ram, raw_of, decode_Bps)
                    row[name] = summary(r, why)
                    gain = ""
                    if r and result:
                        gain = f" {100 * (r['seconds']['total'] / result['seconds']['total'] - 1):+.0f}%"
                    cells.append(cell(row[name]) + gain)
                rows.append(row)
                print(f"{size:>9} {vram:5.1f} {ram:4.0f} | " + " | ".join(f"{c:>14}" if i == 0 else f"{c:>22}"
                                                                         for i, c in enumerate(cells)) + " |")
    if args.json:
        Path(args.json).write_text(json.dumps({"machine": machine.name, "decode_GBps": args.decode_GBps,
                                               "rows": rows}, indent=1), encoding="utf-8")


def summary(result, refusal):
    if result is None:
        return {"refused": refusal}
    layout, seconds = result["layout"], result["seconds"]
    return {"total": seconds["total"], "step": seconds["step"], "encode": seconds["encode"],
            "resident": layout["resident_blocks"], "slots": layout["slots"],
            "cached_dit": layout["cached_dit_blocks"], "cached_text": layout["cached_text_layers"],
            "bound": result["bound"]}


def cell(s):
    if "refused" in s:
        return "refused"
    return f"{s['total']:5.1f}s r{s['resident']} c{s['cached_dit']}/{s['cached_text']}"


if __name__ == "__main__":
    main()
