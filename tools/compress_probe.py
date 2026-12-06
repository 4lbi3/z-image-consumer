"""Feasibility probe for the lossless weight codec (zimage_consumer.compress).

ratios: compressed size of every streamed unit of the transformer and of the text
encoder, computed exactly from the code lengths (CPU only, reads the weights).

(The GPU check of converted weights is tools/lossless_check.py.)

Usage:
  compress_probe.py SNAPSHOT ratios [--component transformer|text_encoder] [--json out.json]
"""

import argparse
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from safetensors import safe_open  # noqa: E402

from zimage_consumer import compress  # noqa: E402
from zimage_consumer.weights import index_directory  # noqa: E402

MIN_NUMEL = 1 << 16
UNIT_PREFIXES = {"transformer": ("noise_refiner.", "context_refiner.", "layers."),
                 "text_encoder": ("model.layers.",)}


def compressible(ref):
    return ref.dtype == torch.bfloat16 and len(ref.shape) == 2 and ref.nbytes // 2 >= MIN_NUMEL


def unit_of(name, prefixes):
    for prefix in prefixes:
        if name.startswith(prefix):
            index = name[len(prefix):].split(".")[0]
            return prefix + index
    return None


def load(ref, handles):
    if ref.path not in handles:
        handles[ref.path] = safe_open(ref.path, "pt")
    return handles[ref.path].get_tensor(ref.name)


def exact_size(tensor):
    """Bytes of ``compress.encode(tensor)`` without building the streams; and the exponent entropy."""
    exponent, _ = compress.split(tensor)
    n = exponent.numel()
    counts = torch.bincount(exponent, minlength=256)
    lengths = torch.tensor(compress.limited_lengths(counts.tolist()), dtype=torch.int64)
    tiles = -(-n // compress.TILE)
    words = -(-int((counts * lengths).sum()) // 32) + compress.PADDING_WORDS
    p = counts[counts > 0].double() / n
    entropy = float(-(p * p.log2()).sum())
    mean_length = float((counts.double() * lengths.double()).sum() / n)
    size = compress.LUT_SIZE * 2 + tiles * 8 + tiles * compress.THREADS * 2 + words * 4 + n
    return size, entropy, mean_length


def ratios(args):
    directory = args.snapshot / args.component
    refs = index_directory(directory)
    prefixes = UNIT_PREFIXES[args.component]
    units = {}
    for name, ref in refs.items():
        unit = unit_of(name, prefixes)
        if unit is not None:
            units.setdefault(unit, []).append(ref)
    handles, rows = {}, []
    totals = {"raw": 0, "compressed": 0, "values": 0, "entropy_bits": 0.0, "code_bits": 0.0}
    started = time.perf_counter()
    for unit in sorted(units, key=lambda u: (u.rsplit(".", 1)[0], int(u.rsplit(".", 1)[1]))):
        raw = compressed = 0
        tensors = {}
        for ref in units[unit]:
            raw += ref.nbytes
            if compressible(ref):
                size, entropy, mean_length = exact_size(load(ref, handles))
                n = ref.nbytes // 2
                compressed += size
                totals["values"] += n
                totals["entropy_bits"] += entropy * n
                totals["code_bits"] += mean_length * n
                tensors[ref.name] = {"shape": list(ref.shape), "ratio": round(size / ref.nbytes, 4),
                                     "entropy": round(entropy, 3), "code_bits": round(mean_length, 3)}
            else:
                compressed += ref.nbytes
        totals["raw"] += raw
        totals["compressed"] += compressed
        rows.append({"unit": unit, "raw": raw, "compressed": compressed, "ratio": round(compressed / raw, 4),
                     "tensors": tensors})
        print(f"{unit:24s} {raw / 2**20:8.1f} MiB -> {compressed / 2**20:8.1f} MiB  {compressed / raw:.4f}",
              flush=True)
    summary = {"component": args.component, "units": len(rows), "raw_bytes": totals["raw"],
               "compressed_bytes": totals["compressed"], "ratio": round(totals["compressed"] / totals["raw"], 4),
               "mean_exponent_entropy_bits": round(totals["entropy_bits"] / totals["values"], 3),
               "mean_code_bits": round(totals["code_bits"] / totals["values"], 3),
               "max_unit_compressed": max(r["compressed"] for r in rows),
               "max_unit_raw": max(r["raw"] for r in rows),
               "seconds": round(time.perf_counter() - started, 1)}
    print(json.dumps(summary, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps({"summary": summary, "units": rows}, indent=1), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("what", choices=("ratios",))
    parser.add_argument("--component", choices=sorted(UNIT_PREFIXES), default="transformer")
    parser.add_argument("--json")
    args = parser.parse_args()
    ratios(args)


if __name__ == "__main__":
    main()
