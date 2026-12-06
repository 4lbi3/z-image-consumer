"""Feasibility probe for the lossless weight codec (zimage_consumer.compress).

ratios: compressed size of every streamed unit of the transformer and of the text
encoder, computed exactly from the code lengths (CPU only, reads the weights).

gpu: encodes one transformer block, decodes it on the GPU into a buffer laid out as
the runtime's slot, compares it byte for byte with the raw bytes and times the decode.

Usage:
  compress_probe.py SNAPSHOT ratios [--component transformer|text_encoder] [--json out.json]
  compress_probe.py SNAPSHOT gpu [--block layers.15] [--repeat 20]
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

DEVICE_ALIGN = 256
MIN_NUMEL = 1 << 16
UNIT_PREFIXES = {"transformer": ("noise_refiner.", "context_refiner.", "layers."),
                 "text_encoder": ("model.layers.",)}


def round_up(value, multiple):
    return (value + multiple - 1) // multiple * multiple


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


def exact_size(tensor, threads=compress.THREADS, symbols=compress.SYMBOLS):
    """Bytes of ``compress.encode(tensor)`` without building the streams; and the exponent entropy."""
    exponent, _ = compress.split(tensor)
    n = exponent.numel()
    counts = torch.bincount(exponent, minlength=256)
    lengths = torch.tensor(compress.limited_lengths(counts.tolist()), dtype=torch.int64)
    tile = threads * symbols
    tiles = -(-n // tile)
    padded = torch.zeros(tiles * tile, dtype=torch.int64)
    padded[:n] = lengths[exponent]
    stream_bits = padded.view(tiles, symbols, threads).sum(1)
    words = int(((stream_bits + 31) // 32).sum()) + compress.PADDING_WORDS
    p = counts[counts > 0].double() / n
    entropy = float(-(p * p.log2()).sum())
    mean_length = float((counts.double() * lengths.double()).sum() / n)
    return compress.LUT_SIZE * 2 + tiles * threads * 4 + words * 4 + n, entropy, mean_length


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


def gpu(args):
    directory = args.snapshot / "transformer"
    refs = index_directory(directory)
    block = [ref for name, ref in refs.items() if name.startswith(args.block + ".")]
    handles = {}
    # Slot layout as streaming.Unit: every tensor at a 256-byte boundary, in checkpoint order.
    offset, slot_offsets = 0, {}
    for ref in block:
        offset = round_up(offset, DEVICE_ALIGN)
        slot_offsets[ref.name] = offset
        offset += ref.nbytes
    slot_bytes = offset
    reference = torch.empty(slot_bytes, dtype=torch.uint8, device="cuda")
    decoded = torch.zeros(slot_bytes, dtype=torch.uint8, device="cuda")
    encoded, raw_tensors, encode_seconds, encode_values = [], [], 0.0, 0
    for ref in block:
        tensor = load(ref, handles)
        view = reference[slot_offsets[ref.name]:slot_offsets[ref.name] + ref.nbytes]
        view.copy_(tensor.contiguous().view(-1).view(torch.uint8))
        if compressible(ref):
            started = time.perf_counter()
            c = compress.encode(tensor)
            encode_seconds += time.perf_counter() - started
            encode_values += c.numel
            encoded.append((ref, c, compress.to_device(c)))
        else:
            raw_tensors.append((ref, tensor.contiguous().view(-1).view(torch.uint8).cuda()))
    compressed_bytes = sum(c.nbytes for _, c, _ in encoded) + sum(t.numel() for _, t in raw_tensors)

    def run():
        for ref, c, (words, offsets, sm, lut) in encoded:
            out = decoded[slot_offsets[ref.name]:slot_offsets[ref.name] + ref.nbytes]
            compress.decode_into(out, words, offsets, sm, lut, c.numel)
        for ref, t in raw_tensors:
            decoded[slot_offsets[ref.name]:slot_offsets[ref.name] + ref.nbytes].copy_(t)

    torch.cuda.synchronize()
    compile_started = time.perf_counter()
    compress.kernel()
    compile_seconds = time.perf_counter() - compile_started
    run()
    torch.cuda.synchronize()
    # Byte for byte, only where tensors live (the alignment gaps are never read).
    mismatched = [ref.name for ref in block
                  if not torch.equal(decoded[slot_offsets[ref.name]:slot_offsets[ref.name] + ref.nbytes],
                                     reference[slot_offsets[ref.name]:slot_offsets[ref.name] + ref.nbytes])]
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(args.repeat):
        run()
    end.record()
    end.synchronize()
    seconds = start.elapsed_time(end) / 1000 / args.repeat
    per_tensor = []
    for ref, c, (words, offsets, sm, lut) in encoded:
        out = decoded[slot_offsets[ref.name]:slot_offsets[ref.name] + ref.nbytes]
        start.record()
        for _ in range(args.repeat):
            compress.decode_into(out, words, offsets, sm, lut, c.numel)
        end.record()
        end.synchronize()
        t = start.elapsed_time(end) / 1000 / args.repeat
        per_tensor.append({"name": ref.name, "shape": list(ref.shape), "ms": round(t * 1e3, 3),
                           "GBps_out": round(ref.nbytes / t / 1e9, 1)})
    # Plain device copy of the same bytes, for scale.
    start.record()
    for _ in range(args.repeat):
        decoded.copy_(reference)
    end.record()
    end.synchronize()
    copy_seconds = start.elapsed_time(end) / 1000 / args.repeat

    # Decoding inside the slot: compressed bytes placed at the slot's tail, tensors decoded in
    # slot order. Tensor k may be decoded in place if its output ends before its own compressed
    # bytes start. The slack is the smallest extra slot space that makes this true for all.
    order = sorted([(slot_offsets[ref.name], ref.nbytes, c.nbytes) for ref, c, _ in encoded]
                   + [(slot_offsets[ref.name], ref.nbytes, ref.nbytes) for ref, _ in raw_tensors])
    total_compressed = sum(round_up(size, DEVICE_ALIGN) for _, _, size in order)
    slack, before = 0, 0
    for out_offset, out_bytes, size in order:
        # compressed start = slot_bytes + slack - total_compressed + before >= out_offset + out_bytes
        slack = max(slack, out_offset + out_bytes - (slot_bytes - total_compressed + before))
        before += round_up(size, DEVICE_ALIGN)
    result = {"block": args.block, "tensors": len(block), "compressed_tensors": len(encoded),
              "slot_bytes": slot_bytes, "compressed_bytes": compressed_bytes,
              "ratio": round(compressed_bytes / slot_bytes, 4), "identical": not mismatched,
              "mismatched": mismatched, "nvrtc_compile_s": round(compile_seconds, 3),
              "decode_ms": round(seconds * 1e3, 3), "decode_GBps_out": round(slot_bytes / seconds / 1e9, 1),
              "device_copy_ms": round(copy_seconds * 1e3, 3),
              "cpu_encode_MBps": round(encode_values * 2 / encode_seconds / 1e6, 1),
              "in_slot_slack_bytes": slack, "separate_staging_bytes": total_compressed,
              "per_tensor": per_tensor, "device": torch.cuda.get_device_name(),
              "torch": torch.__version__}
    print(json.dumps(result, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("what", choices=("ratios", "gpu"))
    parser.add_argument("--component", choices=sorted(UNIT_PREFIXES), default="transformer")
    parser.add_argument("--block", default="layers.15")
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--json")
    args = parser.parse_args()
    (ratios if args.what == "ratios" else gpu)(args)


if __name__ == "__main__":
    main()
