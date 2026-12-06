"""Write a compressed copy of the transformer or text encoder weights (exact).

Every bf16 matrix of at least 65536 values inside a repeated block (``layers.``,
``noise_refiner.``, ``context_refiner.`` for the transformer; ``model.layers.`` for
the text encoder) is stored compressed (``zimage_consumer/compress.py``): five
tensors ``<name>.lossless.<part>`` in place of ``<name>``. Everything else is stored
as it is. At run time the runtime decodes them on the GPU into the same bytes.

Every compressed tensor is decoded again here, on the CPU, and compared with its
source before it is written: ``CONVERSION_LOSSLESS.json`` records the format, the
SHA-256 of every source tensor and of its decoded bytes (equal, or the conversion
stops), and the SHA-256 of the stored parts. It is removed first and written last,
so its presence means a complete conversion (``lossless_component``). Shards keep
their names and are written under another name, then renamed when whole. Each
tensor's parts follow one another in the file, in the source's order, so a block is
still read in one span.

Usage: convert_lossless.py SNAPSHOT [OUTPUT] --component transformer|text_encoder
       (OUTPUT defaults to SNAPSHOT-lossless)
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zimage_consumer import compress  # noqa: E402
from zimage_consumer.weights import read_header  # noqa: E402

BLOCK_PREFIXES = {"transformer": ("layers.", "noise_refiner.", "context_refiner."),
                  "text_encoder": ("model.layers.",)}
MARKER = "CONVERSION_LOSSLESS.json"
SAFETENSORS_DTYPES = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32", torch.int64: "I64",
                      torch.int32: "I32", torch.int16: "I16", torch.uint8: "U8", torch.float8_e4m3fn: "F8_E4M3"}
PLACEHOLDER = 10 ** 13 - 1  # wider than any offset or size written, for the header's reserved length


def sha256(tensor):
    return hashlib.sha256(tensor.contiguous().view(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def read_tensor(handle, ref):
    handle.seek(ref.offset)
    data = bytearray(handle.read(ref.nbytes))
    if len(data) != ref.nbytes:
        raise OSError(f"{ref.name}: short read")
    return torch.frombuffer(data, dtype=ref.dtype).view(ref.shape) if ref.nbytes else torch.empty(ref.shape,
                                                                                                    dtype=ref.dtype)


def header_bytes(entries, metadata):
    """The safetensors header for ``entries`` [(name, dtype, shape, nbytes)], data in that order."""
    header, position = {"__metadata__": metadata}, 0
    for name, dtype, shape, nbytes in entries:
        header[name] = {"dtype": SAFETENSORS_DTYPES[dtype], "shape": list(shape),
                        "data_offsets": [position, position + nbytes]}
        position += nbytes
    return json.dumps(header, separators=(",", ":")).encode()


class ShardWriter:
    """Writes a safetensors file tensor by tensor: the header's room is reserved first,
    from the names and the widest possible numbers, and filled in at the end."""

    def __init__(self, path, planned, metadata):
        self.path, self.metadata = path, metadata
        widest = [(name, torch.uint8, [PLACEHOLDER] * max(1, len(shape)), PLACEHOLDER) for name, shape in planned]
        self.room = -(-len(header_bytes(widest, metadata)) // 8) * 8
        self.handle = open(path, "wb")
        self.handle.write(b"\0" * (8 + self.room))
        self.entries = []

    def add(self, name, tensor):
        data = tensor.contiguous().view(-1).view(torch.uint8).numpy()
        self.handle.write(memoryview(data))
        self.entries.append((name, tensor.dtype, tuple(tensor.shape), data.nbytes))

    def close(self):
        header = header_bytes(self.entries, self.metadata)
        if len(header) > self.room:
            raise AssertionError(f"header of {len(header)} bytes, {self.room} reserved")
        self.handle.seek(0)
        self.handle.write(self.room.to_bytes(8, "little") + header + b" " * (self.room - len(header)))
        self.handle.flush()
        os.fsync(self.handle.fileno())
        self.handle.close()


def convert_shard(shard, target, prefixes, record, weight_map):
    refs = sorted(read_header(shard).values(), key=lambda r: r.offset)
    planned = []
    for ref in refs:
        if compress.compressible(ref.name, ref.dtype, ref.shape, prefixes):
            planned += [(ref.name + compress.SUFFIX + part, ref.shape if part == "sm" else (0,))
                        for part in compress.PARTS]
        else:
            planned.append((ref.name, ref.shape))
    partial = target / (shard.name + ".part")
    writer = ShardWriter(partial, planned, {"format": "pt", "lossless": compress.FORMAT})
    written = 0
    try:
        with open(shard, "rb") as handle:
            for ref in refs:
                tensor = read_tensor(handle, ref)
                entry = record["tensors"].setdefault(ref.name, {})
                entry["source_sha256"] = sha256(tensor)
                if not compress.compressible(ref.name, ref.dtype, ref.shape, prefixes):
                    writer.add(ref.name, tensor)
                    weight_map[ref.name] = shard.name
                    written += ref.nbytes
                    continue
                packed = compress.encode(tensor)
                decoded = compress.to_bf16(compress.decode_cpu(packed), ref.shape)
                entry["decoded_sha256"] = sha256(decoded)
                if entry["decoded_sha256"] != entry["source_sha256"]:
                    raise AssertionError(f"{ref.name}: the decoded tensor differs from its source")
                digest = hashlib.sha256()
                for part, value in packed.parts().items():
                    writer.add(ref.name + compress.SUFFIX + part, value)
                    weight_map[ref.name + compress.SUFFIX + part] = shard.name
                    digest.update(value.contiguous().view(-1).view(torch.uint8).numpy().tobytes())
                entry.update({"parts_sha256": digest.hexdigest(), "bytes": ref.nbytes, "stored": packed.nbytes})
                written += packed.nbytes
    finally:
        writer.close()
    read_header(partial)  # the file is a valid safetensors file with every byte
    partial.replace(target / shard.name)
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--component", choices=sorted(BLOCK_PREFIXES), required=True)
    parser.add_argument("--keep-free-gib", type=float, default=1.0,
                        help="stop before a shard that would leave less free disk space than this")
    args = parser.parse_args()
    output = args.output or Path(str(args.snapshot) + "-lossless")
    source = args.snapshot / args.component
    target = output / args.component
    shards = sorted(source.glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"no safetensors files in {source}")
    target.mkdir(parents=True, exist_ok=True)
    marker = target / MARKER
    marker.unlink(missing_ok=True)  # incomplete from here until the end
    for path in source.iterdir():
        if path.suffix != ".safetensors" and not path.name.endswith(".index.json"):
            shutil.copy2(path, target / path.name)

    prefixes = BLOCK_PREFIXES[args.component]
    record = {"source": str(source), "format": compress.FORMAT,
              "layout": {"threads": compress.THREADS, "groups": compress.GROUPS, "group": compress.GROUP,
                         "max_code_bits": compress.MAX_CODE_BITS},
              "compressed": "bf16 matrices of at least 65536 values in " + ", ".join(prefixes),
              "torch": torch.__version__, "tensors": {}}
    weight_map, total, source_total, started = {}, 0, 0, time.perf_counter()
    for shard in shards:
        size = shard.stat().st_size
        free = shutil.disk_usage(target).free
        if free - size < args.keep_free_gib * 2**30:
            raise SystemExit(f"{shard.name}: {free / 2**30:.1f} GiB free, the shard may need up to "
                             f"{size / 2**30:.1f} GiB and {args.keep_free_gib:g} GiB must stay free")
        shard_started = time.perf_counter()
        written = convert_shard(shard, target, prefixes, record, weight_map)
        total += written
        source_total += size
        print(f"{shard.name}: {size / 2**30:.2f} GiB -> {written / 2**30:.2f} GiB "
              f"in {time.perf_counter() - shard_started:.0f} s", flush=True)
    index_name = next((p.name for p in source.glob("*.index.json")), None)
    if index_name:
        (target / index_name).write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map},
                                                    indent=2), encoding="utf-8")
    stored = [v for v in record["tensors"].values() if "stored" in v]
    record["summary"] = {"compressed_tensors": len(stored), "tensors": len(record["tensors"]),
                         "compressed_bytes": sum(v["bytes"] for v in stored),
                         "stored_bytes": sum(v["stored"] for v in stored),
                         "ratio_compressed": round(sum(v["stored"] for v in stored) / sum(v["bytes"] for v in stored), 4),
                         "total_bytes": total, "source_bytes": source_total,
                         "seconds": round(time.perf_counter() - started, 1)}
    partial = marker.with_suffix(".json.part")
    partial.write_text(json.dumps(record, indent=1), encoding="utf-8")
    partial.replace(marker)
    print(json.dumps(record["summary"]))


if __name__ == "__main__":
    main()
