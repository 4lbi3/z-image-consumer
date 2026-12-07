"""Write the INT8 copy of the transformer for the compiled W8A8 blocks (docs/compiled.md).

In every block (``layers.``, ``noise_refiner.``, ``context_refiner.``) the seven large Linears
(``zimage_consumer.compiled.INT8_LINEARS``: q, k, v, out, w1, w3, w2) are stored as
int8 with one float32 scale per output row, saved as ``<linear>.weight_scale``
(symmetric: amax / 127, round to nearest). Everything else stays bf16: the adaLN
Linear, the norms, the embedders and the final layer. The context refiners are
quantized too, though they run once per image: so every streamed block, and so every
streaming slot, has the 8-bit size.

The source tensors are read with plain file reads at the offsets of their headers.
Shards keep their names; configs are copied and the index is rewritten.
``CONVERSION_INT8.json`` records the SHA-256 of every written tensor and the relative
error of each quantized one. It is removed first and written last, so its presence
means a complete conversion. Each shard is written under another name and renamed
when whole. The source is never written.

Usage: convert_int8.py SNAPSHOT OUTPUT
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zimage_consumer.compiled import INT8_LINEARS, quantize_rows  # noqa: E402
from zimage_consumer.weights import read_header  # noqa: E402

BLOCK_PREFIXES = ("layers.", "noise_refiner.", "context_refiner.")


def quantized(name):
    if not name.startswith(BLOCK_PREFIXES) or not name.endswith(".weight"):
        return False
    inner = name.split(".", 2)[2][:-len(".weight")]
    return inner in INT8_LINEARS


def read(handle, ref):
    handle.seek(ref.offset)
    data = bytearray(handle.read(ref.nbytes))
    if len(data) != ref.nbytes:
        raise OSError(f"{ref.name}: short read")
    return torch.frombuffer(data, dtype=torch.uint8).view(ref.dtype).reshape(ref.shape)


def sha256(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.snapshot / "transformer"
    target = args.output / "transformer"
    if target.resolve() == source.resolve():
        raise SystemExit("the output must not be the source")
    target.mkdir(parents=True, exist_ok=True)
    marker = target / "CONVERSION_INT8.json"
    marker.unlink(missing_ok=True)  # incomplete from here until the end
    for path in source.iterdir():
        if path.suffix != ".safetensors" and not path.name.endswith(".index.json"):
            shutil.copy2(path, target / path.name)

    record = {"source": source.name, "format": "int8, float32 scale per output row (amax / 127), "
                                               "seven Linears of each block", "tensors": {}}
    weight_map, total = {}, 0
    for shard in sorted(source.glob("*.safetensors")):
        out = {}
        with open(shard, "rb") as handle:
            for name, ref in read_header(shard).items():
                tensor = read(handle, ref)
                if quantized(name):
                    q, scale = quantize_rows(tensor)
                    restored = q.float() * scale.view(-1, 1)
                    w = tensor.float()
                    error = ((restored - w).norm() / w.norm().clamp(min=1e-30)).item()
                    out[name], out[name + "_scale"] = q, scale.contiguous()
                    record["tensors"][name] = {"relative_error": round(error, 6)}
                else:
                    out[name] = tensor
        for name, tensor in out.items():
            record["tensors"].setdefault(name, {})["sha256"] = sha256(tensor)
            weight_map[name] = shard.name
            total += tensor.numel() * tensor.element_size()
        partial = target / (shard.name + ".part")
        save_file(out, str(partial), metadata={"format": "pt"})
        partial.replace(target / shard.name)
        del out
        print(f"{shard.name}: {sum(1 for v in weight_map.values() if v == shard.name)} tensors", flush=True)
    index_name = next((p.name for p in source.glob("*.index.json")), None)
    if index_name:
        (target / index_name).write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map},
                                                    indent=2), encoding="utf-8", newline="\n")
    errors = [v["relative_error"] for v in record["tensors"].values() if "relative_error" in v]
    record["summary"] = {"quantized": len(errors), "total_bytes": total,
                         "relative_error_max": max(errors), "relative_error_mean": sum(errors) / len(errors)}
    partial = marker.with_suffix(".json.part")
    partial.write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
    partial.replace(marker)
    print(json.dumps(record["summary"]))


if __name__ == "__main__":
    main()
