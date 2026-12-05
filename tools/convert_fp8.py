"""Write an FP8 copy of the transformer or text encoder weights (optional profile).

Every 2-D ``.weight`` inside a repeated block (``layers.``, ``noise_refiner.``,
``context_refiner.`` for the transformer; ``model.layers.`` for the text encoder)
is stored as float8 e4m3 with one bf16 scale per output row, saved next to it as
``<name>.scale_fp8``. Everything else stays bf16. At run time the runtime
dequantizes with ``q.to(bfloat16) * scale``.

The source is the bf16 snapshot. Shards keep their names; configs are copied and
the index is rewritten. ``CONVERSION_FP8.json`` records the SHA-256 of every
written tensor and the relative error of each quantized one. It is removed first and
written last, so its presence means a complete conversion: the runtime offers a
component's FP8 weights only then (``budget.fp8_component``). Each shard is written
under another name and renamed when whole.

Usage: convert_fp8.py SNAPSHOT OUTPUT --component transformer|text_encoder
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

BLOCK_PREFIXES = {"transformer": ("layers.", "noise_refiner.", "context_refiner."),
                  "text_encoder": ("model.layers.",)}
E4M3_MAX = 448.0


def quantize(weight):
    w = weight.float()
    amax = w.abs().amax(dim=1, keepdim=True)
    scale = (amax / E4M3_MAX).clamp(min=2.0 ** -24).to(torch.bfloat16)
    q = (w / scale.float()).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    restored = q.to(torch.bfloat16).float() * scale.float()
    error = ((restored - w).norm() / w.norm().clamp(min=1e-30)).item()
    return q, scale, error


def sha256(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--component", choices=sorted(BLOCK_PREFIXES), required=True)
    args = parser.parse_args()
    source = args.snapshot / args.component
    target = args.output / args.component
    target.mkdir(parents=True, exist_ok=True)
    marker = target / "CONVERSION_FP8.json"
    marker.unlink(missing_ok=True)  # incomplete from here until the end
    for path in source.iterdir():
        if path.suffix != ".safetensors" and not path.name.endswith(".index.json"):
            shutil.copy2(path, target / path.name)

    prefixes = BLOCK_PREFIXES[args.component]
    record = {"source": str(source), "format": "float8_e4m3fn, bf16 scale per output row", "tensors": {}}
    weight_map, total = {}, 0
    for shard in sorted(source.glob("*.safetensors")):
        out = {}
        with safe_open(shard, "pt") as handle:
            for name in handle.keys():
                tensor = handle.get_tensor(name)
                if name.startswith(prefixes) and name.endswith(".weight") and tensor.ndim == 2:
                    q, scale, error = quantize(tensor)
                    out[name], out[name + ".scale_fp8"] = q, scale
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
        print(f"{shard.name}: {len(out)} tensors", flush=True)
    index_name = next((p.name for p in source.glob("*.index.json")), None)
    if index_name:
        (target / index_name).write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map},
                                                    indent=2), encoding="utf-8")
    errors = [v["relative_error"] for v in record["tensors"].values() if "relative_error" in v]
    record["summary"] = {"quantized": len(errors), "total_bytes": total,
                         "relative_error_max": max(errors), "relative_error_mean": sum(errors) / len(errors)}
    partial = marker.with_suffix(".json.part")
    partial.write_text(json.dumps(record, indent=1), encoding="utf-8")
    partial.replace(marker)
    print(json.dumps(record["summary"]))


if __name__ == "__main__":
    main()
