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

Variants (docs/w8a8-quality.md): ``--policy`` keeps some Linears in bf16
(``compiled.parse_policy``: ``linears=q,k;layers=0-4;refiners=0``), and ``--calibration``
with ``--alpha`` folds SmoothQuant's scales into the weights and the norms
(``compiled.smooth``), with the activation maxima of ``tools/w8a8_quality.py calibrate``.
``--outliers K`` (with ``--calibration``) decomposes ``w2`` (docs/w2-outliers.md): per block,
the K input channels with the largest calibration maxima are kept as bf16 columns
(``<w2>.weight_outlier``, their indices in ``<w2>.outlier_index``), and the int8 weight
has zeros there, its row scales computed over the other columns.
The marker records all of it; the runtime reads the policy from it.

Usage: convert_int8.py SNAPSHOT OUTPUT [--policy SPEC] [--calibration FILE --alpha A]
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

from zimage_consumer.compiled import (INT8_LINEARS, hadamard_regular, outlier_channels, parse_policy,  # noqa: E402
                                      policy_from, quantize_rows, rotate_groups, smooth_one, smoothing_scales,
                                      split_columns)
from zimage_consumer.weights import read_header  # noqa: E402

BLOCK_PREFIXES = ("layers.", "noise_refiner.", "context_refiner.")


SMOOTHED_NORMS = ("attention_norm1", "ffn_norm1")


def split(name):
    """(block, inner) of a block tensor's weight (``layers.3``, ``attention.to_q``), else None."""
    if not name.startswith(BLOCK_PREFIXES) or not name.endswith(".weight"):
        return None
    prefix, index, inner = name.split(".", 2)
    return f"{prefix}.{index}", inner[:-len(".weight")]


def quantized(name, policy=None):
    parts = split(name)
    if parts is None or parts[1] not in INT8_LINEARS:
        return False
    return policy is None or policy(*parts)


def smoothing(calibration, alpha, groups=None):
    """Block name -> group -> s, from the calibration's activation and weight maxima."""
    return {name: smoothing_scales({g: v for g, v in act.items() if groups is None or g in groups},
                                   calibration["weight"][name], alpha)
            for name, act in calibration["act"].items()}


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
    parser.add_argument("--policy", default="", help="which Linears are int8 (compiled.parse_policy)")
    parser.add_argument("--calibration", type=Path, help="tools/w8a8_quality.py calibrate's file")
    parser.add_argument("--alpha", type=float, help="SmoothQuant's alpha (needs --calibration)")
    parser.add_argument("--groups", help="smoothed groups, of qkv,out,ffn,w2 (default all)")
    parser.add_argument("--outliers", type=int, default=0, help="decompose w2 with this many channels")
    parser.add_argument("--rotate", type=int, default=0,
                        help="rotate the int8 weights per this many input channels (ConvRot, docs/convrot.md)")
    args = parser.parse_args()
    spec = parse_policy(args.policy)
    if spec.get("fake") or spec.get("outliers") or spec.get("act_group") or spec.get("rotate") or spec.get("kitchen"):
        raise SystemExit("fake= and act_group= are not conversions; give --outliers and --rotate as options")
    if args.rotate:
        if args.alpha is not None or args.outliers:
            raise SystemExit("--rotate with neither --alpha nor --outliers")
        hadamard_regular(args.rotate)
        spec["rotate"] = args.rotate
    policy = policy_from(spec)
    groups = args.groups.split(",") if args.groups else None
    scales = {}
    if args.alpha is not None:
        if args.calibration is None:
            raise SystemExit("--alpha needs --calibration")
        calibration = torch.load(args.calibration)
        scales = smoothing(calibration, args.alpha, groups)
    outliers = {}
    if args.outliers:
        if args.calibration is None or args.alpha is not None:
            raise SystemExit("--outliers needs --calibration, and no --alpha")
        calibration = torch.load(args.calibration)
        outliers = {name: outlier_channels(act["w2"], args.outliers) for name, act in calibration["act"].items()}
        spec["outliers"] = args.outliers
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
                                               "seven Linears of each block", "policy": spec,
              "smoothing": None if args.alpha is None else {"alpha": args.alpha, "groups": groups,
                                                            "calibration_items": calibration["items"]},
              "outliers": None if not outliers else {"count": args.outliers, "calibration_items": calibration["items"],
                                                     "channels": {n: i.tolist() for n, i in outliers.items()}},
              "tensors": {}}
    weight_map, total = {}, 0
    for shard in sorted(source.glob("*.safetensors")):
        out = {}
        with open(shard, "rb") as handle:
            for name, ref in read_header(shard).items():
                tensor = read(handle, ref)
                parts = split(name)
                block_scales = scales.get(parts[0]) if parts else None
                if block_scales and parts[1] in INT8_LINEARS + SMOOTHED_NORMS:
                    smoothed = smooth_one(parts[1], tensor, block_scales)
                    if not quantized(name, policy):
                        tensor = smoothed.to(torch.bfloat16)
                else:
                    smoothed = tensor
                decomposed = parts is not None and parts[1] == "feed_forward.w2" and parts[0] in outliers
                if quantized(name, policy) and decomposed:
                    index = outliers[parts[0]]
                    q, scale, outlier = split_columns(smoothed, index)
                    base = name[:-len("weight")]
                    out[base + "outlier_index"], out[base + "weight_outlier"] = index.contiguous(), outlier
                    restored = q.float() * scale.view(-1, 1)
                    restored[:, index] = outlier.float()
                    w = smoothed.float()
                    error = ((restored - w).norm() / w.norm().clamp(min=1e-30)).item()
                    out[name], out[name + "_scale"] = q, scale.contiguous()
                    record["tensors"][name] = {"relative_error": round(error, 6)}
                elif quantized(name, policy):
                    if args.rotate:
                        smoothed = rotate_groups(smoothed.float(), args.rotate)
                    q, scale = quantize_rows(smoothed)
                    restored = q.float() * scale.view(-1, 1)
                    w = smoothed.float()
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
