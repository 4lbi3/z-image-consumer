"""Import Comfy-Org's ConvRot INT8 transformer as our W8A8 weights (docs/convrot.md, step 5).

Comfy-Org publishes ``split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors``
in ``Comfy-Org/Z-Image-Turbo`` (Apache-2.0): the same scheme as
``tools/convert_int8.py --rotate 256``: int8 weights with one float32 scale per output
row, each run of 256 input channels rotated by the regular Hadamard matrix
(``compiled.hadamard_regular``, W·H), the input rotated the same way at run time. Its
scales are its own (clipped below amax / 127 on most rows), so its int8 values differ
from ours. The layout differs too; this writes it in ours, so the runtime loads it as it
loads ``convert_int8.py``'s output, without a change:

- ComfyUI's names: ``attention.qkv`` (q, k and v stacked by rows) is split into
  ``attention.to_q``/``to_k``/``to_v``; ``attention.out`` is ``attention.to_out.0``;
  ``q_norm``/``k_norm`` are ``norm_q``/``norm_k``; ``final_layer`` and ``x_embedder``
  are ``all_final_layer.2-1`` and ``all_x_embedder.2-1``.
- ``weight_scale`` of shape (N, 1) is stored as (N,).
- The tensors it keeps in float32 are the original bf16 values; they are stored as bf16
  (the conversion is checked to be exact).
- It quantizes the adaLN Linears too, which our blocks run in bf16: those are
  dequantized, rotated back (H is its own inverse) and stored as bf16.

Every int8 tensor's ``comfy_quant`` must say ``int8_tensorwise`` with ``convrot`` and a
group size of 256, or nothing is written. The shards follow the snapshot's index (the
names our conversion would give each shard); without one, a single file.
``CONVERSION_INT8.json`` (policy ``rotate=256``) is removed first and written last, as by
``convert_int8.py``, with the SHA-256 of every written tensor.

Usage: import_comfy_int8.py COMFY_FILE SNAPSHOT OUTPUT
(SNAPSHOT: for ``transformer/config.json`` and the shard index only.)
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zimage_consumer.compiled import INT8_LINEARS, rotate_groups  # noqa: E402

ROTATE = 256
BLOCK_PREFIXES = ("layers.", "noise_refiner.", "context_refiner.")
RENAMES = ((r"\.attention\.out\.", ".attention.to_out.0."), (r"\.attention\.k_norm\.", ".attention.norm_k."),
           (r"\.attention\.q_norm\.", ".attention.norm_q."), (r"^final_layer\.", "all_final_layer.2-1."),
           (r"^x_embedder\.", "all_x_embedder.2-1."))
QKV = ("to_q", "to_k", "to_v")
SINGLE_FILE = "diffusion_pytorch_model.safetensors"


def our_name(name):
    for pattern, replacement in RENAMES:
        name = re.sub(pattern, replacement, name)
    return name


def sha256(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def check_quant(comfy, base):
    raw = comfy.get_tensor(base + ".comfy_quant")
    config = json.loads(bytes(raw.tolist()).decode("utf-8"))
    if (config.get("format") != "int8_tensorwise" or config.get("convrot") is not True
            or config.get("convrot_groupsize") != ROTATE):
        raise SystemExit(f"{base}: comfy_quant {config}, not int8_tensorwise with convrot of {ROTATE}")


def plan(comfy):
    """Our name -> how to make it: ("int8", comfy base, rows) and its ("scale", ...),
    ("dequant", comfy base) or ("plain", comfy name)."""
    out = {}
    for name in comfy.keys():
        if name.endswith((".weight_scale", ".comfy_quant")):
            continue
        dtype = comfy.get_slice(name).get_dtype()
        if dtype == "I8":
            base = name[:-len(".weight")]
            check_quant(comfy, base)
            if base.endswith(".attention.qkv"):
                rows = comfy.get_slice(name).get_shape()[0]
                if rows % 3:
                    raise SystemExit(f"{name}: {rows} rows, not q, k and v")
                d = rows // 3
                for i, part in enumerate(QKV):
                    ours = f"{base[:-len('qkv')]}{part}"
                    out[ours + ".weight"] = ("int8", base, (i * d, (i + 1) * d))
                    out[ours + ".weight_scale"] = ("scale", base, (i * d, (i + 1) * d))
                continue
            ours = our_name(name)[:-len(".weight")]
            inner = ours.split(".", 2)[2] if ours.startswith(BLOCK_PREFIXES) else None
            if inner in INT8_LINEARS:
                out[ours + ".weight"] = ("int8", base, None)
                out[ours + ".weight_scale"] = ("scale", base, None)
            elif inner is not None and inner.startswith("adaLN_modulation"):
                out[ours + ".weight"] = ("dequant", base, None)
            else:
                raise SystemExit(f"{name}: int8, and not a Linear our blocks run in int8")
        elif dtype in ("F32", "BF16"):
            out[our_name(name)] = ("plain", name, None)
        else:
            raise SystemExit(f"{name}: dtype {dtype}")
    return out


def make(comfy, how, stats):
    kind, source, rows = how
    if kind == "plain":
        t = comfy.get_tensor(source)
        b = t.to(torch.bfloat16)
        if not torch.equal(b.float(), t.float()):
            stats["plain_not_bf16"].append(source)
        return b
    if kind == "dequant":
        q = comfy.get_tensor(source + ".weight").double()
        s = comfy.get_tensor(source + ".weight_scale").double().reshape(-1, 1)
        return rotate_groups(q * s, ROTATE).to(torch.bfloat16)
    name = source + (".weight" if kind == "int8" else ".weight_scale")
    t = comfy.get_slice(name)
    t = t[rows[0]:rows[1]] if rows else t[:]
    if kind == "int8":
        return t.contiguous()
    if t.dtype != torch.float32 or t.dim() != 2 or t.shape[1] != 1:
        raise SystemExit(f"{name}: {t.dtype} {tuple(t.shape)}, not one float32 scale per row")
    return t.reshape(-1).contiguous()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comfy_file", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.snapshot / "transformer"
    target = args.output / "transformer"
    if target.resolve() == source.resolve():
        raise SystemExit("the output must not be the source")
    comfy = safe_open(str(args.comfy_file), "pt")
    recipe = plan(comfy)
    index_path = next(iter(source.glob("*.index.json")), None)
    shards = {}
    if index_path:
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        for name in recipe:
            key = name[:-len("_scale")] if name.endswith(".weight_scale") else name
            if key not in weight_map:
                raise SystemExit(f"{name}: not in {index_path.name}")
            shards.setdefault(weight_map[key], []).append(name)
        missing = sorted(set(weight_map) - set(recipe))
        if missing:
            raise SystemExit(f"not in the Comfy file: {missing[:5]}{' ...' if len(missing) > 5 else ''}")
    else:
        shards[SINGLE_FILE] = list(recipe)
    target.mkdir(parents=True, exist_ok=True)
    marker = target / "CONVERSION_INT8.json"
    marker.unlink(missing_ok=True)  # incomplete from here until the end
    for path in source.iterdir():
        if path.suffix != ".safetensors" and not path.name.endswith(".index.json") and path.is_file():
            shutil.copy2(path, target / path.name)

    record = {"source": f"comfy:{args.comfy_file.name}",
              "format": "int8, float32 scale per output row (Comfy-Org's), seven Linears of each block, "
                        f"rotated per {ROTATE} input channels",
              "policy": {"rotate": ROTATE}, "smoothing": None, "outliers": None, "tensors": {}}
    stats = {"plain_not_bf16": []}
    weight_map, total = {}, 0
    for shard, names in sorted(shards.items()):
        out = {name: make(comfy, recipe[name], stats) for name in sorted(names)}
        for name, tensor in out.items():
            record["tensors"][name] = {"sha256": sha256(tensor)}
            weight_map[name] = shard
            total += tensor.numel() * tensor.element_size()
        partial = target / (shard + ".part")
        save_file(out, str(partial), metadata={"format": "pt"})
        partial.replace(target / shard)
        del out
        print(f"{shard}: {len(names)} tensors", flush=True)
    if index_path:
        (target / index_path.name).write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map},
                                                         indent=2), encoding="utf-8", newline="\n")
    kinds = [how[0] for how in recipe.values()]
    record["summary"] = {"quantized": kinds.count("int8"), "adaln_dequantized": kinds.count("dequant"),
                         "total_bytes": total, "plain_not_bf16": stats["plain_not_bf16"]}
    partial = marker.with_suffix(".json.part")
    partial.write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
    partial.replace(marker)
    print(json.dumps(record["summary"]))


if __name__ == "__main__":
    main()
