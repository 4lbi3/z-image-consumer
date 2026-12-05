"""Download Z-Image-Turbo at a pinned revision and store the transformer in bfloat16.

The original transformer is published in float32 (24.6 GB) and the reference
pipeline loads it with ``torch_dtype=torch.bfloat16``: every floating point tensor
is cast with ``Tensor.to(torch.bfloat16)`` (round to nearest even). Here the same
cast happens once, one shard at a time, so that the float32 shards never need to
coexist on disk. Each original file is checked against the SHA-256 published by
the Hub, and every tensor is recorded with the SHA-256 of its float32 and bfloat16
bytes in ``CONVERSION.json``.

The converted directory keeps the diffusers layout and the shard names, so the
unmodified ``ZImagePipeline.from_pretrained`` loads it.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import time

import torch
from huggingface_hub import HfApi, hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file

REPO = "Tongyi-MAI/Z-Image-Turbo"
REVISION = "f332072aa78be7aecdf3ee76d5c247082da564a6"
TRANSFORMER_PREFIX = "transformer/diffusion_pytorch_model-"


def file_sha256(path, chunk=64 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def tensor_sha256(tensor):
    return hashlib.sha256(tensor.contiguous().reshape(-1).view(torch.uint8).numpy()).hexdigest()


def fetch(path, directory):
    started = time.monotonic()
    local = Path(hf_hub_download(REPO, path, revision=REVISION, local_dir=directory))
    return local, time.monotonic() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory of the converted snapshot")
    parser.add_argument("--staging", type=Path, help="Where float32 shards wait for conversion")
    args = parser.parse_args()
    staging = args.staging or args.output.parent / "_staging"
    args.output.mkdir(parents=True, exist_ok=True)

    info = HfApi().model_info(REPO, revision=REVISION, files_metadata=True)
    siblings = {s.rfilename: s for s in info.siblings if not s.rfilename.startswith("assets/")}
    manifest_path = args.output / "CONVERSION.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {
        "repo": REPO, "revision": REVISION, "torch": torch.__version__,
        "platform": platform.platform(), "cast": "Tensor.to(torch.bfloat16) on CPU",
        "files": {}, "transformer_tensors": {},
    }

    def save_manifest():
        manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")

    # Transformer first: its float32 shards are the largest transient files.
    order = sorted(siblings, key=lambda name: (not name.startswith(TRANSFORMER_PREFIX), name))
    for name in order:
        sibling = siblings[name]
        expected = sibling.lfs.sha256 if sibling.lfs else None
        if name in manifest["files"] and manifest["files"][name].get("done"):
            continue
        record = {"size": sibling.size, "hub_sha256": expected}
        if name.startswith(TRANSFORMER_PREFIX):
            local, seconds = fetch(name, staging)
            record["download_seconds"] = round(seconds, 1)
            actual = file_sha256(local)
            if actual != expected:
                raise SystemExit(f"{name}: SHA-256 {actual} differs from the Hub {expected}")
            record["sha256"] = actual
            converted = {}
            with safe_open(local, framework="pt") as shard:
                metadata = shard.metadata()
                for key in shard.keys():
                    original = shard.get_tensor(key)
                    if original.dtype != torch.float32:
                        raise SystemExit(f"{key}: unexpected dtype {original.dtype}")
                    cast = original.to(torch.bfloat16)
                    manifest["transformer_tensors"][key] = {
                        "shape": list(original.shape),
                        "float32_sha256": tensor_sha256(original),
                        "bfloat16_sha256": tensor_sha256(cast),
                    }
                    converted[key] = cast
                    del original
            target = args.output / name
            target.parent.mkdir(parents=True, exist_ok=True)
            save_file(converted, str(target), metadata=metadata)
            record["converted_sha256"] = file_sha256(target)
            record["converted_size"] = target.stat().st_size
            del converted
            local.unlink()
        else:
            local, seconds = fetch(name, args.output)
            record["download_seconds"] = round(seconds, 1)
            if expected:
                actual = file_sha256(local)
                if actual != expected:
                    raise SystemExit(f"{name}: SHA-256 {actual} differs from the Hub {expected}")
                record["sha256"] = actual
            else:
                record["sha256"] = file_sha256(local)
        record["done"] = True
        manifest["files"][name] = record
        save_manifest()
        print(f"{name}: ok ({record.get('download_seconds')} s)", flush=True)

    index_path = args.output / "transformer/diffusion_pytorch_model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index.setdefault("metadata", {})["total_size"] = sum(
        2 * torch.Size(t["shape"]).numel() for t in manifest["transformer_tensors"].values())
    # LF on every system, so that the converted snapshot is the same bytes everywhere
    index_path.write_text(json.dumps(index, indent=2), encoding="utf-8", newline="\n")
    manifest["converted_index_sha256"] = file_sha256(index_path)
    save_manifest()
    shutil.rmtree(staging, ignore_errors=True)
    print("complete", flush=True)


if __name__ == "__main__":
    main()
