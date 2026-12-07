"""Download Z-Image-Turbo at a pinned revision and store the transformer in bfloat16.

The original transformer is published in float32 (24.6 GB) and the reference
pipeline loads it with ``torch_dtype=torch.bfloat16``: every floating point tensor
is cast with ``Tensor.to(torch.bfloat16)`` (round to nearest even). Here the same
cast happens once, one shard at a time, so that the float32 shards never need to
coexist on disk. Every tensor is recorded with the SHA-256 of its float32 and
bfloat16 bytes in ``CONVERSION.json``.

Checks against the Hub, at the pinned revision:
- files stored with LFS (the weights): the SHA-256 the Hub publishes;
- ordinary git files (configs, tokenizer): the git blob id the Hub publishes.

Files on disk:
- the float32 shards wait in a directory of this tool's own, ``.fetch-staging``
  inside ``--staging`` (default: the output's parent). Only that directory is
  ever deleted, and only if it carries this tool's marker;
- the staging area may not be, or be inside, or contain the output;
- every file is written under a temporary name and renamed when complete, and
  ``CONVERSION.json`` is replaced atomically;
- a second run skips a file only if it exists with the recorded size and digest.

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
import sys
import time

import torch
from huggingface_hub import HfApi, hf_hub_download

REPO = "Tongyi-MAI/Z-Image-Turbo"
REVISION = "f332072aa78be7aecdf3ee76d5c247082da564a6"
TRANSFORMER_PREFIX = "transformer/diffusion_pytorch_model-"
TRANSFORMER_INDEX = "transformer/diffusion_pytorch_model.safetensors.index.json"
STAGING_NAME = ".fetch-staging"
STAGING_MARKER = ".z-image-consumer-fetch"


def file_sha256(path, chunk=64 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def tensor_sha256(tensor):
    return hashlib.sha256(tensor.contiguous().reshape(-1).view(torch.uint8).numpy()).hexdigest()


def git_blob_sha1(path):
    """The id git gives a file's content: SHA-1 of ``blob <size>\\0`` and the bytes."""
    digest = hashlib.sha1(f"blob {os.path.getsize(path)}\0".encode())
    with open(path, "rb") as handle:
        while block := handle.read(64 << 20):
            digest.update(block)
    return digest.hexdigest()


def write_json_atomic(path, data, indent=1):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=indent), encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def inside(path, directory):
    return path == directory or directory in path.parents


def prepare_staging(output, staging_parent):
    """This tool's own staging directory, refusing any overlap with the output; nothing is deleted here."""
    output = output.resolve()
    staging = (staging_parent.resolve() / STAGING_NAME)
    if inside(staging, output) or inside(output, staging):
        raise SystemExit(f"the staging area {staging} overlaps the output {output}: choose another --staging")
    if staging.exists() and not (staging / STAGING_MARKER).exists():
        raise SystemExit(f"{staging} exists and is not this tool's staging area: move it or choose another --staging")
    staging.mkdir(parents=True, exist_ok=True)
    (staging / STAGING_MARKER).touch()
    return staging


def remove_staging(staging):
    if staging.name == STAGING_NAME and (staging / STAGING_MARKER).exists():
        shutil.rmtree(staging)


def fetch(path, directory):
    started = time.monotonic()
    local = Path(hf_hub_download(REPO, path, revision=REVISION, local_dir=directory))
    return local, time.monotonic() - started


def check_hub(name, local, sibling, directory):
    """The digest the Hub publishes for this file: SHA-256 for LFS files, the git blob id otherwise.

    A file whose digest differs is removed together with the Hub client's record of it
    (``hf_hub_download`` with ``local_dir`` returns a file it has a record of without
    reading it again), so that the next run downloads it anew."""
    if sibling.lfs is not None:
        actual, expected, kind = file_sha256(local), sibling.lfs.sha256, "SHA-256"
    else:
        actual, expected, kind = git_blob_sha1(local), sibling.blob_id, "git blob id"
    if expected is None or actual != expected:
        discard(directory, name)
        raise SystemExit(f"{name}: {kind} {actual} differs from the Hub's {expected}; removed, run again")
    return actual


def discard(directory, name):
    """A downloaded file and what the Hub client keeps about it in ``directory``."""
    (directory / name).unlink(missing_ok=True)
    records = directory / ".cache" / "huggingface" / "download" / Path(name).parent
    for suffix in (".metadata", ".incomplete", ".lock"):
        (records / (Path(name).name + suffix)).unlink(missing_ok=True)


def still_done(output, name, record):
    """A file recorded as done is skipped only if it is there with its recorded size and digest."""
    path = output / name
    if not record.get("done") or not path.is_file():
        return False
    size = record.get("converted_size", record.get("size"))
    if size is not None and path.stat().st_size != size:
        return False
    if "converted_sha256" in record:
        return file_sha256(path) == record["converted_sha256"]
    if record.get("hub_sha256"):
        return file_sha256(path) == record["hub_sha256"]
    return record.get("git_blob") is not None and git_blob_sha1(path) == record["git_blob"]


def complete_offline(output, manifest):
    """A snapshot completed before, every recorded file still there with its digest: the
    Hub's file list was recorded at the pinned revision, so nothing needs the network."""
    files = manifest.get("files", {})
    return (bool(manifest.get("converted_index_sha256")) and TRANSFORMER_INDEX in files
            and manifest["converted_index_sha256"] == files[TRANSFORMER_INDEX].get("converted_sha256")
            and all(still_done(output, name, record) for name, record in files.items()))


def read_safetensors_header(path):
    """(header as a dict in file order, offset of the data) of a safetensors file."""
    with open(path, "rb") as handle:
        size = int.from_bytes(handle.read(8), "little")
        if not 2 <= size <= 100 << 20:
            raise SystemExit(f"{path}: not a safetensors file (header of {size} bytes)")
        header = json.loads(handle.read(size))
    return header, 8 + size


def safetensors_header(tensors, metadata=None):
    """The header bytes ``safetensors.torch.save_file`` writes for ``tensors``, a list of
    (name, dtype, shape, nbytes) of one dtype: the tensors in name order, their data in
    the same order, compact JSON, padded with spaces to a multiple of 8, after its length
    (little-endian u64). Checked against save_file (tests/test_models.py) and against the
    bf16 shards of the snapshot."""
    entries = {"__metadata__": metadata} if metadata is not None else {}
    offset = 0
    for name, dtype, shape, nbytes in sorted(tensors):
        entries[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    text = json.dumps(entries, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    text += b" " * ((8 - len(text) % 8) % 8)
    return len(text).to_bytes(8, "little") + text


def convert_shard(local, target, manifest):
    """A float32 shard cast to bf16 (``Tensor.to(torch.bfloat16)``), one tensor at a time:
    the bytes ``save_file`` would write for the whole dict of cast tensors, with about one
    tensor in memory instead of the shard and its copy (a 10 GB float32 shard held 5 GB of
    bf16 tensors and save_file's bytes of them: 11.9 GiB at the 0.2.0 laptop acceptance).
    The tensors are read with plain file reads, not a memory map: the shard's pages do not
    stay in the process's working set."""
    header, data_start = read_safetensors_header(local)
    metadata = header.pop("__metadata__", None)
    for key, info in header.items():
        if info["dtype"] != "F32":
            raise SystemExit(f"{key}: unexpected dtype {info['dtype']}")
    names = sorted(header)
    shapes = {key: header[key]["shape"] for key in names}
    out = safetensors_header([(key, "BF16", shapes[key], 2 * _numel(shapes[key])) for key in names], metadata)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    try:
        with open(local, "rb") as source, open(temporary, "wb") as handle:
            handle.write(out)
            for key in names:
                start, end = header[key]["data_offsets"]
                source.seek(data_start + start)
                raw = bytearray(end - start)
                if source.readinto(raw) != len(raw):
                    raise SystemExit(f"{key}: the shard is truncated")
                original = torch.frombuffer(raw, dtype=torch.float32).reshape(shapes[key]) if raw else \
                    torch.empty(shapes[key], dtype=torch.float32)
                cast = original.to(torch.bfloat16)
                manifest["transformer_tensors"][key] = {
                    "shape": list(shapes[key]),
                    "float32_sha256": hashlib.sha256(raw).hexdigest(),
                    "bfloat16_sha256": tensor_sha256(cast),
                }
                handle.write(cast.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
                del raw, original, cast
        os.replace(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _numel(shape):
    count = 1
    for dimension in shape:
        count *= dimension
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path, help="Directory of the converted snapshot")
    parser.add_argument("--staging", type=Path,
                        help=f"Where the float32 shards wait, in a {STAGING_NAME} directory of this tool's own "
                             "(default: the output's parent)")
    parser.add_argument("--skip-check", action="store_true",
                        help="download even if this computer cannot run the model (python -m zimage_consumer check)")
    args = parser.parse_args()
    output = args.output.resolve()
    if not args.skip_check:
        # Before 33 GB of download: a GPU this PyTorch build cannot use, or a disk too small.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from zimage_consumer import check
        found = check.run(output, (args.staging.resolve() if args.staging else output.parent) / STAGING_NAME)
        if not found.ok:
            print(check.report(found))
            raise SystemExit("not downloading: this computer cannot run it (--skip-check to download anyway)")
    manifest_path = output / "CONVERSION.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {
        "repo": REPO, "revision": REVISION, "torch": torch.__version__,
        "platform": platform.platform(), "cast": "Tensor.to(torch.bfloat16) on CPU",
        "files": {}, "transformer_tensors": {},
    }
    if (manifest["repo"], manifest["revision"]) != (REPO, REVISION):
        raise SystemExit(f"{output} holds {manifest['repo']}@{manifest['revision']}, not {REPO}@{REVISION}")
    if complete_offline(output, manifest):
        print("complete (every file there with its recorded digest)", flush=True)
        return
    staging = prepare_staging(output, args.staging or output.parent)
    output.mkdir(parents=True, exist_ok=True)

    info = HfApi().model_info(REPO, revision=REVISION, files_metadata=True)
    siblings = {s.rfilename: s for s in info.siblings if not s.rfilename.startswith("assets/")}

    def save_manifest():
        write_json_atomic(manifest_path, manifest)

    # Transformer first: its float32 shards are the largest transient files. The index is
    # rewritten after the shards, so it comes last.
    order = sorted(siblings, key=lambda name: (not name.startswith(TRANSFORMER_PREFIX), name == TRANSFORMER_INDEX,
                                               name))
    for name in order:
        sibling = siblings[name]
        if still_done(output, name, manifest["files"].get(name, {})):
            continue
        record = {"size": sibling.size, "hub_sha256": sibling.lfs.sha256 if sibling.lfs else None,
                  "git_blob": None if sibling.lfs else sibling.blob_id}
        if name.startswith(TRANSFORMER_PREFIX):
            local, seconds = fetch(name, staging)
            record["download_seconds"] = round(seconds, 1)
            record["sha256"] = check_hub(name, local, sibling, staging)
            target = output / name
            convert_shard(local, target, manifest)
            record["converted_sha256"] = file_sha256(target)
            record["converted_size"] = target.stat().st_size
            local.unlink()
        else:
            # Not verified: fetch it anew (the Hub client could otherwise keep a local copy it thinks current).
            (output / name).unlink(missing_ok=True)
            local, seconds = fetch(name, output)
            record["download_seconds"] = round(seconds, 1)
            record["sha256"] = file_sha256(local)
            check_hub(name, local, sibling, output)
            if name == TRANSFORMER_INDEX:
                # The bf16 shards are half the size: the index's total_size follows (LF on every system,
                # so that the converted snapshot is the same bytes everywhere).
                index = json.loads(local.read_text(encoding="utf-8"))
                index.setdefault("metadata", {})["total_size"] = sum(
                    2 * torch.Size(t["shape"]).numel() for t in manifest["transformer_tensors"].values())
                write_json_atomic(local, index, indent=2)
                record["converted_sha256"] = file_sha256(local)
                record["converted_size"] = local.stat().st_size
        record["done"] = True
        manifest["files"][name] = record
        save_manifest()
        print(f"{name}: ok ({record.get('download_seconds')} s)", flush=True)

    missing = [name for name in siblings if not still_done(output, name, manifest["files"].get(name, {}))]
    if missing:
        raise SystemExit(f"incomplete, run again: {missing}")
    manifest["converted_index_sha256"] = manifest["files"][TRANSFORMER_INDEX]["converted_sha256"]
    save_manifest()
    remove_staging(staging)
    print("complete", flush=True)
    # The compressed copy of the weights is optional (exact, faster from a slow disk;
    # docs/compression.md) and lives beside the snapshot, on the same disk.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from zimage_consumer.check import LOSSLESS_BYTES, LOSSLESS_KEEP_FREE
    free = shutil.disk_usage(output).free
    need = LOSSLESS_BYTES["transformer"]
    print(f"optional: the compressed transformer takes {need / 1e9:.1f} GB more ({free / 1e9:.1f} GB free"
          + ("" if free >= need + LOSSLESS_KEEP_FREE else ", not enough") + "): python tools/convert_lossless.py "
          f"{output} --component transformer", flush=True)


if __name__ == "__main__":
    main()
