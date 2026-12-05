"""What a result was made with: the code, the weights, the GPU.

- **Code.** The git commit and the files that differ from it, when the checkout is a git
  repository, and always ``source_sha256``: a digest of the source files (line ends
  normalized), which is the same on Windows and Linux for the same commit, with or
  without git.
- **Weights.** The model revision and a digest of the converted files' SHA-256 as
  ``tools/fetch_weights.py`` recorded them in ``CONVERSION.json`` (the files are not
  hashed again here: that is 20 GB).
- **GPU.** The UUID of the device CUDA runs on, the one ``nvidia-smi`` must be asked about.
"""

import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("zimage_consumer/**/*.py", "zimage_consumer/ui/*", "tools/*.py", "tools/*.sh",
           "benchmarks/*.json", "pyproject.toml", "uv.lock")


def source_files(root=ROOT):
    files = set()
    for pattern in SOURCES:
        files.update(p for p in root.glob(pattern) if p.is_file() and "__pycache__" not in p.parts)
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())


def source_sha256(root=ROOT):
    digest = hashlib.sha256()
    for path in source_files(root):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def _git(*args, root=ROOT):
    try:
        done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def code(root=ROOT):
    commit = _git("rev-parse", "HEAD", root=root)
    commit = commit.strip() if commit else None
    status = _git("status", "--porcelain", "--untracked-files=no", root=root)
    return {"git_commit": commit,
            "git_modified": None if status is None else [line[3:] for line in status.splitlines() if line.strip()],
            "source_sha256": source_sha256(root)}


def snapshot(path):
    conversion = Path(path) / "CONVERSION.json"
    if not conversion.exists():
        return {"revision": None, "files_sha256": None}
    record = json.loads(conversion.read_text(encoding="utf-8"))
    digest = hashlib.sha256()
    for name in sorted(record.get("files", {})):
        entry = record["files"][name]
        digest.update(f"{name}\0{entry.get('converted_sha256') or entry.get('sha256')}\n".encode())
    return {"repo": record.get("repo"), "revision": record.get("revision"), "files_sha256": digest.hexdigest()}


def gpu_uuid(device=0):
    """``GPU-xxxxxxxx-...`` as nvidia-smi prints it, for the device CUDA calls ``device``."""
    import torch
    uuid = getattr(torch.cuda.get_device_properties(device), "uuid", None)
    if uuid is None:
        return None
    text = str(uuid)
    return text if text.startswith("GPU-") else f"GPU-{text}"
