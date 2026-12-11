"""Can this computer run it? Checked before the 33 GB download.

- **CUDA and the GPU.** PyTorch must see an NVIDIA GPU, and its build must have kernels
  for the GPU's architecture. The pinned build (CUDA 13.2) has kernels from Turing
  (sm_75) on: CUDA 13 dropped Maxwell, Pascal and Volta, so those cards cannot run it.
- **bf16.** The model runs in bf16. Ampere (sm_80) and newer compute it natively;
  Turing only through emulation, slower and not tested here.
- **What was validated.** Bit-identity was verified on two RTX 3060 (Ampere, sm_86): a
  Laptop 6 GB on Windows 11 and a 12 GB card on Linux. Other GPUs should work, but their
  bits match the original only on the same GPU, and nobody has checked them yet.
- **Disk.** The weights take 20.5 GB; while downloading, the disk holds at most about 21 GB
  (the float32 shards are converted one at a time). An interrupted download counts what
  it already holds. The compressed copy of the weights (``tools/convert_lossless.py``,
  optional and exact, docs/compression.md) takes 8.3 GB more for the transformer and
  5.7 GB for the text encoder, beside the bf16 snapshot: said when the disk cannot
  hold it after the download.
- **Pieces on the disk** (Windows). A weight file stored in many small pieces reads about a
  third slower, unbuffered, even on an SSD: 1.4 GB/s against 2.1 for the same bytes in large
  pieces, on the laptop (docs/disk-read.md). Said when a component's files average under
  2 MiB per piece, with the fix: a fresh copy of each file put in its place.

``python -m zimage_consumer check`` prints the findings; exit status 1 when a problem
stops it from running.
"""

from dataclasses import dataclass, field
import re
import shutil

GB = 10**9
GiB = 2**30
# The most the download holds on the disk at once, with a margin: the transformer's float32
# shards (10 GB each) are converted to bf16 one at a time and deleted; at the second one the
# disk holds the first in bf16 (5 GB), the second in float32 (10 GB) and in bf16 (5 GB). The
# complete snapshot, 20.5 GB, is the largest moment.
DOWNLOAD_PEAK_BYTES = 22 * GB
SNAPSHOT_BYTES = int(20.5 * GB)  # the complete snapshot, what stays after the download
VALIDATED = "RTX 3060 Laptop 6 GB (Windows 11) and RTX 3060 12 GB (Linux), both sm_86"
# The compressed copy of each component (SNAPSHOT-lossless/<component>), with its headers:
# measured 8.27 GB for the transformer; the text encoder's layers 4.93 GB plus its
# embeddings and norms, which stay bf16 (0.78 GB).
LOSSLESS_BYTES = {"transformer": int(8.3 * GB), "text_encoder": int(5.75 * GB)}
# Weight files whose pieces on the disk average less than this read about a third slower
# (docs/disk-read.md: 0.3 MiB pieces 1.4 GB/s, 17 MiB pieces 2.1 GB/s, unbuffered, the laptop's SSD).
SMALL_PIECES_BYTES = 2 * 2**20
LOSSLESS_KEEP_FREE = 2**30  # tools/convert_lossless.py --keep-free-gib default


@dataclass
class Findings:
    problems: list = field(default_factory=list)  # it cannot run
    warnings: list = field(default_factory=list)  # it may run, untested or slower
    facts: dict = field(default_factory=dict)

    @property
    def ok(self):
        return not self.problems


def assess(cuda_available, capability=None, arch_list=(), total_bytes=0, name="", cuda_version=None,
           free_disk_bytes=None, weights_present=False, downloaded_bytes=0, lossless_present=None,
           pieces=None):
    """The findings for a GPU and a disk, without touching either (testable).

    ``weights_present``: the download is complete. ``downloaded_bytes``: what an
    interrupted download already holds (the snapshot and the staging area): it counts
    toward what the download needs. ``lossless_present``: the components whose
    compressed copy is complete (None: not looked at); the others are optional and
    need ``LOSSLESS_BYTES`` more on the same disk."""
    found = Findings(facts={"gpu": name or None, "capability": f"sm_{capability[0]}{capability[1]}" if capability else None,
                            "cuda": cuda_version, "vram_GiB": round(total_bytes / GiB, 1) if total_bytes else None,
                            "kernels_for": list(arch_list)})
    if not cuda_available:
        found.problems.append("PyTorch sees no CUDA GPU: an NVIDIA GPU and a driver for CUDA "
                              f"{cuda_version or '13.2'} are needed (nvidia-smi shows the driver's CUDA version)")
    else:
        major, minor = capability
        arch = f"sm_{major}{minor}"
        built = {(int(m.group(1)), int(m.group(2))): a for a in arch_list
                 if (m := re.fullmatch(r"sm_(\d+)(\d)", a))}
        # Binary code runs on its own architecture and on later minors of the same major.
        runs = any(b_major == major and b_minor <= minor for b_major, b_minor in built)
        if not runs:
            older = major < 7 or (major == 7 and minor < 5)
            reason = " (CUDA 13 dropped Maxwell, Pascal and Volta)" if older else ""
            found.problems.append(f"this PyTorch build (CUDA {cuda_version}) has no kernels for {name}, {arch}{reason}; "
                                  f"it has {', '.join(built[k] for k in sorted(built))}")
        elif major < 8:
            found.warnings.append(f"{name} ({arch}) computes bf16 only through emulation: slower, and not tested")
        if (major, minor) != (8, 6):
            found.warnings.append(f"bit-identity was verified on {VALIDATED}; on {name} the images should match "
                                  "the original run on the same GPU, but this was not checked")
        if total_bytes and total_bytes < 6 * GiB - 256 * 2**20:
            found.warnings.append(f"{total_bytes / GiB:.1f} GiB of VRAM: below the 6 GB this was made for, large "
                                  "images may be refused")
    if free_disk_bytes is not None:
        need = 0 if weights_present else max(0, DOWNLOAD_PEAK_BYTES - downloaded_bytes)
        found.facts["disk_free_GB"] = round(free_disk_bytes / GB, 1)
        if downloaded_bytes and not weights_present:
            found.facts["downloaded_GB"] = round(downloaded_bytes / GB, 1)
        if free_disk_bytes < need:
            found.problems.append(f"{free_disk_bytes / GB:.1f} GB free on the disk of the weights, the download "
                                  f"needs about {need / GB:.1f} GB more"
                                  + (f" ({downloaded_bytes / GB:.1f} GB already downloaded)" if downloaded_bytes
                                     else ""))
        if lossless_present is not None:
            found.facts["compressed_weights"] = ", ".join(sorted(lossless_present)) or "none"
            missing = [c for c in LOSSLESS_BYTES if c not in lossless_present]
            # What the download leaves (a download that does not fit is the problem above)
            after = free_disk_bytes - (0 if weights_present else max(0, SNAPSHOT_BYTES - downloaded_bytes))
            if missing and free_disk_bytes >= need:
                fits, left = [], after  # the transformer first: it gains the most
                for component in missing:
                    if LOSSLESS_BYTES[component] + LOSSLESS_KEEP_FREE <= left:
                        fits.append(component)
                        left -= LOSSLESS_BYTES[component]
                if "transformer" in missing and "transformer" not in fits:
                    found.warnings.append(
                        f"the compressed copy of the transformer (optional, exact, faster from a slow disk: "
                        f"tools/convert_lossless.py) needs {LOSSLESS_BYTES['transformer'] / GB:.1f} GB more; the "
                        f"disk {'will have' if need else 'has'} {max(0, after) / GB:.1f} GB free")
                else:
                    found.facts["compressed_weights_room"] = ", ".join(fits) or "none"
    if pieces:
        found.facts["weights_pieces"] = ", ".join(f"{name} {count}" for name, (_, count) in pieces.items())
        slow = {name: (size, count) for name, (size, count) in pieces.items() if count and size / count < SMALL_PIECES_BYTES}
        if slow:
            found.warnings.append(
                "the weight files of " + ", ".join(f"{name} ({count} pieces, {size / count / 2**20:.1f} MiB each on "
                                                   f"average)" for name, (size, count) in slow.items())
                + " are stored in small pieces on the disk: they read about a third slower. Nothing is changed "
                "here; to fix it, copy each file, check that the copy has the same SHA-256 and put it in the "
                "original's place, or defragment the drive (`defrag C: /D` as administrator; Windows' "
                "'Optimize drives' usually only trims an SSD). See docs/disk-read.md")
    return found


def _existing(path):
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


def _device(path):
    """The disk a path is on, or would be on."""
    return _existing(path).stat().st_dev


def download_state(snapshot, staging=None):
    """Whether the download into ``snapshot`` is complete, and the bytes an interrupted one
    holds on the snapshot's disk, which count toward what it needs there:

    - the snapshot's files that ``CONVERSION.json`` records as done (those are kept; a file
      it does not record is fetched again beside the old one, so it does not count);
    - the staging area (by default ``.fetch-staging`` beside the snapshot, as
      ``tools/fetch_weights.py`` puts it), when it is on the same disk.
    """
    import json
    from pathlib import Path
    snapshot = Path(snapshot)
    staging = Path(staging) if staging else snapshot.parent / ".fetch-staging"
    try:
        record = json.loads((snapshot / "CONVERSION.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        record = {}
    complete = bool(record.get("converted_index_sha256"))
    held = 0
    for name, entry in (record.get("files") or {}).items():
        path = snapshot / name
        if isinstance(entry, dict) and entry.get("done") and path.is_file():
            held += path.stat().st_size
    if staging.is_dir() and _device(staging) == _device(snapshot):
        held += sum(path.stat().st_size for path in staging.rglob("*") if path.is_file())
    return complete, held


def pieces_state(snapshot):
    """Per weight directory of the snapshot (and of its compressed copy), ``(bytes, pieces)``
    of its ``*.safetensors`` files on the disk; None where the system cannot tell (not Windows)."""
    from pathlib import Path
    from .fileio import extents
    found = {}
    for root, suffix in ((Path(snapshot), ""), (Path(str(snapshot) + "-lossless"), " (compressed)")):
        for directory in sorted(p for p in root.glob("*") if p.is_dir()):
            files = sorted(directory.glob("*.safetensors"))
            if not files:
                continue
            counts = [extents(f) for f in files]
            if any(c is None for c in counts):
                return None
            found[directory.name + suffix] = (sum(f.stat().st_size for f in files), sum(len(c) for c in counts))
    return found


def lossless_state(snapshot):
    """The components whose compressed copy (SNAPSHOT-lossless) is complete."""
    from pathlib import Path
    from .budget import lossless_component
    snapshot = Path(snapshot)
    if not snapshot.is_dir():
        return []
    directory = Path(str(snapshot) + "-lossless")
    return [c for c in LOSSLESS_BYTES if lossless_component(snapshot, directory, c) is not None]


def run(snapshot="models/Z-Image-Turbo", staging=None, disk=True):
    """The findings for this computer: its GPU through PyTorch, the disk of ``snapshot``
    (``disk=False``: not the disk; the page's downloads check it per mode, docs/models.md)."""
    from pathlib import Path
    import torch
    snapshot = Path(snapshot)
    existing = _existing(snapshot)
    free = shutil.disk_usage(existing if existing.exists() else ".").free if disk else None
    complete, held = download_state(snapshot, staging)
    lossless = lossless_state(snapshot) if complete else []
    pieces = pieces_state(snapshot) if complete else None
    if not torch.cuda.is_available():
        return assess(False, cuda_version=torch.version.cuda, free_disk_bytes=free, weights_present=complete,
                      downloaded_bytes=held, lossless_present=lossless, pieces=pieces)
    properties = torch.cuda.get_device_properties(0)
    return assess(True, (properties.major, properties.minor), torch.cuda.get_arch_list(), properties.total_memory,
                  properties.name, torch.version.cuda, free, complete, held, lossless, pieces)


def report(found):
    lines = [f"{key}: {value}" for key, value in found.facts.items() if value is not None]
    lines += [f"problem: {text}" for text in found.problems]
    lines += [f"note: {text}" for text in found.warnings]
    lines.append("ok: this computer can run it" if found.ok else "not ok: see the problems above")
    return "\n".join(lines)
