"""Can this computer run it? Checked before the 32.5 GB download.

- **CUDA and the GPU.** PyTorch must see an NVIDIA GPU, and its build must have kernels
  for the GPU's architecture. The pinned build (CUDA 13.2) has kernels from Turing
  (sm_75) on: CUDA 13 dropped Maxwell, Pascal and Volta, so those cards cannot run it.
- **bf16.** The model runs in bf16. Ampere (sm_80) and newer compute it natively;
  Turing only through emulation, slower and not tested here.
- **What was validated.** Bit-identity was verified on two RTX 3060 (Ampere, sm_86): a
  Laptop 6 GB on Windows 11 and a 12 GB card on Linux. Other GPUs should work, but their
  bits match the original only on the same GPU, and nobody has checked them yet.
- **Disk.** The weights take 20 GB; the download needs about 10 GB more for a while.

``python -m zimage_consumer check`` prints the findings; exit status 1 when a problem
stops it from running.
"""

from dataclasses import dataclass, field
import re
import shutil

GB = 10**9
GiB = 2**30
WEIGHTS_BYTES = 20 * GB
DOWNLOAD_EXTRA_BYTES = 10 * GB
VALIDATED = "RTX 3060 Laptop 6 GB (Windows 11) and RTX 3060 12 GB (Linux), both sm_86"


@dataclass
class Findings:
    problems: list = field(default_factory=list)  # it cannot run
    warnings: list = field(default_factory=list)  # it may run, untested or slower
    facts: dict = field(default_factory=dict)

    @property
    def ok(self):
        return not self.problems


def assess(cuda_available, capability=None, arch_list=(), total_bytes=0, name="", cuda_version=None,
           free_disk_bytes=None, weights_present=False):
    """The findings for a GPU and a disk, without touching either (testable)."""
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
        need = 0 if weights_present else WEIGHTS_BYTES + DOWNLOAD_EXTRA_BYTES
        found.facts["disk_free_GB"] = round(free_disk_bytes / GB, 1)
        if free_disk_bytes < need:
            found.problems.append(f"{free_disk_bytes / GB:.0f} GB free on the disk of the weights, the download "
                                  f"needs about {need / GB:.0f} GB")
    return found


def run(snapshot="models/Z-Image-Turbo"):
    """The findings for this computer: its GPU through PyTorch, the disk of ``snapshot``."""
    from pathlib import Path
    import torch
    snapshot = Path(snapshot)
    existing = snapshot
    while not existing.exists() and existing != existing.parent:
        existing = existing.parent
    free = shutil.disk_usage(existing if existing.exists() else ".").free
    weights = (snapshot / "CONVERSION.json").exists()
    if not torch.cuda.is_available():
        return assess(False, cuda_version=torch.version.cuda, free_disk_bytes=free, weights_present=weights)
    properties = torch.cuda.get_device_properties(0)
    return assess(True, (properties.major, properties.minor), torch.cuda.get_arch_list(), properties.total_memory,
                  properties.name, torch.version.cuda, free, weights)


def report(found):
    lines = [f"{key}: {value}" for key, value in found.facts.items() if value is not None]
    lines += [f"problem: {text}" for text in found.problems]
    lines += [f"note: {text}" for text in found.warnings]
    lines.append("ok: this computer can run it" if found.ok else "not ok: see the problems above")
    return "\n".join(lines)
