"""Triton for the ConvRot transformer, installed on the user's click (docs/models.md).

ConvRot runs through ``torch.compile`` (zimage_consumer/compiled.py), whose kernels
are Triton's. PyTorch's Linux wheels bring Triton with them; on Windows it is the
separate ``triton-windows`` package, whose version must match PyTorch's. It is not in
``pyproject.toml``: re-locking with the installed uv rewrites the NVIDIA markers of the
lock, so the package is installed into the project's environment on request, pinned
here, and checked by compiling one small function on the GPU. When either step fails,
the performance mode falls back to the FP8 transformer if installed, otherwise
to the exact weights.

PyTorch decides once per process whether Triton is there: ``torch._dynamo`` asks when it
is imported, which building the engine does. A Triton installed while the server runs
is therefore used only after a restart: the engine sees it (``usable_here``) and the
page asks for one; until then the performance mode plans without ConvRot.

``uv sync`` removes packages the lock does not list: install.bat runs ``uv sync
--inexact``, and ``uv run`` does not remove them either. After an exact sync the check
finds Triton missing and the page offers it again.
"""

from importlib import metadata
import os
from pathlib import Path
import shutil
import sys

# PyTorch minor version -> the triton-windows release built for it.
PINS = {"2.15": "3.9.0.post30"}
TEST = """
import os
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")  # as zimage_consumer pins it
import torch
def f(x):
    return torch.relu(x) * 2.0 + 1.0
x = torch.randn(4096, device="cuda")
compiled = torch.compile(f)
assert torch.allclose(compiled(x), f(x)), "compiled result differs"
print("triton ok", flush=True)
"""
TEST_SECONDS = 900  # the first compile on Windows builds Triton's runtime


def version(distribution):
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def torch_version():
    return version("torch")


def triton_version():
    """The installed Triton: (distribution, version) or None."""
    for name in ("triton-windows", "triton"):
        found = version(name)
        if found:
            return name, found
    return None


def pin(torch_ver=None, windows=None):
    """The ``triton-windows`` requirement for this PyTorch; None where Triton comes with
    PyTorch (not Windows); raises ValueError for a PyTorch without a pin here."""
    windows = sys.platform == "win32" if windows is None else windows
    if not windows:
        return None
    torch_ver = torch_ver or torch_version() or ""
    minor = ".".join(torch_ver.split("+")[0].split(".")[:2])
    if minor not in PINS:
        raise ValueError(f"no triton-windows pinned for PyTorch {torch_ver}: known {', '.join(sorted(PINS))}")
    return f"triton-windows=={PINS[minor]}"


def find_uv():
    found = shutil.which("uv")
    if found:
        return found
    home = Path(os.environ.get("USERPROFILE") or Path.home())
    for candidate in (home / ".local" / "bin" / "uv.exe", home / ".local" / "bin" / "uv"):
        if candidate.is_file():
            return str(candidate)
    return None


def install_command(requirement, python=None, uv=None):
    """The command that installs ``requirement`` into the environment of ``python``: uv's,
    or pip's when that environment has pip. A uv environment has no pip (install.bat makes
    one): without uv the install cannot run, and ValueError says how to fix it."""
    python = python or sys.executable
    uv = uv or find_uv()
    if uv:
        return [uv, "pip", "install", "--python", python, requirement]
    if has_pip(python):
        return [python, "-m", "pip", "install", requirement]
    raise ValueError("uv not found, and this environment has no pip: install uv (https://docs.astral.sh/uv/, "
                     "as install.bat does) or put it on the PATH, restart the server, then install Triton again; "
                     f"or run: uv pip install --python \"{python}\" {requirement}")


def has_pip(python=None):
    """Whether ``python``'s environment can run ``python -m pip``."""
    import importlib.util
    import subprocess
    if python is None or Path(python).resolve() == Path(sys.executable).resolve():
        return importlib.util.find_spec("pip") is not None
    from .downloads import run_helper  # the manager's processes: none outlives it
    try:
        return run_helper([python, "-c", "import pip"], timeout=60)[0] == 0
    except (OSError, subprocess.SubprocessError):
        return False


def test_command(python=None):
    return [python or sys.executable, "-c", TEST]


def usable_here():
    """Whether this process can compile with Triton. PyTorch caches its first answer
    (``has_triton``, and the inductor's modules decide on it when imported), so the
    first question must come after the install: the import system's caches are
    dropped first, for a package installed since the process started. A "no" given
    before stays: only a new process can use Triton then."""
    import importlib
    import torch.utils._triton as found
    if not found.has_triton.cache_info().currsize and not found.has_triton_package.cache_info().currsize:
        importlib.invalidate_caches()  # not asked yet: find what was installed since
    return found.has_triton()


def state(record=None):
    """What the page shows. ``record``: the last check (``Manager`` keeps it in the
    registry's records under ``triton``). Available only when the check passed with the
    PyTorch and Triton installed now."""
    record = record or {}
    torch_ver, found = torch_version(), triton_version()
    try:
        wanted = pin(torch_ver)
    except ValueError as error:
        wanted, problem = None, str(error)
    else:
        problem = None
    installed = found[1] if found else None
    checked = (record.get("ok") and record.get("torch") == torch_ver and record.get("triton") == installed
               and installed is not None)
    if checked:
        status = "available"
    elif record.get("ok") is False and record.get("torch") == torch_ver:
        status = "failed"
    elif installed:
        status = "installed"  # not checked yet with this PyTorch
    else:
        status = "missing"
    return {"id": "triton", "state": status, "torch": torch_ver, "triton": installed, "pin": wanted,
            "problem": problem, "error": record.get("error") if status == "failed" else None,
            "checked": record.get("checked")}
