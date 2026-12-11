"""What the process holds when an image starts, after the images before it (one process,
as the server). Steps: ITEM:MODE:VRAM/RAM[xN] (xN: a group of N prompts of that size).

    python held_check.py SNAPSHOT PROFILE OUT.jsonl [--exclusive] STEP...

Run from the repo root. One JSON line per image: the plan's RAM peak, the RSS when the
image started, its peak, the private peak, after the image; and its VRAM, three ways:

- ``allocator_peak_gib``: PyTorch's reserved peak (``torch.cuda.max_memory_reserved``,
  the engine's ``gpu_peak_GiB``). It counts the exact decode's overflow pool, and that
  pool puts a cuDNN workspace that does not fit in VRAM in mapped host RAM
  (``cudaHostAlloc``): the figure can exceed the VRAM the process uses.
- ``mapped_host_peak_gib``: the most of that pool's mapped host RAM at once.
- ``device_peak_gib``: the device's used memory as the driver counts it (NVML), sampled
  every 2 ms during the image, less what was used before this process made its CUDA
  context: VRAM only, this process's context included, as the VRAM budget counts it.
  ``within_vram`` compares it with the budget. The other programs' use is read once,
  before the context; when the GPU's use outside this process's allocator falls below
  the run's first reading (by more than ``DRIFT``) before or after an image, another
  program gave memory back, and the line has no verdict. That reading comes after the
  engine is built, so a program that gives memory back before it goes unseen (0.2.0's
  external review 7): the subtraction holds only on a GPU nothing else uses during the
  run, which the tool cannot see. So ``device_peak_gib`` and ``within_vram`` are given
  only with ``--exclusive``, the operator's word that the run has the GPU to itself (the
  VAST's runs: under its GPU lock, ``/workspace/LOCK.*``); without it they are null, and
  ``device_used_peak_gib``, the whole device's peak, other programs included, is the
  figure. The NVML device is the one the engine
  runs on: PyTorch's CUDA device matched to NVML by its UUID, with its PCI bus id
  checked (``device_identity``). When they do not match, or a sample fails, the line has
  no device figure and no ``within_vram`` (null): no verdict rather than one about
  another GPU (0.2.0's external review 6: NVML's first GPU was read whatever
  ``CUDA_VISIBLE_DEVICES`` chose).

The first line (``"step": "check"``) shows the two apart: 256 MiB allocated in the
overflow pool with no VRAM allowed, as PyTorch and as the driver count it. Linux or
Windows with NVIDIA's driver (NVML: ``libnvidia-ml.so.1``, ``nvml.dll``). No prompt, path
or device identifier written."""
import ctypes
import gc
import json
import os
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / "tools"))
import zimage_consumer  # noqa: F401
from zimage_consumer.engine import Engine, Request
from release_perf_check import corpus

NAMES = ("cat", "hanfu", "portrait", "landscape", "neon_sign", "anime")
GiB, MiB = 2**30, 2**20


class _NvmlMemory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _NvmlPci(ctypes.Structure):  # nvmlPciInfo_t
    _fields_ = [("busIdLegacy", ctypes.c_char * 16), ("domain", ctypes.c_uint), ("bus", ctypes.c_uint),
                ("device", ctypes.c_uint), ("pciDeviceId", ctypes.c_uint), ("pciSubSystemId", ctypes.c_uint),
                ("busId", ctypes.c_char * 32)]


def _nvml_library():
    if os.name != "nt":
        return ctypes.CDLL("libnvidia-ml.so.1")
    try:  # the driver puts it in System32
        return ctypes.CDLL("nvml.dll")
    except OSError:  # older drivers: beside nvidia-smi
        root = os.environ.get("ProgramW6432") or os.environ.get("ProgramFiles", r"C:\Program Files")
        return ctypes.CDLL(os.path.join(root, "NVIDIA Corporation", "NVSMI", "nvml.dll"))


class Nvml:
    """The few NVML calls the tool makes (ctypes, no extra package). Each raises
    RuntimeError when NVML returns an error."""

    def __init__(self):
        self.lib = _nvml_library()
        self._check(self.lib.nvmlInit_v2(), "init")

    @staticmethod
    def _check(code, what):
        if code != 0:
            raise RuntimeError(f"NVML: {what} failed ({code})")

    def count(self):
        count = ctypes.c_uint()
        self._check(self.lib.nvmlDeviceGetCount_v2(ctypes.byref(count)), "device count")
        return count.value

    def handle(self, index):
        handle = ctypes.c_void_p()
        self._check(self.lib.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(handle)), f"device {index}")
        return handle

    def handle_by_uuid(self, uuid):
        handle = ctypes.c_void_p()
        self._check(self.lib.nvmlDeviceGetHandleByUUID(uuid.encode(), ctypes.byref(handle)), "device by UUID")
        return handle

    def uuid(self, handle):
        buffer = ctypes.create_string_buffer(96)
        self._check(self.lib.nvmlDeviceGetUUID(handle, buffer, len(buffer)), "UUID")
        return buffer.value.decode()

    def pci(self, handle):
        """(domain, bus, device) of the device's PCI bus id."""
        info = _NvmlPci()
        self._check(self.lib.nvmlDeviceGetPciInfo_v3(handle, ctypes.byref(info)), "PCI information")
        return info.domain, info.bus, info.device

    def used(self, handle):
        info = _NvmlMemory()
        self._check(self.lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(info)), "memory information")
        return info.used


class DeviceMemory:
    """The used memory of the GPU the engine runs on, as its driver counts it (NVML):
    device memory only, every process's. Mapped host memory is not in it.

    Made before this process's CUDA context: it reads every GPU's used memory then (by
    UUID), as the CUDA devices' order need not be NVML's (``CUDA_VISIBLE_DEVICES``,
    ``CUDA_DEVICE_ORDER``). ``bind`` then matches PyTorch's device to its NVML device by
    UUID and checks their PCI bus ids: it returns what that GPU used before, or raises."""

    def __init__(self, nvml=None):
        self.nvml = nvml or Nvml()
        self.before = {}
        for index in range(self.nvml.count()):
            handle = self.nvml.handle(index)
            self.before[self.nvml.uuid(handle)] = self.nvml.used(handle)
        self.handle = None

    def bind(self, props):
        """``props``: ``torch.cuda.get_device_properties`` of the engine's device."""
        uuid = str(props.uuid)
        uuid = uuid if uuid.startswith(("GPU-", "MIG-")) else "GPU-" + uuid
        handle = self.nvml.handle_by_uuid(uuid)
        if self.nvml.uuid(handle) != uuid:
            raise RuntimeError("NVML returned another GPU for the CUDA device's UUID")
        cuda_pci = (props.pci_domain_id, props.pci_bus_id, props.pci_device_id)
        if tuple(self.nvml.pci(handle)) != cuda_pci:
            raise RuntimeError("the CUDA device and the NVML device have the same UUID and other PCI bus ids")
        if uuid not in self.before:
            raise RuntimeError("the CUDA device was not among NVML's GPUs before the CUDA context")
        self.handle = handle
        return self.before[uuid]

    def used(self):
        if self.handle is None:
            raise RuntimeError("no GPU matched (bind)")
        return self.nvml.used(self.handle)


def bind_device(memory):
    """``(memory, others, identity)``: the bound ``DeviceMemory``, what its GPU used before
    this process's context, and how it was matched; ``(None, None, why)`` when it was not."""
    import torch
    try:
        if memory is None:
            raise RuntimeError("NVML did not start")
        others = memory.bind(torch.cuda.get_device_properties(torch.cuda.current_device()))
        return memory, others, "matched by UUID and PCI bus id"
    except Exception as error:  # no verdict about a GPU that may not be the engine's
        return None, None, f"not matched: {error}"


class DevicePeak:
    """The highest ``DeviceMemory.used`` while it runs, sampled every ``period`` seconds.
    ``peak`` is None when there is no matched GPU or a sample failed (``error``)."""

    def __init__(self, memory, period=0.002):
        self.memory, self.period = memory, period
        self.stop = threading.Event()
        self.peak, self.error = None, None if memory is not None else "no matched GPU"

    def _take(self):
        try:
            used = self.memory.used()
        except Exception as error:
            self.error = str(error)
            return
        self.peak = used if self.peak is None else max(self.peak, used)

    def __enter__(self):
        if self.memory is not None:
            self._take()
            self.thread = threading.Thread(target=self._sample, daemon=True)
            self.thread.start()
        return self

    def _sample(self):
        while self.error is None and not self.stop.wait(self.period):
            self._take()

    def __exit__(self, *exc):
        if self.memory is None:
            return
        self.stop.set()
        self.thread.join()
        self._take()
        if self.error is not None:
            self.peak = None


# How far the GPU's use outside this process's allocator may fall below the run's first
# reading before the other programs' use (``others``, read once) no longer holds.
DRIFT = 64 * MiB


def outside_allocator(memory):
    """The matched GPU's used memory less PyTorch's reserved bytes: the other programs',
    this process's context and what it holds outside the allocator. None without a
    reading. It only grows with this process (kernels loaded, handles); a fall means
    another program gave memory back, which the device figure would credit to the engine."""
    import torch
    if memory is None:
        return None
    try:
        torch.cuda.synchronize()
        return memory.used() - torch.cuda.memory_reserved()
    except Exception:
        return None


def baseline_holds(floor, *readings):
    """Whether ``others`` still holds: every reading at least ``floor`` less ``DRIFT``."""
    return floor is not None and all(r is not None and r >= floor - DRIFT for r in readings)


def device_verdict(device, others, vram_gib, baseline=True, exclusive=False):
    """``(device_peak_gib, within_vram)``: both None without a whole sampling of the
    matched GPU, when the other programs' use fell during the run (``baseline``), or
    without ``exclusive`` (the run alone on the GPU, ``--exclusive``): the other programs'
    use read before the context holds only then."""
    if not exclusive:
        return None, None
    if device.peak is None or others is None or not baseline:
        return None, None
    peak = device.peak - others
    return round(peak / GiB, 2), peak <= vram_gib * GiB


MAPPED = {"peak": 0}  # the overflow pool's most mapped host RAM in one run, this image


def track_mapped():
    """Record each overflow pool run's mapped host peak (the exact decode's workspaces
    that did not fit in VRAM)."""
    from zimage_consumer import overflow
    run = overflow.OverflowPool.run

    def tracked(self, device_limit, function):
        try:
            return run(self, device_limit, function)
        finally:
            MAPPED["peak"] = max(MAPPED["peak"], self.peak_host)

    overflow.OverflowPool.run = tracked


def mapped_check(memory):
    """256 MiB in the overflow pool with no VRAM allowed: what PyTorch's reserved bytes and
    the driver's used memory each count of it."""
    import torch
    from zimage_consumer import overflow
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    pool, seen = overflow.OverflowPool(), {}

    def used():
        try:
            return memory.used() if memory is not None else None
        except Exception:  # no figure rather than no run
            return None

    def allocate():
        before = used()
        reserved = torch.cuda.memory_reserved()
        block = torch.empty(256 * MiB, dtype=torch.uint8, device="cuda")
        block.fill_(1)
        torch.cuda.synchronize()
        after = used()
        seen.update(allocated_mib=256, mapped_host_mib=pool.host_bytes // MiB,
                    allocator_reserved_mib=(torch.cuda.memory_reserved() - reserved) // MiB,
                    device_used_mib=(after - before) // MiB if None not in (before, after) else None)
        del block

    pool.run(0, allocate)
    return seen


def main():
    arguments = sys.argv[1:]
    exclusive = "--exclusive" in arguments  # the operator's word: nothing else uses the GPU meanwhile
    arguments = [a for a in arguments if a != "--exclusive"]
    snapshot, profile, out = Path(arguments[0]), Path(arguments[1]), Path(arguments[2])
    try:  # before this process's CUDA context: what each GPU used then
        memory = DeviceMemory()
    except Exception as error:
        print(f"NVML: {error}: no device figures", file=sys.stderr)
        memory = None
    engine = Engine(snapshot, profile)
    memory, others, identity = bind_device(memory)
    track_mapped()
    items = corpus()
    import psutil
    process = psutil.Process()
    with open(out, "a", encoding="utf-8") as f:
        record = {"step": "check", "device_identity": identity, "exclusive": exclusive,
                  "others_mib": others // MiB if others is not None else None, **mapped_check(memory)}
        floor = outside_allocator(memory)  # the context made: the run's first reading
        f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        kept = []
        for index, step in enumerate(arguments[3:]):
            if step.startswith("hold:"):  # memory the process keeps, as a tool run beside it
                block = bytearray(int(float(step[5:]) * 2**30))
                for offset in range(0, len(block), 4096):
                    block[offset] = 1
                kept.append(block)
                del block
                record = {"index": index, "step": step, "rss_gib": round(process.memory_info().rss / 2**30, 2)}
                f.write(json.dumps(record) + "\n")
                print(json.dumps(record), flush=True)
                continue
            if step == "free":
                kept.clear()
                record = {"index": index, "step": step, "rss_gib": round(process.memory_info().rss / 2**30, 2)}
                f.write(json.dumps(record) + "\n")
                print(json.dumps(record), flush=True)
                continue
            item_id, mode, budgets = step.split(":")
            count = 1
            if "x" in budgets:
                budgets, count = budgets.split("x")
                count = int(count)
            vram, ram = (float(v) for v in budgets.split("/"))
            item = items[item_id]
            resolution = item_id.split("-")[-2]
            requests = []
            for k in range(count):
                name = item_id.split("-")[0] if k == 0 else NAMES[k % len(NAMES)]
                other = items[f"{name}-{resolution}-s42"] if k else item
                requests.append(Request(other["prompt"], item["width"], item["height"], item["seed"], vram, ram, mode))
            info = process.memory_info()
            before = {"rss": info.rss, "private": getattr(info, "private", None)}
            gc.collect()
            info = process.memory_info()
            after_gc = {"rss": info.rss, "private": getattr(info, "private", None)}
            MAPPED["peak"] = 0
            start = outside_allocator(memory)
            try:
                with DevicePeak(memory) as device:
                    results = engine.generate_group(requests) if count > 1 else [engine.generate(requests[0])]
            except Exception as error:  # budget.Infeasible: recorded, the sequence goes on
                record = {"index": index, "step": step, "refused": f"{type(error).__name__}: {str(error)[:200]}"}
                f.write(json.dumps(record) + "\n")
                print(json.dumps(record), flush=True)
                continue
            r = results[-1]
            m = r.memory
            end = outside_allocator(memory)
            baseline = baseline_holds(floor, start, end)
            device_peak, within_vram = device_verdict(device, others, vram, baseline, exclusive)
            if memory is not None and not baseline and device.error is None:
                device.error = "the other programs' use of the GPU fell during the run: no verdict"
            if memory is not None and not exclusive and device.error is None:
                device.error = "the GPU was not stated to be this run's alone (--exclusive): no per-process verdict"
            info = process.memory_info()
            record = {"index": index, "step": step, "profile": r.plan["profile"],
                      "planned_ram_peak_gib": round(r.plan["memory"]["ram_peak_MiB"] / 1024, 2),
                      "ram_cache_gib": m.get("ram_cache_GiB"), "held_mib": r.plan["memory"].get("held_MiB"),
                      "rss_quiet_gib": round(before["rss"] / 2**30, 2),
                      "rss_after_gc_gib": round(after_gc["rss"] / 2**30, 2),
                      "private_quiet_gib": round(before["private"] / 2**30, 2) if before["private"] else None,
                      "rss_start_gib": m.get("process_rss_start_GiB"), "rss_peak_gib": m.get("process_rss_peak_GiB"),
                      "private_peak_gib": m.get("process_private_peak_GiB"), "rss_after_gib": m.get("process_rss_GiB"),
                      "private_after_gib": round(info.private / 2**30, 2) if hasattr(info, "private") else None,
                      "allocator_peak_gib": m.get("gpu_peak_GiB"),
                      "mapped_host_peak_gib": round(MAPPED["peak"] / GiB, 2),
                      "device_peak_gib": device_peak, "device_error": device.error,
                      "device_used_peak_gib": round(device.peak / GiB, 2) if device.peak is not None else None,
                      "planned_vram_peak_gib": round(r.plan["memory"]["vram_peak_MiB"] / 1024, 2),
                      "seconds": r.seconds.get("total"),
                      "within_ram": (m.get("process_rss_peak_GiB") or 0) <= ram,
                      "within_vram": within_vram}
            del results, r
            f.write(json.dumps(record) + "\n")
            f.flush()
            print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
