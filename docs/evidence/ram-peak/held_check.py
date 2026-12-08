"""What the process holds when an image starts, after the images before it (one process,
as the server). Steps: ITEM:MODE:VRAM/RAM[xN] (xN: a group of N prompts of that size).

    python held_check.py SNAPSHOT PROFILE OUT.jsonl STEP...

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
  ``within_vram`` compares it with the budget.

The first line (``"step": "check"``) shows the two apart: 256 MiB allocated in the
overflow pool with no VRAM allowed, as PyTorch and as the driver count it. Linux or
Windows with NVIDIA's driver (NVML). No prompt or path written."""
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


class DeviceMemory:
    """The GPU's used memory as its driver counts it (NVML): device memory only, every
    process's. Mapped host memory is not in it."""

    def __init__(self, index=0):
        self.lib = ctypes.CDLL("nvml.dll" if os.name == "nt" else "libnvidia-ml.so.1")
        if self.lib.nvmlInit_v2() != 0:
            raise RuntimeError("NVML did not start")
        self.handle = ctypes.c_void_p()
        if self.lib.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(self.handle)) != 0:
            raise RuntimeError(f"NVML: no GPU {index}")

    def used(self):
        info = _NvmlMemory()
        if self.lib.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(info)) != 0:
            raise RuntimeError("NVML: no memory information")
        return info.used


class DevicePeak:
    """The highest ``DeviceMemory.used`` while it runs, sampled every ``period`` seconds."""

    def __init__(self, memory, period=0.002):
        self.memory, self.period = memory, period
        self.stop = threading.Event()

    def __enter__(self):
        self.peak = self.memory.used()
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()
        return self

    def _sample(self):
        while not self.stop.wait(self.period):
            self.peak = max(self.peak, self.memory.used())

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self.peak = max(self.peak, self.memory.used())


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

    def allocate():
        used, reserved = memory.used(), torch.cuda.memory_reserved()
        block = torch.empty(256 * MiB, dtype=torch.uint8, device="cuda")
        block.fill_(1)
        torch.cuda.synchronize()
        seen.update(allocated_mib=256, mapped_host_mib=pool.host_bytes // MiB,
                    allocator_reserved_mib=(torch.cuda.memory_reserved() - reserved) // MiB,
                    device_used_mib=(memory.used() - used) // MiB)
        del block

    pool.run(0, allocate)
    return seen


def main():
    snapshot, profile, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    memory = DeviceMemory()
    others = memory.used()  # before this process's CUDA context: the other processes'
    engine = Engine(snapshot, profile)
    track_mapped()
    items = corpus()
    import psutil
    process = psutil.Process()
    with open(out, "a", encoding="utf-8") as f:
        record = {"step": "check", "others_mib": others // MiB, **mapped_check(memory)}
        f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        kept = []
        for index, step in enumerate(sys.argv[4:]):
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
                      "device_peak_gib": round((device.peak - others) / GiB, 2),
                      "planned_vram_peak_gib": round(r.plan["memory"]["vram_peak_MiB"] / 1024, 2),
                      "seconds": r.seconds.get("total"),
                      "within_ram": (m.get("process_rss_peak_GiB") or 0) <= ram,
                      "within_vram": device.peak - others <= vram * GiB}
            del results, r
            f.write(json.dumps(record) + "\n")
            f.flush()
            print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
