"""RSS timeline per image, per phase: where an image's host RAM peak happens.

    python ram_trace.py SNAPSHOT PROFILE OUT.jsonl --items ID... [--vram 5.5 --ram 8] [--mode performance]
                        [--text fp8] [--dit convrot]

Each image: its plan's RAM figures, the RSS at each phase boundary, the max within
each phase, and at the RSS peak: the device memory in use (all processes, from
cudaMemGetInfo), the RAM cache's bytes, and the pinned buffers whose close failed
(BufferError: a view kept them). Run from the repo root. No prompt and no path is written."""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / "tools"))
import zimage_consumer  # noqa: F401  (pins Triton's FP fusion before torch)
from zimage_consumer import engine as engine_module
from zimage_consumer import streaming

TIMELINE = []
LOCK = threading.Lock()
STATE = {"engine": None, "close_failed": 0, "closed": 0, "pinned": 0}

_close = streaming.PinnedBuffer.close
_init = streaming.PinnedBuffer.__init__


def counted_init(self, nbytes):
    _init(self, nbytes)
    STATE["pinned"] += 1


def counted_close(self):
    if self.tensor is None:
        return
    import torch
    torch.cuda.cudart().cudaHostUnregister(self.tensor.data_ptr())
    self.tensor = None
    STATE["closed"] += 1
    try:
        self.mapping.close()
    except BufferError:
        STATE["close_failed"] += 1


streaming.PinnedBuffer.__init__ = counted_init
streaming.PinnedBuffer.close = counted_close


def sample():
    import psutil
    import torch
    info = psutil.Process().memory_info()
    rss = info.rss
    private = getattr(info, "private", getattr(info, "vms", 0))
    try:
        free, total = torch.cuda.mem_get_info()
        device = total - free
    except Exception:
        device = -1
    cache = -1
    engine = STATE["engine"]
    try:
        runtime = engine.runtime if engine is not None else None
        if runtime is not None:
            cache = sum(b.nbytes for b in list(runtime.engine.cache.values()))
    except Exception:
        pass
    return (time.monotonic(), rss, device, cache, private)


class TracingRss(engine_module.PeakRss):
    def __init__(self, interval=0.02):
        with LOCK:
            TIMELINE.append(sample())
        super().__init__(interval)

    def _sample(self, interval):
        while not self._stopped.wait(interval):
            try:
                s = sample()
            except Exception:
                return
            self.peak = max(self.peak, s[1])
            with LOCK:
                TIMELINE.append(s)


engine_module.PeakRss = TracingRss
G = 2**30


def main():
    import psutil
    from release_perf_check import corpus
    from zimage_consumer.engine import Engine, Request
    a = argparse.ArgumentParser()
    a.add_argument("snapshot", type=Path)
    a.add_argument("profile", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--items", nargs="+", required=True)
    a.add_argument("--vram", type=float, default=5.5)
    a.add_argument("--ram", type=float, default=8.0)
    a.add_argument("--mode", default="performance")
    a.add_argument("--text", help="force the text encoder's kind (fp8, bf16)")
    a.add_argument("--dit", help="force the transformer's kind")
    a.add_argument("--refs", type=Path, nargs="+", help="as release_perf_check quality: compare after each image")
    a.add_argument("--probe", type=Path)
    args = a.parse_args()
    engine = Engine(args.snapshot, args.profile)
    STATE["engine"] = engine
    if args.text:
        engine.allowed["text"] = {args.text}
    if args.dit:
        engine.allowed["dit"] = {args.dit}
    items = corpus()
    proc = psutil.Process()
    for index, item_id in enumerate(args.items):
        item = items[item_id]
        TIMELINE.clear()
        events = []
        counts = dict(STATE)

        def progress(event):
            events.append((time.monotonic(), event.get("phase"), event.get("step")))

        request = Request(item["prompt"], item["width"], item["height"], item["seed"], args.vram, args.ram, args.mode)
        info = proc.memory_info()
        before = info.rss
        lifetime_before = getattr(info, "peak_wset", 0)
        started = time.monotonic()
        result = engine.generate(request, progress=progress)
        info = proc.memory_info()
        after = info.rss
        lifetime_after_image = getattr(info, "peak_wset", 0)
        compared = None
        if args.refs:
            import numpy as np
            from quality import load, psnr, ssim
            image = np.asarray(result.image.convert("RGB"))
            exact = load(next(d / item_id / "image.png" for d in args.refs if (d / item_id / "image.png").is_file()))
            compared = {"psnr_db": round(psnr(image, exact), 2), "ssim": round(ssim(image, exact), 4)}
            if args.probe:
                probe = load(args.probe / item_id / "image.png")
                compared["vs_probe_psnr_db"] = round(psnr(image, probe), 2)
                compared["probe_ssim"] = round(ssim(probe, exact), 4)
        info = proc.memory_info()
        lifetime_after_compare = getattr(info, "peak_wset", 0)
        plan = result.plan
        bounds = [(t, f"{p}{'' if s is None else s}") for t, p, s in events if p != "plan"]
        bounds.append((time.monotonic(), "end"))

        def phase_of(t):
            name = "pre"
            for bt, bn in bounds:
                if t >= bt:
                    name = bn
            return name
        per_phase = {}
        for t, rss, *_ in TIMELINE:
            name = phase_of(t)
            per_phase[name] = max(per_phase.get(name, 0), rss)
        top = max(TIMELINE, key=lambda x: x[1])
        record = {
            "index": index, "item": item_id, "vram_gib": args.vram, "ram_gib": args.ram,
            "profile": plan["profile"], "prompt_cached": plan["request"].get("prompt_cached"),
            "planned_ram_peak_GiB": round(plan["memory"]["ram_peak_MiB"] / 1024, 2),
            "planned_decode_host_GiB": round(plan["memory"]["decode_host_MiB"] / 1024, 2),
            "ram_cache_GiB": plan["runtime"]["ram_cache_gib"], "dit_cache_blocks": plan["runtime"]["dit_cache_blocks"],
            "layout": plan["layout"], "seconds": result.seconds,
            "rss_before_GiB": round(before / G, 2), "rss_after_GiB": round(after / G, 2),
            "rss_peak_GiB": round(top[1] / G, 2), "peak_at_s": round(top[0] - started, 2),
            "peak_phase": phase_of(top[0]),
            "device_used_at_peak_GiB": round(top[2] / G, 2),
            "device_used_max_GiB": round(max(s[2] for s in TIMELINE) / G, 2),
            "cache_at_peak_GiB": round(top[3] / G, 2),
            "cache_max_GiB": round(max(s[3] for s in TIMELINE) / G, 2),
            "private_at_peak_GiB": round(top[4] / G, 2), "private_max_GiB": round(max(s[4] for s in TIMELINE) / G, 2),
            "lifetime_peak_wset_GiB": {"before": round(lifetime_before / G, 2),
                                       "after_image": round(lifetime_after_image / G, 2),
                                       "after_compare": round(lifetime_after_compare / G, 2)},
            "rss_after_compare_GiB": round(info.rss / G, 2), "compared": compared,
            "pinned_new": STATE["pinned"] - counts["pinned"], "closed": STATE["closed"] - counts["closed"],
            "close_failed": STATE["close_failed"] - counts["close_failed"],
            "phase_max_GiB": {k: round(v / G, 2) for k, v in per_phase.items()},
            "phase_start_s": {n: round(t - started, 2) for t, n in bounds},
            "memory": result.memory,
        }
        with open(args.out, "a", encoding="utf-8") as out:
            out.write(json.dumps(record) + "\n")
        print(json.dumps({k: record[k] for k in (
            "index", "item", "prompt_cached", "dit_cache_blocks", "planned_ram_peak_GiB", "rss_before_GiB",
            "rss_peak_GiB", "rss_after_GiB", "peak_phase", "private_at_peak_GiB", "private_max_GiB",
            "lifetime_peak_wset_GiB", "rss_after_compare_GiB", "device_used_at_peak_GiB", "cache_at_peak_GiB",
            "pinned_new", "closed", "close_failed")}), flush=True)


if __name__ == "__main__":
    main()
