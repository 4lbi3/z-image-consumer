"""What the process holds when an image starts, after the images before it (one process,
as the server). Steps: ITEM:MODE:VRAM/RAM[xN] (xN: a group of N prompts of that size).

    python held_check.py SNAPSHOT PROFILE OUT.jsonl STEP...

Run from the repo root. One JSON line per image: the plan's RAM peak, the RSS when the
image started, its peak, the private peak, after the image. No prompt or path written."""
import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / "tools"))
import zimage_consumer  # noqa: F401
from zimage_consumer.engine import Engine, Request
from release_perf_check import corpus

NAMES = ("cat", "hanfu", "portrait", "landscape", "neon_sign", "anime")


def main():
    snapshot, profile, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    engine = Engine(snapshot, profile)
    items = corpus()
    import psutil
    process = psutil.Process()
    with open(out, "a", encoding="utf-8") as f:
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
            try:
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
                      "vram_peak_gib": m.get("gpu_peak_GiB"), "seconds": r.seconds.get("total"),
                      "within_ram": (m.get("process_rss_peak_GiB") or 0) <= ram}
            del results, r
            f.write(json.dumps(record) + "\n")
            f.flush()
            print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
