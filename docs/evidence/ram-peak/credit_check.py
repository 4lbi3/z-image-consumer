"""What the plan credits to runtimes, measured (external review 6, option A2).

    python credit_check.py SNAPSHOT PROFILE [RUNTIMES] [VRAM/RAM]

Run from the repo root, with nothing else on the GPU. One process, as the server: the
engine's start (``start_rss``, with its CUDA context), then RUNTIMES runtimes (default 2),
each making one 512² exact image with a new prompt and then closed. Prints one JSON line
per runtime (GiB): the RSS when its image started, its peak, its RAM cache, the peak less
the cache, the quiet RSS after the image, the RSS after its close, the engine's credit
and what the next plan counts as held; then a summary line. Every reading follows
``release_host_memory``. No prompt, path or device identifier is written."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

from zimage_consumer.engine import Engine, Request, _rss_gib, release_host_memory  # noqa: E402

GiB = 2**30


def quiet():
    release_host_memory()
    return round(_rss_gib(), 3)


def main():
    snapshot, profile = sys.argv[1], sys.argv[2]
    count = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    vram, ram = (float(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "4/8").split("/"))
    started = time.monotonic()
    engine = Engine(snapshot, profile)
    engine.warm()
    lines = []
    for index in range(count):
        result = engine.generate(Request(f"a quiet street, study {index}", 512, 512, 7 + index, vram, ram, "exact"))
        memory = result.memory
        line = {"runtime": index + 1, "start": memory["process_rss_start_GiB"],
                "peak": memory["process_rss_peak_GiB"], "cache": memory["ram_cache_GiB"],
                "peak_less_cache": round(memory["process_rss_peak_GiB"] - memory["ram_cache_GiB"], 2),
                "quiet_after": quiet(), "planned_held_MiB": result.plan["memory"].get("held_MiB")}
        engine.drop_runtime()
        line["after_close"] = quiet()
        line["credit"] = round(engine.credit / GiB, 3)
        line["held_now"] = round(engine.held_extra()[0] / GiB, 3)
        lines.append(line)
        print(json.dumps(line), flush=True)
    first = lines[0]
    print(json.dumps({"start_rss": round(engine.start_rss / GiB, 3),
                      "base_rss": round(engine.machine.base_rss / GiB, 3),
                      "cap": round(engine._credit_cap() / GiB, 3),
                      "left_by_the_first": round(first["after_close"] - engine.start_rss / GiB, 3),
                      "peak_less_cache": [line["peak_less_cache"] for line in lines],
                      "seconds": round(time.monotonic() - started, 1)}), flush=True)


if __name__ == "__main__":
    main()
