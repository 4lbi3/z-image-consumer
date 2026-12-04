"""Collect the consumer runs' manifests into one JSON-lines table for the time model.

usage: collect_runs.py RUNS_DIR OUT.jsonl

One line per image: request, runtime options, what the runtime chose (resident
blocks, slots, cache), measured phase times, steps, memory and I/O. Tensor
signatures are left out.
"""

import json
from pathlib import Path
import sys


def row(run, manifest):
    report = manifest.get("runtime_report")
    if report is None:
        return None
    phases = {}
    for phase in report["phases"]:
        if phase["phase"] == "text" and "prompt_cache" in phase:
            phases["prompt_cache"] = phase["prompt_cache"]
        phases.setdefault(phase["phase"], {}).update(phase)
    item = manifest["item"]
    environment = manifest.get("environment", {})
    return {
        "run": run, "id": item["id"], "width": item["width"], "height": item["height"],
        "prompt": item["prompt"], "position": manifest.get("position_in_process"),
        "device": environment.get("device"), "platform": environment.get("platform"),
        "options": report["options"], "context_MiB": report["context_MiB"],
        "allocator_cap_MiB": report["allocator_cap_MiB"],
        "text": phases.get("text"), "prompt_cache": phases.get("prompt_cache"),
        "transformer": phases.get("transformer"), "vae": phases.get("vae"),
        "io": report["io"], "ram_cache_MiB": report.get("ram_cache_MiB"), "ram_cache_plan": report.get("ram_cache_plan"),
        "seconds": manifest["seconds"], "step_seconds": manifest["step_seconds"], "memory": manifest["memory"],
        "plan": manifest.get("plan"),
    }


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    count = 0
    with out.open("w", encoding="utf-8") as handle:
        for path in sorted(root.glob("*/*/manifest.json")):
            manifest = json.loads(path.read_text(encoding="utf-8"))
            line = row(path.parent.parent.name, manifest)
            if line is not None:
                handle.write(json.dumps(line) + "\n")
                count += 1
    print(f"{count} images")


if __name__ == "__main__":
    main()
