"""Summarize a directory of capture manifests: timings, memory peaks and digests.

Writes ``summary.json`` next to the manifests (one record per item, with the image
digest and a digest of all tensor signatures) and prints per-resolution medians.
"""

import argparse
import hashlib
import json
from pathlib import Path
import statistics


def tensors_digest(tensors):
    return hashlib.sha256(json.dumps(tensors, sort_keys=True).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    records = []
    for path in sorted(args.directory.glob("*/manifest.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        item = m["item"]
        records.append({
            "id": item["id"], "size": f"{item['width']}x{item['height']}", "seed": item["seed"],
            "seconds": m["seconds"], "step_seconds": m["step_seconds"],
            "memory": m["memory"], "png_sha256": m["png_sha256"],
            "tensor_count": len(m["tensors"]), "tensors_digest": tensors_digest(m["tensors"]),
            "position_in_process": m.get("position_in_process"),
        })
        report = m.get("runtime_report")
        if report:
            records[-1]["runtime"] = {"io": report.get("io"), "phases": report.get("phases")}
    (args.directory / "summary.json").write_text(json.dumps(records, indent=1), encoding="utf-8")
    by_size = {}
    for r in records:
        by_size.setdefault(r["size"], []).append(r)
    print(f"{len(records)} items")
    for size, rows in sorted(by_size.items()):
        steady = [s for r in rows for s in r["step_seconds"][1:]]
        print(f"{size}: n={len(rows)} total median {statistics.median(r['seconds']['total'] for r in rows):.2f} s, "
              f"encode {statistics.median(r['seconds']['encode'] for r in rows):.2f}, "
              f"steady step {statistics.median(steady):.3f}, "
              f"decode {statistics.median(r['seconds']['decode'] for r in rows):.3f}, "
              f"device peak max {max(r['memory']['device_peak_MiB']['total'] for r in rows)} MiB, "
              f"torch reserved max {max(r['memory']['torch_max_reserved_GiB'] for r in rows):.2f} GiB")


if __name__ == "__main__":
    main()
