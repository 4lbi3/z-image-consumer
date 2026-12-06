"""Disk I/O per run and per image, from ``tools/io_run.py`` records.

usage: python tools/io_report.py DISK RECORD.json [RECORD.json ...]

DISK is the disk of the weights and of the outputs (``PhysicalDrive0``). For each record:
its seconds, the images of its run (``manifest.json`` files in the run directory named
by the command's third argument), the bytes the process read and wrote, the bytes the
disk read and wrote (every process), and the same per image. An ``--idle`` record gives
the OS's own rate, and each run's disk writes are also shown less that rate over its time.
"""

import json
from pathlib import Path
import sys


def main():
    disk, paths = sys.argv[1], [Path(p) for p in sys.argv[2:]]
    records = [(p.stem.removeprefix("io-"), json.loads(p.read_text(encoding="utf-8"))) for p in paths]
    idle = next((r for _, r in records if r["command"][0] == "idle"), None)
    rate = (idle["disks"][disk]["write_bytes"] / idle["seconds"]) if idle else 0.0
    read_rate = (idle["disks"][disk]["read_bytes"] / idle["seconds"]) if idle else 0.0
    if idle:
        print(f"idle {idle['seconds']:.0f} s: disk writes {rate / 1e6:.2f} MB/s, reads {read_rate / 1e6:.2f} MB/s (the OS)")
    print(f"{'run':16s} {'s':>6} {'img':>4} {'proc read GB':>12} {'proc write MB':>13} {'disk read GB':>12} "
          f"{'disk write MB':>13} {'net of idle':>11} | per image: {'read GB':>7} {'proc write MB':>13} "
          f"{'disk write MB':>13}")
    for name, r in records:
        if r["command"][0] == "idle":
            continue
        images = 0
        if r["command"][0].endswith("capture.py") and len(r["command"]) > 3:
            images = len(list(Path(r["command"][3]).glob("*/manifest.json")))
        d, p = r["disks"][disk], r["process"]
        net = d["write_bytes"] - rate * r["seconds"]
        n = max(images, 1)
        print(f"{name:16s} {r['seconds']:6.0f} {images:4d} {p['read_bytes'] / 1e9:12.2f} {p['write_bytes'] / 1e6:13.1f} "
              f"{d['read_bytes'] / 1e9:12.2f} {d['write_bytes'] / 1e6:13.1f} {net / 1e6:11.1f} | "
              f"{p['read_bytes'] / 1e9 / n:7.2f} {p['write_bytes'] / 1e6 / n:13.1f} {net / 1e6 / n:13.1f}")


if __name__ == "__main__":
    main()
