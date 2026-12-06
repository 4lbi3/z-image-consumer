"""Disk I/O of one run: bytes read and written by the process itself and by each disk.

usage: python tools/io_run.py OUT.json -- SCRIPT.py [ARGS ...]   (the script runs in this process)
       python tools/io_run.py OUT.json --idle SECONDS            (a baseline: the OS alone)

The script runs in this Python process (``runpy``), so ``psutil.Process().io_counters()``
read after it returns counts every byte it read or wrote, with no polling. On Windows
these counters count all of the process's I/O operations (files, and devices or pipes
if any), whether or not the OS cache served them. ``psutil.disk_io_counters(perdisk=True)``
before and after gives what reached each disk, from every process on the machine: the
OS's own writes are in it, which an idle run of comparable length measures. The other
processes' own counters, before and after, name who wrote the rest (``System`` is the
kernel: the page file and the file cache's delayed writes), with the page file's use
before and after. Nothing in
the product is changed. The script's exit status is kept.
"""

import json
from pathlib import Path
import runpy
import sys
import time

import psutil


def disks():
    return {name: c._asdict() for name, c in psutil.disk_io_counters(perdisk=True).items()}


def processes():
    counters = {}
    for process in psutil.process_iter(["name"]):
        try:
            counters[process.pid] = (process.info["name"], process.io_counters().write_bytes)
        except (psutil.Error, OSError):
            continue
    return counters


def main():
    out = Path(sys.argv[1])
    rest = sys.argv[2:]
    others, swap_before = processes(), psutil.swap_memory().used
    before, started = disks(), time.monotonic()
    process_before = psutil.Process().io_counters()._asdict()
    status = 0
    if rest[:1] == ["--idle"]:
        time.sleep(float(rest[1]))
        command = ["idle", rest[1]]
    else:
        assert rest[:1] == ["--"], __doc__
        command = rest[1:]
        sys.argv = command
        sys.path.insert(0, str(Path(command[0]).resolve().parent))
        try:
            runpy.run_path(command[0], run_name="__main__")
        except SystemExit as exit:
            status = exit.code if isinstance(exit.code, int) else (0 if exit.code is None else 1)
    process = psutil.Process().io_counters()._asdict()
    after = disks()
    writers = {}
    for pid, (name, written) in processes().items():
        if pid in others and others[pid][0] == name and pid != psutil.Process().pid:
            writers[name] = writers.get(name, 0) + written - others[pid][1]
    record = {"command": command, "seconds": round(time.monotonic() - started, 1), "status": status,
              "process": {k: process[k] - process_before.get(k, 0) for k in process},
              "disks": {name: {k: after[name][k] - before[name][k] for k in ("read_bytes", "write_bytes",
                                                                             "read_count", "write_count")}
                        for name in after if name in before},
              "top_writers": dict(sorted(((n, w) for n, w in writers.items() if w > 0), key=lambda x: -x[1])[:6]),
              "swap_used_before": swap_before, "swap_used_after": psutil.swap_memory().used}
    out.write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(f"io: process read {record['process']['read_bytes'] / 1e9:.2f} GB, written "
          f"{record['process']['write_bytes'] / 1e9:.3f} GB; disks "
          + ", ".join(f"{n} read {d['read_bytes'] / 1e9:.2f} GB written {d['write_bytes'] / 1e9:.3f} GB"
                      for n, d in record["disks"].items()), flush=True)
    sys.exit(status)


if __name__ == "__main__":
    main()
