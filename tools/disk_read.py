"""How fast the weight files read, and why: unbuffered reads as the runtime does them.

usage:
  python tools/disk_read.py extents FILE...
      fragments (extents) of each file, from ``fsutil file queryextents`` (Windows, no admin)
  python tools/disk_read.py blocks COMPONENT_DIR [--threads N] [--chunk-mib M] [--limit-gib G]
      every block (``layers.N``, ``noise_refiner.N``, ``context_refiner.N``) read as the runtime
      reads it: its spans (tensor ranges merged across gaps up to 1 MiB, aligned), unbuffered;
      ``--threads`` > 1 splits each span into chunks read at the same time
  python tools/disk_read.py files FILE... [--threads N] [--chunk-mib M]
      each whole file, unbuffered, in chunks, with the rate over time
  python tools/disk_read.py interleave SCRATCH_DIR [--size-mib S] [--chunk-mib M]
      the mechanism: writes S MiB alone, then two files of S MiB at the same time in chunks of
      M MiB (as two downloads or copies at once), counts their fragments, and deletes them

Unbuffered reads (``FILE_FLAG_NO_BUFFERING`` on Windows, ``O_DIRECT`` elsewhere) bypass the
operating system's cache: every byte comes from the disk, whatever was read before. Only
``interleave`` writes, and only its own files in SCRATCH_DIR. JSON lines with ``--json OUT``.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import mmap
import os
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from zimage_consumer.fileio import PositionalFile, extents  # noqa: E402
from zimage_consumer.streaming import FILE_ALIGN, MERGE_GAP  # noqa: E402
from zimage_consumer.weights import index_directory  # noqa: E402

MiB = 1 << 20


def spans_of(refs):
    """File spans of a group of tensors, as ``streaming.Unit`` computes them: (path, start, length)."""
    by_file = {}
    for ref in refs:
        by_file.setdefault(ref.path, []).append((ref.offset, ref.offset + ref.nbytes))
    spans = []
    for path, ranges in by_file.items():
        merged = []
        for low, high in sorted(ranges):
            if merged and low - merged[-1][1] <= MERGE_GAP:
                merged[-1][1] = max(merged[-1][1], high)
            else:
                merged.append([low, high])
        for low, high in merged:
            start = low // FILE_ALIGN * FILE_ALIGN
            spans.append((path, start, -(-high // FILE_ALIGN) * FILE_ALIGN - start))
    return spans


class Files:
    def __init__(self):
        self.open = {}

    def __call__(self, path):
        if path not in self.open:
            self.open[path] = PositionalFile(path, direct=True)
        return self.open[path]

    def close(self):
        for file in self.open.values():
            file.close()


def read_span(files, view, path, start, length, threads, chunk):
    """Read ``length`` bytes at ``start`` into ``view``: one request, or chunks on ``threads`` threads."""
    file = files(path)
    length = min(length, -(-(file.size - start) // FILE_ALIGN) * FILE_ALIGN)

    def piece(offset, size):
        done = 0
        while done < size:
            count = file.readinto(view[offset + done:offset + size], start + offset + done)
            if count <= 0:
                return done
            done += count
        return done

    if threads <= 1:
        return piece(0, length)
    pieces = [(o, min(chunk, length - o)) for o in range(0, length, chunk)]
    with ThreadPoolExecutor(threads) as pool:
        return sum(pool.map(lambda p: piece(*p), pieces))


def fragments_in(runs, start, length):
    if runs is None:
        return None
    return sum(1 for offset, size in runs if offset < start + length and offset + size > start)


def blocks(args):
    refs = index_directory(args.paths[0], packed=False)
    groups = {}
    for name, ref in refs.items():
        parts = name.split(".")
        if parts[0] in ("layers", "noise_refiner", "context_refiner") and len(parts) > 1 and parts[1].isdigit():
            groups.setdefault(f"{parts[0]}.{parts[1]}", []).append(ref)
    order = sorted(groups, key=lambda n: (n.split(".")[0] != "noise_refiner", n.split(".")[0] != "context_refiner",
                                          int(n.split(".")[1])))
    runs = {}
    units = []
    for name in order:
        spans = spans_of(groups[name])
        for path, _, _ in spans:
            if path not in runs:
                runs[path] = extents(path)
        units.append((name, spans))
    biggest = max(sum(s[2] for s in spans) for _, spans in units) + FILE_ALIGN
    buffer = mmap.mmap(-1, biggest)
    view = memoryview(buffer)
    files = Files()
    total_bytes = total_seconds = 0.0
    rows = []
    try:
        for name, spans in units:
            started, done, fragments = time.perf_counter(), 0, 0
            for path, start, length in spans:
                done += read_span(files, view[done:], path, start, length, args.threads, args.chunk_mib * MiB)
                count = fragments_in(runs[path], start, length)
                fragments = None if count is None or fragments is None else fragments + count
            seconds = time.perf_counter() - started
            total_bytes += done
            total_seconds += seconds
            row = {"block": name, "file": Path(spans[0][0]).name, "bytes": done, "seconds": round(seconds, 4),
                   "GBps": round(done / seconds / 1e9, 3), "fragments": fragments}
            rows.append(row)
            print(f"{name:20s} {row['file'][-14:]:>14s} {done / MiB:8.1f} MiB {seconds * 1e3:8.1f} ms "
                  f"{row['GBps']:6.2f} GB/s  fragments {fragments}", flush=True)
            if total_bytes >= args.limit_gib * (1 << 30):
                break
    finally:
        view.release()
        buffer.close()
        files.close()
    by_file = {}
    for row in rows:
        by_file.setdefault(row["file"], []).append(row)
    for file, file_rows in sorted(by_file.items()):
        b, s = sum(r["bytes"] for r in file_rows), sum(r["seconds"] for r in file_rows)
        fr = [r["fragments"] for r in file_rows if r["fragments"] is not None]
        print(f"{file}: {len(file_rows)} blocks, {b / s / 1e9:.2f} GB/s, fragments per block "
              f"{statistics.median(fr) if fr else 'n/a'} (median)")
    print(f"all: {total_bytes / 1e9:.2f} GB in {total_seconds:.2f} s, {total_bytes / total_seconds / 1e9:.2f} GB/s "
          f"(threads {args.threads}, chunk {args.chunk_mib} MiB)")
    return {"mode": "blocks", "dir": Path(args.paths[0]).name, "threads": args.threads, "chunk_mib": args.chunk_mib,
            "GBps": total_bytes / total_seconds / 1e9, "rows": rows}


def files_mode(args):
    chunk = args.chunk_mib * MiB
    per_request = chunk * max(1, args.threads)
    buffer = mmap.mmap(-1, per_request)
    view = memoryview(buffer)
    files = Files()
    out = []
    try:
        for path in args.paths:
            size = files(path).size
            started, rates, offset = time.perf_counter(), [], 0
            while offset < size:
                t = time.perf_counter()
                done = read_span(files, view, path, offset, per_request, args.threads, chunk)
                rates.append(done / (time.perf_counter() - t) / 1e9)
                if done <= 0:
                    break
                offset += done
            seconds = time.perf_counter() - started
            runs = extents(path)
            row = {"file": Path(path).name, "parent": Path(path).parent.parent.name, "bytes": size,
                   "seconds": round(seconds, 2), "GBps": round(size / seconds / 1e9, 3),
                   "fragments": len(runs) if runs else None,
                   "GBps_by_tenth": [round(statistics.mean(rates[i * len(rates) // 10:(i + 1) * len(rates) // 10]), 2)
                                     for i in range(10) if (i + 1) * len(rates) // 10 > i * len(rates) // 10]}
            out.append(row)
            print(f"{row['parent']}/{row['file']}: {size / 1e9:.2f} GB in {seconds:.1f} s = {row['GBps']:.2f} GB/s, "
                  f"{row['fragments']} fragments; by tenth {row['GBps_by_tenth']}", flush=True)
    finally:
        view.release()
        buffer.close()
        files.close()
    return {"mode": "files", "threads": args.threads, "chunk_mib": args.chunk_mib, "rows": out}


def interleave(args):
    """Fragments of a file written alone, and of two files written at the same time."""
    directory = Path(args.paths[0])
    directory.mkdir(parents=True, exist_ok=True)
    chunk = os.urandom(args.chunk_mib * MiB)
    count = args.size_mib // args.chunk_mib
    names = [directory / f"interleave-{n}.bin" for n in ("alone", "a", "b")]
    result = {"mode": "interleave", "size_mib": args.size_mib, "chunk_mib": args.chunk_mib, "rows": []}
    try:
        with open(names[0], "wb") as f:
            for _ in range(count):
                f.write(chunk)
                f.flush()
                os.fsync(f.fileno())
        with open(names[1], "wb") as a, open(names[2], "wb") as b:
            for _ in range(count):
                for f in (a, b):
                    f.write(chunk)
                    f.flush()
                    os.fsync(f.fileno())
        for name, how in zip(names, ("alone", "together", "together")):
            runs = extents(name)
            row = {"file": name.name, "written": how, "fragments": len(runs) if runs else None,
                   "median_fragment_MiB": round(statistics.median(s for _, s in runs) / MiB, 2) if runs else None}
            result["rows"].append(row)
            print(f"{name.name}: written {how}, {row['fragments']} fragments, median {row['median_fragment_MiB']} MiB")
    finally:
        for name in names:
            name.unlink(missing_ok=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("extents", "blocks", "files", "interleave"))
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--chunk-mib", type=int, default=64)
    parser.add_argument("--limit-gib", type=float, default=1e9)
    parser.add_argument("--size-mib", type=int, default=1024)
    parser.add_argument("--json")
    args = parser.parse_args()
    if args.mode == "extents":
        result = {"mode": "extents", "rows": []}
        for path in args.paths:
            runs = extents(path)
            size = os.path.getsize(path)
            row = {"file": f"{Path(path).parent.parent.name}/{Path(path).parent.name}/{Path(path).name}",
                   "bytes": size, "fragments": len(runs) if runs else None,
                   "median_fragment_MiB": round(statistics.median(s for _, s in runs) / MiB, 2) if runs else None}
            result["rows"].append(row)
            print(f"{row['file']}: {size / 1e9:.2f} GB, {row['fragments']} fragments, median "
                  f"{row['median_fragment_MiB']} MiB")
    elif args.mode == "blocks":
        result = blocks(args)
    elif args.mode == "interleave":
        result = interleave(args)
    else:
        result = files_mode(args)
    if args.json:
        with open(args.json, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
