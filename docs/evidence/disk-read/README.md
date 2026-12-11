# Disk reads: evidence

December 6, 2026, the laptop (RTX 3060 Laptop, NVMe 1 TB 90% full, Windows 11), from the main checkout's `models/`. See [disk-read.md](../../disk-read.md). Every read is unbuffered (`FILE_FLAG_NO_BUFFERING`), with `tools/disk_read.py`.

- [extents.txt](extents.txt): the pieces of every weight file (`fsutil file queryextents`, no administrator rights).
- [blocks.txt](blocks.txt): every transformer block read as the runtime reads it, bf16 then compressed, twice.
- [blocks-threads.txt](blocks-threads.txt): the same spans split into 2 or 4 parallel requests.
- [files.txt](files.txt): whole files in 64 MiB requests, with the rate over each tenth of the file.
- [interleave.txt](interleave.txt): a 1 GiB file written alone, then two written at the same time in 1 MiB chunks; their pieces. The scratch files were deleted.
- [results.jsonl](results.jsonl): every run as JSON, among them the sequential copy of shard 3 (`shard3-copy`, read alternately with the original; deleted afterwards) and the earlier runs with 4 and 8 threads.
- [text-encoder.txt](text-encoder.txt): the text encoder's shards 1 and 2, pieces and whole-file reads, twice (not copied).
- [originals-before.txt](originals-before.txt), [contig-build.txt](contig-build.txt), [originals-after.txt](originals-after.txt): the SHA-256 and pieces of the original shards before the contiguous snapshot copy and after its removal. The copy was made with hard links for every file except the three transformer shards, copied in one pass each and checked by SHA-256.
- [blocks-contig.txt](blocks-contig.txt): the original's and the copy's blocks read alternately, 5 rounds with times.
- [la/](la/): LA-bf16 on the original, the copy and the original again: the script [la/la_contig.sh.txt](la/la_contig.sh.txt), each capture's output, [la/timing.txt](la/timing.txt) (`group_report.py`) and [la/manifests.tgz](la/manifests.tgz). The 12 manifests have the GPU's UUID withheld and members owned by root/root.
- [after/](after/): the in-place rewrite of the five files (each file's SHA-256 and pieces before and after), `check`, block and text encoder reads after it, and LA-bf16 twice on the rewritten snapshot. The second run was under `tools/io_run.py`, its other writers reduced to `System` and a total. Includes the 8 manifests (GPU UUID withheld, root/root).
- [evidence-runs.jsonl](evidence-runs.jsonl): every `disk_read.py` run behind these files, as JSON.
- [history.txt](history.txt), from [history.py.txt](history.py.txt): the runtime's disk speed for every past image on the laptop, by hour and by weights.
