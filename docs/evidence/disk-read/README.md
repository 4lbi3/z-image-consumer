# Disk reads: evidence

December 6, 2026, the laptop (RTX 3060 Laptop, NVMe 1 TB 90% full, Windows 11), from the main checkout's `models/`. See [disk-read.md](../../disk-read.md). Every read is unbuffered (`FILE_FLAG_NO_BUFFERING`), with `tools/disk_read.py`.

- [extents.txt](extents.txt): the pieces of every weight file (`fsutil file queryextents`, no administrator rights).
- [blocks.txt](blocks.txt): every transformer block read as the runtime reads it, bf16 then compressed, twice.
- [blocks-threads.txt](blocks-threads.txt): the same spans split into 2 or 4 parallel requests.
- [files.txt](files.txt): whole files in 64 MiB requests, with the rate over each tenth of the file.
- [interleave.txt](interleave.txt): a 1 GiB file written alone, then two written at the same time in 1 MiB chunks; their pieces. The scratch files were deleted.
- [results.jsonl](results.jsonl): every run as JSON, among them the sequential copy of shard 3 (`shard3-copy`, read alternately with the original; deleted afterwards) and the earlier runs with 4 and 8 threads.
- [history.txt](history.txt), from [history.py.txt](history.py.txt): the runtime's disk speed for every past image on the laptop, by hour and by weights.
