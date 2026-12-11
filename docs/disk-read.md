# Why the bf16 weights read slowly on the laptop

December 6, 2026, the laptop (RTX 3060 Laptop, NVMe, Windows 11). Evidence in [evidence/disk-read](evidence/disk-read/).

**The question.** In the compressed weights' laptop test ([compression.md](compression.md#on-the-laptop)) the runtime read the bf16 transformer at about 1.55 GB/s and the compressed one at 2.2 GB/s. The profile gives 2.39 GB/s. A 512² image with bf16 weights took 31.8 s, against 22.7 s predicted.

**The cause: the bf16 files are stored on the disk in thousands of small pieces.** The NTFS pieces ("extents") of each file come from `fsutil file queryextents`, which needs no administrator rights:

| Files | Size | Pieces | Median piece |
|---|---:|---:|---:|
| bf16 transformer, shard 1 | 4.99 GB | 890 | 2.8 MiB |
| bf16 transformer, shard 2 | 4.99 GB | 9,384 | 0.25 MiB |
| bf16 transformer, shard 3 | 2.34 GB | 4,341 | 0.31 MiB |
| bf16 text encoder, shards 1 and 2 | 3.96 + 3.99 GB | 8,066 + 8,455 | 0.38 / 0.31 MiB |
| compressed transformer, 3 shards | 8.27 GB | 27 + 26 + 12 | 107–141 MiB |

**How fast each block reads.** `tools/disk_read.py blocks` reads every transformer block as the runtime reads it: the same spans, unbuffered (`FILE_FLAG_NO_BUFFERING`, so never from the OS cache), one request per span ([blocks.txt](evidence/disk-read/blocks.txt), two runs each):

| Where the block is | Pieces per block (median) | GB/s |
|---|---:|---:|
| bf16 shard 1 | 72 | 1.99–2.00 |
| bf16 shard 2 | 956 | 1.48 |
| bf16 shard 3 | 886 | 1.40–1.41 |
| compressed, every shard | 2–3 | 2.26–2.46 (all: 2.37–2.42) |

The speed of a block follows the number of its pieces. The same holds inside one file: whole-file reads of shard 2 go at 2.0 GB/s at its start and end and 1.2–1.3 in its middle, where the pieces are smallest ([files.txt](evidence/disk-read/files.txt)).

**The proof: the same bytes, in larger pieces.** A sequential copy of shard 3 had 139 pieces, 10 MiB median: the disk is 90% full, so its free space is in pieces too. Its SHA-256 equals the original's. Read alternately with the original, three times, block by block:

| | GB/s |
|---|---|
| copy | 2.13–2.14, and 1.59 right after it was written |
| original | 1.36–1.40 |

The whole copy read at 2.50 GB/s. The copy was then deleted. Every run is in [results.jsonl](evidence/disk-read/results.jsonl), one JSON line each; the copy is `shard3-copy`.

**The proof on images.** The copy was a whole snapshot, `models/Z-Image-Turbo-contig`:
- every file is a hard link to the original (no space, never opened for writing), except the three transformer shards;
- those are fresh sequential copies with the same SHA-256 as the originals. They came in 179, 60 and 13 pieces, against 890, 9,384 and 4,341.

Block by block, alternately, the copy read at 2.00–2.41 GB/s and the original at 1.63–1.96 ([blocks-contig.txt](evidence/disk-read/blocks-contig.txt)). The first two rounds, right after the 12 GB were written, were slower for both: the SSD was still busy with the writes.

Then LA-bf16 (512², 5.5 / 6 GiB, the profile of the laptop test, 4 images) ran three times, one GPU job at a time: original, copy, original ([la/timing.txt](evidence/disk-read/la/timing.txt)). Warm seconds per image:

| Snapshot | Measured | Predicted | Disk, per image |
|---|---:|---:|---:|
| original, before | 28.48 | 22.7 | 1.75–1.81 GB/s |
| **contiguous transformer** | **23.22** | 22.7 | 2.27–2.30 GB/s |
| original, after | 28.70 | 22.7 | 1.62–1.92 GB/s |

- **With contiguous files the prediction holds, within 2.3%.** The image takes 19% less time: 23.2 s against 28.5–28.7.
- **All 12 PNGs are identical** to each other and to the laptop test's LA-bf16.
- **The original is faster today than in the laptop test** (28.5 against 31.8 s), and its disk varies from run to run. The pieces make the disk speed depend on the moment as well as on the file.
- **The copy was then removed, directory entries only.** The originals' SHA-256 and piece counts are unchanged ([originals-before.txt](evidence/disk-read/originals-before.txt), [originals-after.txt](evidence/disk-read/originals-after.txt)).

**The text encoder** has the same problem: shards 1 and 2 are in 8,066 and 8,455 pieces (0.3–0.4 MiB median). Read whole, they go at 0.92–1.56 GB/s ([text-encoder.txt](evidence/disk-read/text-encoder.txt)). They were not copied. The text encoder streams only during the encode, about 4.4 s of a 512² image; its share of the gain was not measured.

**Hypotheses ruled out:**
- **The access pattern.** The runtime already reads each block's tensors as one request per span (ranges merged across gaps up to 1 MiB). Splitting the spans into 2 or 4 parallel requests of 32 or 16 MiB does not help: bf16 1.61–1.62 GB/s, compressed 2.31–2.38 ([blocks-threads.txt](evidence/disk-read/blocks-threads.txt)).
- **Flags, filter drivers, the partition.** The files have only the Archive attribute: they are not compressed and not sparse. The fast copy sits on the same disk, under the same antivirus and filters.
- **RAM pressure.** The laptop test's repeat with 12 GB of RAM free gave the same result.
- **Heat, or the SSD slowing down over time.** Reading 20 GB in a row, the rate follows the pieces, not the time. The compressed files keep 2.4–2.5 GB/s to their end.
- **The profile.** Its 2.39 GB/s is right for files in large pieces: the compressed ones read at 2.37–2.42 today. The planner's model needs no change. On this laptop the bf16 images read at 1.15–2.45 GB/s over three days ([history.txt](evidence/disk-read/history.txt)), depending on which blocks each image streamed: shard 1's, or those of shards 2 and 3. The planner's single disk speed cannot know that some files read slower; `check` now says so instead (below).

**Where the pieces came from.** All the fragmented shards were created at the same second, 15:24:07 on December 4, and written over the next 30–40 minutes. Shard 1 was created earlier, at 15:07, and has ten times fewer pieces. So the files were written slowly and at the same time, on a nearly full disk. The tool that did it is not known.

Our download does not do this:
- `fetch_weights.py` downloads the float32 transformer and writes each bf16 shard with `safetensors.save_file`, in one pass.
- A fresh download of a shard with the same `hf_hub_download` (Xet backend) came in 17 pieces of 232 MiB.
- Two 1 GiB files written at the same time in 1 MiB chunks did not fragment either: 54 and 46 pieces, against 66 for one written alone ([interleave.txt](evidence/disk-read/interleave.txt)).

So the cause is in how those files were put on that disk, not in our code.

## The laptop after the fix

With the user's approval, the five fragmented files were rewritten in place, one at a time ([after/rewrite.txt](evidence/disk-read/after/rewrite.txt), script [after/rewrite.py.txt](evidence/disk-read/after/rewrite.py.txt)):
1. a sequential copy to `<name>.contig.tmp` in the same directory;
2. its SHA-256 checked against the original's;
3. `os.replace` over the original.

Nothing else had the files open, and each had a single link. **All five SHA-256 are unchanged.**

| File | Pieces before | Pieces after |
|---|---:|---:|
| transformer shard 1 | 890 | 238 |
| transformer shard 2 | 9,384 | 163 |
| transformer shard 3 | 4,341 | 31 |
| text encoder shard 1 | 8,066 | 36 |
| text encoder shard 2 | 8,455 | 55 |

`check` no longer warns: `weights_pieces: text_encoder 120, transformer 432, vae 61, transformer (compressed) 65` ([after/check-after.txt](evidence/disk-read/after/check-after.txt)).

**LA-bf16 on the rewritten snapshot** ([after/timing.txt](evidence/disk-read/after/timing.txt)):
- **With the disk idle: 22.45 s per image warm, against 22.7 predicted** (−1%). The whole run took 92.3 s against 93.0 predicted.
  - The disk read 2.35–2.39 GB/s: the profile's speed.
  - The encode took 3.12–3.17 s, against 4.4–5.5 s with the fragmented text encoder.
  - The disk read 200.20 GB and the process 199.99 GB ([after/io-LA-bf16-rewritten-2.json](evidence/disk-read/after/io-LA-bf16-rewritten-2.json)), so nothing else was reading.
- **The first run, started two minutes after the 20 GB were written, was irregular:** 30.1, 34.9 and 22.5 s, with the disk at 1.45–2.34 GB/s.
  - Block reads at that time also varied from one second to the next (1.67–2.33 GB/s, [after/reads-after.txt](evidence/disk-read/after/reads-after.txt)).
  - The contiguous copy's first reads were slow in the same way. After large writes, the laptop's SSD, or a scan of the new files, takes a few minutes to settle. The cause was not measured.
- **All 8 PNGs are identical** to every earlier LA-bf16 run.

Before the fix the same image took 28.5–31.8 s: the rewrite saves 21–29%.

## What changes

- **`python -m zimage_consumer check`** (Windows) counts the pieces of every weight directory (`weights_pieces`). It warns when a component's files average under 2 MiB per piece. On the laptop before the fix:

  ```
  weights_pieces: text_encoder 16550, transformer 14615, vae 61, transformer (compressed) 65
  note: the weight files of text_encoder (16550 pieces, 0.5 MiB each on average), transformer (14615 pieces, 0.8 MiB each on average) are stored in small pieces on the disk: they read about a third slower. ...
  ```

- **`tools/disk_read.py`** gives these measurements on any computer: `extents`, `blocks` (with `--threads` and `--chunk-mib`), `files`, and `interleave`, which writes only its own scratch files and deletes them.

## The fix, on the user's side

`check` only advises: nothing is rewritten automatically.

Rewrite each fragmented file in one pass and put the copy in its place. NTFS then gives it the largest free pieces it has, and a plain copy is enough. Check that the copy's SHA-256 equals the original's before replacing it.

- Leave free space at least as large as the largest file (5 GB).
- On a nearly full disk the copy still comes in pieces of about 10 MiB, which is enough: 2.1–2.5 GB/s.
- Alternatively, defragment the drive: `defrag C: /D` from an administrator prompt. Windows' "Optimize drives" usually only trims an SSD.
