# Compressed weights: fewer bytes, the same bits

Exact mode reads every streamed transformer block from the disk or the RAM cache, and copies it to the GPU, at every step. On the laptop the disk is the bottleneck: at 512² the GPU waits for the weights most of the time. This page describes an optional copy of the weights that is **33% smaller and decodes on the GPU into exactly the same bytes**, so the image does not change by a single bit.

Work of December 6, 2026, on the VAST (RTX 3060 12 GB, torch 2.15.0+cu132). Evidence in [evidence/compression](evidence/compression/).

**In short:**
- **Size.** Transformer: 12.31 GB → 8.27 GB.
- **The same bytes.** Every tensor of the 34 blocks, decoded on the GPU, is byte-identical to the bf16 one.
- **The same images.** 81/81 images are identical to the original's references (51 with compressed weights, 30 bf16 controls), at 512² (4 budgets) and 1024² (3 budgets).
- **Speed.** Decoding a block costs 4.0 ms on the GPU. Copying it to the GPU costs a third less: 18.4 ms instead of 27.5 ms.
- **Time per image.** Even on the VAST, whose disk is 50% faster than the laptop's, a 512² takes 9–32% less. At 1024², where the step is limited by compute, it takes between 0.2% less and 2.9% more.
- **Chosen by the planner.** When both are on disk, the planner plans each image (or group of images) with the bf16 and with the compressed transformer and takes the faster; both are exact. On the VAST it chose right in all 5 configurations tested, 43/43 images identical to the references ([below](#the-planners-choice)).
- **On the laptop** ([below](#on-the-laptop)): a 512² image takes 45% less (31.8 → 17.4 s), a group of four 512² 19% less per image; at 1024² the two are within the laptop's noise. The planner chose right in all 4 configurations. 75/75 images are identical between bf16, compressed and repeats, and identical to the laptop's own references where they exist (every tensor for 3 of them). The program writes only its outputs to the disk: 0.4–1.4 MB per image.

## The idea

A bf16 value is 1 sign bit, 8 exponent bits and 7 mantissa bits. In trained weights the sign and the mantissa look random, but the exponents are very concentrated: in Z-Image's transformer they carry **2.62 bits** of information out of 8. The idea comes from DFloat11 ([arXiv 2504.11651](https://arxiv.org/abs/2504.11651)):

- the sign and the mantissa stay as they are, one byte per value;
- the exponent is entropy coded with a Huffman code, one code per tensor.

A value then takes about 8 + 2.67 bits instead of 16. Every value is rebuilt from its own bits, so decoding gives back the source tensor **bit for bit, by construction**: no arithmetic is approximated and nothing is rounded.

The format and the kernel are our own ([`compress.py`](../zimage_consumer/compress.py)). They are simpler than DFloat11's and need no package beyond PyTorch. We do not use the DF11 conversion of Z-Image published by others: we convert our own verified bf16 snapshot.

## The format

Format `zic-lossless-bf16/1`. A compressed tensor `X` is stored as five tensors `X.lossless.<part>`, next to each other in the file:

| Part | Type | What |
|---|---|---|
| `lut` | int16[4096] | decoding table: the next 12 bits of a stream → symbol and code length |
| `tiles` | int64 per tile | where each tile's first stream starts, in bits |
| `lengths` | int16 per stream | the length in bits of each stream |
| `words` | int32 | the bit streams, one after the other, and 2 zero words |
| `sm` | uint8, the tensor's shape | sign and mantissa, one byte per value |

- **Codes of at most 12 bits** (length-limited Huffman, built with package-merge). The whole table is 4096 entries: it fits the GPU's shared memory, and one lookup decodes one exponent.
- **Tiles of 65 536 values, one per CUDA block of 256 threads.** Each thread decodes its own stream of 256 exponents in groups of 4 consecutive values, so it writes 8 bytes at a time and a warp writes 256 contiguous bytes.
- **No padding between streams.** Each stream starts where the previous one ends; the block finds the starts with a prefix sum of the lengths in shared memory. Beyond the code itself, the format costs 1/16 of a bit per value (the first version, with a 32-bit offset per stream and streams padded to words, cost 0.19).

Only bf16 matrices of at least 65 536 values inside the repeated blocks are compressed: 99.9% of the bytes. Norms, biases and the parts outside the blocks stay as they are.

| | bf16 | Compressed | Ratio |
|---|---:|---:|---:|
| Transformer, 34 blocks (whole snapshot) | 12.31 GB | 8.27 GB | 0.671 |
| Qwen3 text encoder, first shard (15 layers and the embedding table) | 3.96 GB | 2.92 GB | layers 0.674 |

The full text encoder would be about 4.9 GB instead of 7.3; it was not converted on the VAST for lack of disk space (see [Verification](#verification)).

## Where the decode happens

The runtime's path for a streamed block does not change: file → pinned RAM (or the RAM cache) → copy stream → GPU slot. Only fewer bytes travel. What changes is at the end of the copy:

1. the compressed tensors are copied into **the end of the slot**;
2. on the same copy stream, each tensor is decoded into its place at **the start of the slot**: the same place and the same bytes as in the bf16 slot;
3. the tensors stored as they are are copied last, into their places.

Then the block's parameters are bound to views of the slot, as before. The block's code is untouched, and the compute stream waits for the copy stream's event as before.

Decoding in place needs a slot a little longer than the bf16 block. The tensors are decoded in order, and each one's output must end before its own compressed bytes begin; it may overwrite the bytes of the tensors already decoded. The extra length is computed exactly for each block (`Unit.slot_bytes`): **at most 52 MiB per slot** for the transformer and 17 MiB for the text encoder, instead of the 234 MiB of a separate buffer.

**Resident blocks** stay decoded in VRAM, as bf16. They are decoded once, when the image starts, from a streaming slot not yet in use, so they cost no extra memory.

**The RAM cache holds the compressed bytes**: the same RAM holds about 49% more blocks.

## The kernel

About 60 lines of CUDA in [`compress.py`](../zimage_consumer/compress.py). They are compiled when the runtime starts with NVRTC, which ships with PyTorch on Linux and on Windows (the laptop's environment has `nvrtc64_130_0.dll`).

- **PyTorch's private API.** The compile goes through `torch.cuda._compile_kernel`. A single function, `compress.kernel`, uses it. If the API is missing or the compile fails, it raises `CodecUnavailable` with a clear message, and the bf16 weights still work.
- **A check before first use.** After compiling, the kernel decodes a test tensor (every one of the 65 536 bf16 bit patterns, plus gaussian values) and compares it with the source. A decoder that gives other bits is never used.
- **Compile time.** Compiling and checking takes 0.24 s once per process on the VAST. Nothing is written to disk, so there is no cache directory to manage on Windows.

| Block `layers.15` (362 MB bf16) | VAST |
|---|---:|
| Decode (all 15 tensors) | 4.0 ms, 90 GB/s written |
| Copy of a bf16 block from pinned RAM | 27.5 ms |
| Copy of the compressed block | 18.4 ms |
| Device-to-device copy of the bf16 block, for scale | 2.2 ms |
| Decode on a side stream while block-like matmuls run | adds 3.2 ms (1056 tokens), 3.7 ms (4128 tokens) |

The decode runs on the copy stream, but it competes with the compute for the GPU's cores: it hides little. When the step waits for the weights this costs nothing. When the step is limited by compute (1024² with a large RAM cache) it adds about 3.7 ms for each of the 24–30 streamed blocks, about 0.1 s per step.

## Converting

```bash
.venv/bin/python tools/convert_lossless.py models/Z-Image-Turbo --component transformer
# writes models/Z-Image-Turbo-lossless/transformer
```

- Each tensor is compressed on the CPU, **decoded again on the CPU and compared with its source** before it is written. `CONVERSION_LOSSLESS.json` records the format, the SHA-256 of every source tensor and of its decoded bytes (equal, or the conversion stops), and the SHA-256 of the stored parts.
- The record is removed first and written last: its presence means a complete conversion. Each shard is written under another name and renamed when whole.
- The transformer took 9.7 minutes on the VAST's CPU. The disk must hold 8.3 GB more; `--keep-free-gib` stops before a shard that would leave less.

## Using it

Nothing to configure: when `SNAPSHOT-lossless/transformer` holds a complete conversion (its `CONVERSION_LOSSLESS.json` in this format, every tensor of the bf16 transformer there), `python -m zimage_consumer generate` and `serve` offer it to the planner, which chooses for each image between it and the bf16 weights (below). `--lossless-dir` points elsewhere, `--no-lossless` keeps the bf16 weights only. The GPU decoder is compiled and checked at the first plan; if it cannot be (no NVRTC), the engine plans with the bf16 weights and keeps the reason (`Engine.lossless_refused`).

The other tools:

```bash
# the planner's choice, from the inventory and a machine profile (no GPU)
.venv/bin/python -m zimage_consumer.budget --machine profile.json --size 512x512 --vram 5.5 --ram 6
# images with the planner's choice of weights, image by image (or group by group)
.venv/bin/python tools/capture.py models/Z-Image-Turbo benchmarks/corpus.json runs/x --runtime consumer \
    --vram-budget-gib 5.5 --ram-gib 6 --machine profile.json --vae-tiling exact \
    --lossless-dir models/Z-Image-Turbo-lossless --items cat-512-s42
# the compressed weights forced, as other weights for a component (like the FP8 copies)
    ... --transformer-dir models/Z-Image-Turbo-lossless/transformer
# the decode speed of this GPU, added to an existing profile
.venv/bin/python tools/calibrate.py models/Z-Image-Turbo profile.json --lossless-only
```

`ConsumerRuntime(transformer_dir=..., text_encoder_dir=...)` accepts them; the runtime recognizes the compressed tensors in the files. `python -m zimage_consumer check` says which compressed copies are complete and, when the transformer's would not fit on the disk after the download, how much it needs; `tools/fetch_weights.py` ends with the command and the space it takes.

## Verification

On the VAST, against the references of the original made on the same GPU:

- **Every tensor, on the GPU** ([check-transformer.log](evidence/compression/check-transformer.log)). `tools/lossless_check.py` loads each of the 34 transformer blocks twice through the runtime's code: into a streaming slot, decoded in place, and as a resident block. **34/34 blocks, 506 tensors (270 of them compressed), are byte-identical** to the bf16 blocks both ways. The text encoder's first shard: **15/15 layers identical** ([check-text-shard1.log](evidence/compression/check-text-shard1.log)).
- **Images** ([compare-m1.txt](evidence/compression/compare-m1.txt)). `capture.py` with its tensor hashes, compared with `compare_runs.py`: **21/21 images with the compressed transformer identical**, 109/109 tensors each:

  | Budget (VRAM / RAM) | Images |
  |---|---|
  | 5.5 / 6, 5.5 / 4, 4.5 / 8, 5.5 / 12 | `cat-512`, `portrait-512`, `landscape-512` |
  | 5.5 / 8, 4.0 / 6 | `hanfu-1024`, `cat-1024` |
  | 5.5 / 6 and 5.5 / 8 with 1 streaming slot | the same |

  As a control, the bf16 weights with the new code at 5.5 / 6 and 5.5 / 8: 5/5 identical.
- **A partly compressed text encoder** ([compare-m2text.txt](evidence/compression/compare-m2text.txt)). The text encoder's first shard compressed (layers 0–14) and the other shards as they are, with the compressed transformer: 5/5 images identical (`cat-512`, `portrait-512`, `landscape-512` at 5.5 / 6; `hanfu-1024`, `cat-1024` at 5.5 / 8).
- **The timing runs below** ([compare-t1.txt](evidence/compression/compare-t1.txt)): 50/50 images identical, 25 of them compressed.
- **Negative controls.**
  - One bit flipped in a block's compressed bytes as read: the check finds that tensor different ([check-flip.log](evidence/compression/check-flip.log)).
  - `tools/negative_controls.py` puts back 14 regressions of the compressed weights (C1–C14: the slot's slack, the converter's check, missing parts, part sizes, an incomplete or foreign copy offered, the planner's slot, decode, contention, slots, switch and groups, the engine's directory, the disk check); the CPU tests catch each ([negative-controls.txt](evidence/compression/planner/negative-controls.txt)).
  - CPU tests ([test_compress.py](../tests/test_compress.py), [test_lossless.py](../tests/test_lossless.py)): a flipped bit in the streams or in a sign-mantissa byte changes the output; a slot one alignment shorter than computed makes a decode overlap its own input and is refused; a conversion whose decode differs from the source stops without its record; a compressed tensor with a missing part is refused.

## Timing

On the VAST, under the laptop's VRAM and RAM limits (the allocator's cap and the RAM budget given to the planner), with each budget run twice: bf16 weights, then compressed. One process for each, with 4 images at 512² or 3 at 1024², without `capture.py`'s tensor hashes. The planner chose the cache and the slots for both. The table gives the mean of the images after the first one of the process (the first one fills the RAM cache). All PNGs are identical between the two runs and to the references. Details per image: [timing-vast.txt](evidence/compression/timing-vast.txt).

| Size | VRAM / RAM | bf16: total (step) | Compressed: total (step) | Change |
|---|---|---:|---:|---:|
| 512² | 5.5 / 6 GiB | 13.77 s (1.22) | 9.33 s (0.74) | **−32%** |
| 512² | 5.5 / 4 GiB | 18.32 s (1.79) | 12.91 s (1.18) | **−30%** |
| 512² | 4.5 / 8 GiB | 11.14 s (0.94) | 8.85 s (0.76) | **−21%** |
| 512² | 5.5 / 12 GiB | 8.71 s (0.66) | 7.95 s (0.74) | **−9%** |
| 1024² | 5.5 / 8 GiB | 24.51 s (2.67) | 24.47 s (2.74) | −0.2% |
| 1024² | 4.0 / 6 GiB | 24.39 s (2.67) | 25.10 s (2.76) | +2.9% |
| 1024² | 5.5 / 12 GiB | 23.92 s (2.66) | 24.20 s (2.74) | +1.2% |

How to read it:
- **At 512² the step waits for the weights**, and a third fewer bytes cut the wait: 47 → 26 GB read from disk per image at 5.5 / 6 GiB, 73 → 54 GB copied to the GPU. The same RAM also holds more blocks.
- **At 1024² the step is limited by compute.** The decode adds about 0.07 s per step (3 ms for each of the 23 streamed blocks) and is not hidden. Where the longer slots cost a resident block (4.0 GiB: 4 instead of 5), the step loses a little more. The encode gains a little: the smaller blocks leave room in the RAM cache for more text encoder layers (22 instead of 16 at 5.5 / 8 GiB).
- **At 512² with 12 GiB** almost every block is already in RAM. The step is slower (0.74 s instead of 0.66 s) because of the decode, but the image is faster: the cache holds 24 text encoder layers instead of 5, and the encode takes 0.8 s instead of 1.8 s.
- **The laptop should gain more.** Its disk (2.4 GB/s) and its PCIe link (5.3 GB/s) are slower than the VAST's (3.7 and 13 GB/s). With the laptop's profile, the planner's model estimated 23–44% less at 512² and 10–27% less at 1024² with up to 6–8 GiB of RAM ([est-2.39.txt](evidence/compression/est-2.39.txt); estimated with the earlier 0.679 ratio). Measured there: −45% at 512² with 6 GiB, about the same at 1024² ([below](#on-the-laptop)).
- **These runs were planned without the decode.** The planner then knew only the smaller bytes; it now knows the decode and the longer slots too, and chooses ([below](#the-planners-choice)).

## The planner's choice

With both snapshots on disk the planner (`budget.plan(lossless=...)`, [budget.md](budget.md#compressed-weights)) plans every image both ways and keeps the faster. What it counts for the compressed transformer:

- its blocks' file bytes for the disk, the RAM cache and the copy (two thirds);
- the GPU decode of every streamed block after its copy, on the copy stream (`Machine.decode_Bps`, 90 GB/s of bf16 here; `tools/calibrate.py` measures it), and the delay of the block that computes beside it (`decode_contention`, 0.7 of the overlap: the 1024² step grew by 0.07 s for 23 decodes of 4 ms); a resident block is decoded once, when loaded;
- slots 52 MiB longer, as the runtime sizes them (the planner's slot is within 15 KiB of the runtime's, above it);
- a switch of weights: a new runtime and empty caches, so it switches only when that pays.

**Predicted against measured** on the earlier timing runs (above, VAST profile): the change from bf16 to compressed is predicted −29% / −29% / −19% / −5% at 512² (measured −32 / −30 / −21 / −9) and +0.5 to +1.1% at 1024² (measured −0.2 to +2.9). The planner takes the compressed weights at 512² and the bf16 ones at 1024².

**Groups** ([multi-image.md](multi-image.md)) run each loaded block for every image of the group, so the bytes per image fall and a 512² group becomes compute-bound: the compressed weights then save less, and the decode costs as much. The planner chooses the weights for each group size, and `plan_group` the size with them.

**Checked on the VAST** (`capture.py --lossless-dir`, the planner's choice per image or group; 5.5 GiB of VRAM; no tensor hashes, so the times are the engine's; [planner-p1.txt](evidence/compression/planner/planner-p1.txt)). The other weights forced in the same budget give their measured time. Seconds per image, after the first group of the process:

| Size, RAM, group | Planner chose | Its time | The other weights | Predicted (chosen / other) |
|---|---|---:|---:|---|
| 512², 6 GiB, 1 | compressed | 9.32 | bf16 13.77 (timing runs above) | 10.3 / 15.0 |
| 512², 6 GiB, 2 | compressed | 7.32 | bf16 7.48 | 8.2 / 8.5 |
| 512², 6 GiB, 4 | bf16 | 6.34 | compressed 6.38 | 7.48 / 7.50 |
| 1024², 8 GiB, 1 | bf16 | 24.48 | compressed 24.47 (timing runs above) | 25.6 / 25.8 |
| 1024², 8 GiB, 2 | bf16 | 23.33 | compressed 23.73 | 24.3 / 24.7 |

- **Every choice is the faster one or within 0.6% of it** (the two ties: a 512² group of 4, and 1024² alone).
- **All 43 images are identical to the original's references**: 22 compressed, 21 bf16, including the groups of 2 and 4 with compressed weights ([compare-p1.txt](evidence/compression/planner/compare-p1.txt)). A group holds a streamed block for all its images and decodes it once per load.
- **The absolute times** are predicted 4–18% too high, for both weights alike: the VAST profile's first step and fixed costs were calibrated with `capture.py`'s hashes ([budget.md](budget.md#streaming-slots)). The choice depends on the difference, which is predicted within 1.5 points.

## On the laptop

December 6, 2026: the RTX 3060 Laptop (6 GB, 24 GB of RAM, NVMe, Windows 11) running the code of `experimental` f573dc5. Every GPU job ran alone, while the laptop's other programs ran as usual (RAM 52–90% in use). Evidence in [evidence/compression/laptop](evidence/compression/laptop/).

- **Conversion** ([convert-transformer.log](evidence/compression/laptop/convert-transformer.log)). The transformer was converted on the laptop's CPU in 610 s, 12.31 GB → 8.27 GB. The stored bytes are the same as on the VAST: 8,239,860,452.
- **Every tensor, on the GPU** ([check-transformer.log](evidence/compression/laptop/check-transformer.log)). `lossless_check.py` found **34/34 blocks identical**, both in a slot and as residents. A block decodes in 4.0 ms (91 GB/s of bf16). The copy of `layers.15` falls from 61.7 to 41.8 ms. `calibrate.py --lossless-only` measured 87 GB/s and wrote it into the profile (the acceptance profile plus the decode; the profile file itself is not in the repository, its log is [calibrate-lossless.log](evidence/compression/laptop/calibrate-lossless.log)).
- **Images** ([identity.txt](evidence/compression/laptop/identity.txt)):
  - **Across weights.** 12 runs: 4 configurations, each with bf16, compressed and the planner's choice. Every image has the same PNG with all three weights: 19/19 images.
  - **Repeats.** 4 runs repeated later: 15/15 PNGs identical to the first runs.
  - **Against the oracle.** The 5 images that the laptop's own oracle has (`runs/oracle-laptop`, the same laptop) have the same PNG as it.
  - **Every tensor.** With `capture.py`'s tensor hashes, compressed weights, 5.5 / 8 GiB: `chinese_poster-512`, `cat-1024` and `hanfu-1024` are identical to the oracle, **109/109 tensors each** ([compare-LO.txt](evidence/compression/laptop/compare-LO.txt)).

**Time.** All runs used 5.5 GiB of VRAM and the profile above. Times are seconds per image after the first group of the process, measured (predicted); details in [timing.txt](evidence/compression/laptop/timing.txt):

| Size, RAM, group | bf16 | Compressed | Change: measured (predicted) | Planner chose | Its time |
|---|---:|---:|---:|---|---:|
| 512², 6 GiB, 1 | 31.78 (22.7); repeat 32.69 | 17.35 (15.8) | **−45%** (−30%) | compressed | 17.94 |
| 512², 6 GiB, 4 | 9.68 (8.38) | 7.86 (8.13) | **−19%** (−3%) | compressed | 8.50 |
| 1024², 8 GiB, 1 | 33.13 (30.3); repeat 35.52 | 31.78 (28.9) | −4% / −11% (−5%) | compressed | 32.68 |
| 1024², 8 GiB, 2 | 27.97 (27.15); repeat 30.12 | 31.53 (27.25); repeat 28.41 | +13% / −6% (+0.4%) | bf16 | 30.86 |

How to read it:

- **The planner chose right four times out of four.**
  - At 512² the compressed weights win by far, alone or in a group.
  - At 1024² alone they win in both orders of the runs.
  - In a group of two at 1024², it predicted a tie. The two orders of the runs gave opposite signs, so the measurement is a tie too.
- **The bf16 weights at 512² are 40% slower than predicted.**
  - The runtime's own counters show the bf16 blocks read at 1.52–1.59 GB/s (52.8 GB in 33–35 s per image). The compressed ones read at 2.2 GB/s. The profile says 2.39 GB/s.
  - The repeat, with 12 GB of RAM free instead of 2.6, gave the same result, so RAM pressure is not the cause.
  - The cause is the layout on the disk. The laptop's bf16 shards are stored in thousands of pieces of about 0.3 MiB; the converter wrote the compressed copy in one pass, in pieces of over 100 MiB ([disk-read.md](disk-read.md)).
  - The planner therefore underestimates the gain on this laptop, which does not change its choice.
- **The laptop drifts.** In the repeats, the same 1024² runs took 7% longer (33.13 → 35.52, 27.97 → 30.12 s), with the GPU at 78 °C. At 1024² one run per side cannot resolve a difference under about 10%.
- **The predictions are 3–16% low** wherever the disk is not the limit, as with the acceptance profile ([budget.md](budget.md#on-the-laptop)).

### Disk reads and writes

This is how much the program wears the SSD. Windows does not show the drive's SMART counters without administrator rights, so the bytes were counted instead with `tools/io_run.py`:
- the process's own I/O counters, at the end of each run;
- the disk's counters, before and after;
- 180 s of idle, for the operating system's own writes.

The table is in [io.txt](evidence/compression/laptop/io.txt); the per-run records it was made from are not in the repository. Per image, after the planner's layout:

| Size, RAM, group | Weights | Read from the SSD | Written by the program | Disk writes above the idle rate |
|---|---|---:|---:|---:|
| 512², 6 GiB, 1 | bf16 / compressed | 50.0 / 31.9 GB | 0.4 MB | 279 and −18 MB (bf16, two runs) / −9 MB |
| 512², 6 GiB, 4 | bf16 / compressed | 16.0 / 14.2 GB | 0.4 MB | 3 / −5 MB |
| 1024², 8 GiB, 1 | bf16 / compressed | 49.3 / 51.5 GB | 1.4 MB | 128 and −9 MB / −15 MB |
| 1024², 8 GiB, 2 | bf16 / compressed | 38.0 / 28.8 GB | 1.4 MB | −3 and −12 MB / −19 and 155 MB |

Once, for the compressed copy: the conversion read 12.3 GB and wrote 8.27 GB; the disk wrote 10.1 GB in those 10 minutes. The check read 29.8 GB.

- **The program writes only its outputs**: the PNG, its manifest and the log, 0.4 MB per 512² image and 1.4 MB per 1024² image. The weights are only read.
- **No page file.** Its use changed by less than 0.2 GB in every run where it was recorded (all but the first three bf16 runs).
- **Disk writes match the idle rate** (0.65 MB/s), within its noise, in 14 of the 17 image runs.
  - The other three wrote 0.4–1.1 GB more: the first 512² and 1024² bf16 runs, and one repeat with compressed weights.
  - Those bytes were not the program's, as its own counters above show.
  - The first two were recorded before `io_run.py` named the other processes.
  - For the third, the page file grew by 4 MB and the kernel (`System`) wrote 30 MB.
  - Windows' per-process counters also count network and pipe traffic, so without administrator rights the writer cannot be named. It was another program or Windows itself.
- **Reads do not wear the SSD.** An SSD's endurance rating (TBW) counts written bytes. The program reads 14–51 GB per image, and the operating system's file cache does not keep the weights: the bytes the process read equal the bytes the disk read. Its own RAM cache does that. The compressed weights read a third less where the disk is the limit.

## Limits

- When the step is limited by compute, not by the weights (1024², or a 512² group on the VAST), the compressed weights are slightly slower (+1–2% measured); with both snapshots on disk the planner keeps the bf16 ones there. With only the compressed snapshot, those images take that much longer.
- The text encoder's compressed copy is supported by the runtime and the planner (`text: lossless`), but only its first shard was checked, for lack of disk on the VAST.
- A GPU is needed to use the conversion, not to make it.
- Bits differ between GPUs, as always: the equivalence is checked against references made on the same GPU.
