# VRAM and RAM budget, and the time model

Point 2 of the plan: from the two sliders, VRAM and RAM, to a concrete runtime configuration and a prediction of time and memory, **before** generating. Work of December 4, 2026, on the VAST (RTX 3060 12 GB); calibration and tests on the laptop at the end.

## What the planner does

[`zimage_consumer/budget.py`](../zimage_consumer/budget.py) receives:

- the request: VRAM for the whole card, RAM for the whole process, resolution, mode;
- the **weight inventory**: the size of every unit the runtime loads (71 units: 35 text encoder layers, 32 DiT blocks, 2 context refiners, the DiT base, the VAE decoder), read from the safetensors headers in a few milliseconds;
- the **machine profile**: what changes from one computer to another, measured once by [`tools/calibrate.py`](../tools/calibrate.py).

And returns:

- the configuration: blocks resident in VRAM, streaming slots of the transformer (1 to 3, see [Streaming slots](#streaming-slots)), size of the RAM cache and which units it holds;
- the predicted VRAM and RAM peaks, including the part of the exact decode that goes to RAM;
- the predicted time, split into encode, load (the transformer's weights outside the blocks), denoise (first step, with the resident blocks' loads, and steady-state step) and decode;
- if the request does not fit in the budget, the reason and the minimum needed.

```
$ python -m zimage_consumer.budget --machine profile.json --size 1024x1024 --vram 5.5 --ram 8
1024x1024  VRAM 5.5 GiB  RAM 8.0 GiB  mode exact
  transformer: 9 resident blocks, 3 slots, 4224 tokens
  RAM cache: 5.1 GiB (0 transformer blocks, 23 text layers)
  peaks: VRAM 5.1 GiB, RAM 7.7 GiB
  time: 24 s = encode 0.8 + denoise 21.9 (step 2.64, compute) + decode 0.8

$ python -m zimage_consumer.budget --machine profile.json --size 2048x2048 --vram 4 --ram 6
does not fit: RAM: 2048x2048 needs at least 9.0 GiB (the process without caches, 6.2 GiB of it for the exact decode)
```

With `--table` it prints the VRAM × RAM grid of times for one resolution: this is what the interface sliders will show.

**The choices are the runtime's.** The rules that decide resident blocks, slots and cache contents are functions of `budget.py` (`transformer_layout`, `cache_priority`, `fill_cache`), and the runtime calls the same functions: what the planner predicts is what runs. None of these choices changes the bits of the image (exact mode proves it under every budget, see [exact.md](exact.md)): they only decide where the weights wait and in which order they are copied.

**The cache is decided for each image.** The planner tries every split of the RAM between DiT blocks and text encoder layers and keeps the fastest; the runtime applies it with `configure_cache` before the image. If the next image has another resolution the cache reorganizes itself: the units that leave are freed, the new ones are read on first use.

## The time model

The denoise is a chain: a thread reads the units from disk (or takes them from the cache) into two pinned buffers, a copy stream moves them into the GPU slots, the compute stream runs the blocks in order. The planner **simulates it event by event** (`budget.simulate`), with the same waits as the runtime:

- the reader takes a slot only once the Python thread has released the slot's previous unit (its forward hook, right after launching it);
- a copy into a slot waits until compute has finished with the previous unit of that slot;
- a disk read waits until its pinned buffer has been copied;
- the compute of a block waits for its copy;
- at the first step the resident blocks arrive too, each into its own buffer, without waiting for a slot;
- the Python thread runs ahead of the GPU, except where it waits for it: from the second step on, the context refiners compare their inputs bit for bit before reusing their output (a synchronization), and launching a block takes it about 2.6 ms.

The last two rules came with the slot study below: without them the simulation let the reader run ahead whatever the number of slots, and predicted one slot 5–6% faster than it is.

A simple formula, "the maximum of compute and disk", is not enough: with 3 slots the reader cannot get more than a few units ahead, and when the cache serves many blocks in a row the disk sits idle and then becomes the bottleneck. The old adaptive estimator used exactly that formula and underestimated the wait.

The inputs of the simulation:

| Quantity | How it is obtained |
|---|---|
| Bytes of each unit | weight inventory |
| Disk speed, reads without the OS cache | calibration |
| Speed of host → GPU copies | calibration |
| Time of a DiT block, `a·token + b·token²` (the quadratic term is attention) | calibration, with random weights of the right shape |
| VAE decode in VRAM, `c + a·Mpixel + b·Mpixel²` | calibration |
| Fixed costs: per step (embedder, final layer, scheduler), first step (the GPU clocks back up), outside the phases | calibration, with a real 512² image |
| Process RAM without cache | calibration |
| Launch of one block by the Python thread (`launch_s`) | 2.6 ms, measured once on the VAST (acquire to release of a slot); not calibrated |
| GPU decode of the compressed weights (`decode_Bps`), and how much a decode beside a block delays it (`decode_contention`) | calibration (`tools/calibrate.py`, or `--lossless-only` to add it to a profile); 0.7, measured once on the VAST |

## Streaming slots

Work of December 6, 2026, on the `exp/slots` branch. The transformer used to stream through 3 slots, and fewer only when 3 did not fit. A slot is one DiT block (345 MiB), so a slot fewer is a resident block more: one block fewer to stream at every step, but the reader can get one unit less ahead of compute. The planner now tries 3, 2 and 1 slot under the same VRAM budget, and takes fewer only when they are predicted faster by more than 2% + 0.2 s (`SLOT_MARGIN`). It never gives the activations less: the cap, the reserve and the margins are those of `transformer_layout`. The runtime applies the choice before each image (`ConsumerRuntime.configure_slots`; `Engine` and `capture.py --ram-gib` do it). The text encoder keeps its 3 slots: its phase has the whole VRAM.

**The study** ([`tools/slot_study.py`](../tools/slot_study.py), [study.txt](evidence/slots/study.txt)). Every budget from 2.5 to 5.8 GiB of VRAM, RAM from 4 to 16 GiB, 512² to 2048², prompt new or cached, with the laptop and the VAST profiles. The planner's choice against 3 slots:

| | 512² | 1024² | 1536² | 2048² |
|---|---|---|---|---|
| Laptop | up to −7.1% (2 slots in 65 budgets, 1 in 20 of 168) | up to −3.4% | 0 | 0 |
| VAST | up to −5.0% | 0 | 0 | 0 |

At 1536² and 2048² a slot fewer is never faster: the step is compute-bound, and a slot fewer is a copy that no longer overlaps compute. Where the planner "chooses" fewer slots there, 3 did not fit. Fewer slots pay where the disk is the limit: 512² with little RAM for the cache, and 1024² on the laptop with little RAM.

**One staging buffer instead of two** gives its 345 MiB of RAM to the cache, but the disk then waits for every copy. It is never more than 1.1% faster than the best configuration with two, in either profile, so the runtime keeps two and the planner does not choose them (`plan(staging=...)` is there for the study).

**Measured on the VAST** under the laptop's limits (5.5 GiB of VRAM or less, `O_DIRECT`), every slot count forced with `capture.py --dit-slots`, three 512² images or two 1024² images per process; the first image of a process fills the cache, so the table compares the others ([m2-production-timing.txt](evidence/slots/m2-production-timing.txt)). Change of the total against 3 slots, measured (predicted by the model):

| VRAM / RAM, size | 2 slots | 1 slot | Planner |
|---|---|---|---|
| 5.5 / 4 GiB, 512² | −3.3% (−3.1%) | −4.7% (−4.6%) | 2 |
| 5.5 / 6 GiB, 512² | −3.6% (−3.4%) | −2.7% (−2.4%) | 2 |
| 4.5 / 8 GiB, 512² | −4.1% (−3.8%) | +9.6% (+6.8%) | 2 |
| 5.5 / 12 GiB, 512² | +3.0% (+2.9%) | +24.9% (+23.6%) | 3 |
| 5.5 / 8 GiB, 1024² | +0.4% (+0.5%) | +9.2% (+9.6%) | 3 |

- **The gain is real and small:** 3–5% of the total at 512² with little RAM on the VAST; the model predicts up to 7% on the laptop, whose disk is slower. In every case the planner takes the fastest count or, at 5.5/4, one 1.4% slower than it (inside the margin).
- **Bits:** all 70 images (forced counts, 512² and 1024²) and the 4 of a process where the planner chose 3, 3, 2 and 3 slots image by image are identical to the original: every tensor recorded and the PNG ([compare.txt](evidence/slots/compare.txt)).
- **What the first measurement got wrong.** The first matrix ([m1-capture-timing.txt](evidence/slots/m1-capture-timing.txt)) ran with `capture.py`'s tensor hashes. Each hash copies a tensor to the CPU, so the Python thread waits for the GPU: 34 times in the first step (the block outputs) and 4 times in every step. While it waits the reader stops once its free slots are full, so in those runs fewer slots lost more than they lose in `Engine.generate`, which hashes nothing during the denoise. A trace of the synchronizations ([trace-syncs.txt](evidence/slots/trace-syncs.txt)) found them, and the one the runtime itself has (the context refiners' check). `capture.py --no-step-hashes` now times the denoise as the engine runs it; the image, the initial latents, the text encoder and the decode are still recorded.
- **The model on the earlier images.** Replayed on the 81 exact-mode VAST images of `tools/model_check.py` with a fixed decode, the new rules leave the step as it was: median error +1.3%, 90th percentile 2.7% (2.8% before).
- **The first step.** `step0_extra_s` was calibrated with `capture.py`'s hashes, which make the first step wait for the GPU 34 times. Measured without them, the first 512² step on the VAST is about 0.8 s shorter, and the model overestimates the total of those runs by 2–6% for the first image of a process and 4–13% for the next ones ([m2 log](evidence/slots/m2-production-timing.txt)). It applies to every slot count and does not change the choice; calibrating it again is left open.
- **Known gap.** The single-slot 2048² on the laptop, 21–25% slower than predicted in performance mode's matrix ([performance.md](performance.md#on-the-laptop)), was measured with `capture.py` and its hashes (`tools/perf_matrix.sh`) at the VRAM minimum; the model now counts the synchronizations of the runtime, not those of the harness. It was not measured again (the laptop is not used for GPU runs during this work).

Reproduce: `python tools/slot_study.py --machine laptop=PROFILE --machine vast=PROFILE`; on the VAST, `capture.py ... --ram-gib R --machine PROFILE --dit-slots N --no-step-hashes`, then `python tools/slot_report.py --snapshot models/Z-Image-Turbo --machine PROFILE runs/...`.

## Compressed weights

When the compressed copy of the transformer is on disk (`tools/convert_lossless.py`, [compression.md](compression.md)), the planner plans each image with both weights and takes the faster: both give the original's bits, so the choice has no price but time, in the exact mode as in the performance mode (`plan(lossless=...)`; `Engine` and `capture.py --lossless-dir` pass it). What changes for a compressed unit:

- **Bytes**: it is read and copied as its file bytes, two thirds of the bf16 ones; the RAM cache holds that many more blocks.
- **Decode**: after its copy, on the copy stream, the GPU decodes it into the bf16 bytes (`Machine.lossless_seconds`: its bf16 bytes at `decode_Bps`). The next copy waits for it, and a block computing beside it is delayed by `decode_contention` of the time they overlap. A resident block is decoded once, when it is loaded. In a group the decode is paid once per load, for all the images.
- **Slots**: a streaming slot holds the block and, at its end, the compressed parts it is decoded from (`Item.slot_bytes`, the same rule as `streaming.Unit`): about 52 MiB more per slot, charged for every slot asked for, as the runtime charges it. One slot fewer of VRAM can be a resident block fewer.
- **Switching** to the other weights rebuilds the runtime and empties its caches: `loaded` prices it as for the FP8 weights, so the planner switches only when the gain pays for it. In `plan_group` the groups after the first find the first one's weights.

The result: where the disk or the PCIe link is the limit (512², little RAM) the compressed weights win, up to a third of the time; where compute is (1024², a group of 512² images on the VAST), the decode costs a little and the bf16 weights win. The VAST check is in [compression.md](compression.md#the-planners-choice).

**On the laptop** ([compression.md](compression.md#on-the-laptop)) the decode measured 87 GB/s (`calibrate.py --lossless-only`), close to the 90 GB/s assumed. Warm seconds per image at 5.5 GiB of VRAM, measured (predicted):

| Size, RAM, group | bf16 | Compressed |
|---|---:|---:|
| 512², 6 GiB, 1 | 31.8 (22.7) | 17.4 (15.8) |
| 512², 6 GiB, 4 | 9.68 (8.38) | 7.86 (8.13) |
| 1024², 8 GiB, 1 | 33.1–35.5 (30.3) | 31.8 (28.9) |
| 1024², 8 GiB, 2 | 28.0–30.1 (27.2) | 28.4–31.5 (27.3) |

The planner's choice was right in all four configurations, but the bf16 time at 512² is 40% too low. There the runtime read the bf16 blocks at about 1.55 GB/s against the profile's 2.39, and the compressed blocks at 2.2 GB/s. The cause is in the files, not in the model: the bf16 files are stored in thousands of 0.3 MiB pieces on that disk. With a sequential copy of the transformer the same image took 23.2 s against 22.7 predicted; the original took 28.5–28.7 s that hour. After the files were rewritten in place: 22.45 s ([disk-read.md](disk-read.md#the-laptop-after-the-fix)). The 1024² runs drifted by 7% over the session.

## Verification on the VAST

The experiments of the previous phases left 291 images with the full configuration and the measured times (corpus, cache sweep, exact-mode budget matrix, high resolution). [`tools/collect_runs.py`](../tools/collect_runs.py) collects them, [`tools/model_check.py`](../tools/model_check.py) derives the VAST profile and then replays every image in the model with the configuration it was run with.

Prediction error relative to the measurement (median; 90th percentile of the absolute error):

| | Median | 90th percentile |
|---|---:|---:|
| Steady-state step | −3.0% | 10.0% |
| Denoise | −3.0% | 8.5% |
| Total | −2.8% | 7.2% |
| Peak RAM | −0.1% | 11.2% |

The error is almost all in the transitional situations: the first image of a process, when the cache fills up, and above all the exact decode at high resolution (below).

## The exact decode at high resolution

In exact mode the full-size decode that does not fit in VRAM uses mapped RAM (see [exact.md](exact.md)). One anomaly remained: sometimes more VRAM made the decode slower. The explanation is below; it could not be removed with a simple rule, and the solution was to plan the decode ([decode.md](decode.md)).

**The cause.** A bf16 NCHW convolution asks cuDNN for a workspace as large as its input plus its output: cuDNN computes in NHWC and transposes both. At 1536² the upsampler convolution at 256 channels asks for 2.3 GiB, the ones at 128 channels 1.1–1.7 GiB. The kernels write and reread that space many times. If it ends up in mapped RAM, a convolution goes from 40 ms to 1.5–6.6 s. The activations, instead, are written and read about once per operation.

Measurements on the VAST (RTX 3060, PCIe 3.0 x16):

| From the GPU to mapped RAM | Speed |
|---|---:|
| Read (sum of a tensor) | 13.2 GB/s, as fast as PCIe |
| Write (fill) | 2.7 GB/s |
| Read plus write (SiLU) | 2.2 GB/s |
| GroupNorm | 1.5 GB/s |

*Write-combined* RAM (`cudaHostAllocWriteCombined`) gives exactly the same numbers.

**With the pool, what ends up in RAM depends on details.** The PyTorch allocator reuses freed blocks, so the same tensor lands in VRAM or in RAM depending on the history of previous allocations. A map of 45 decodes (1024², 1536², 2048²; VRAM limit from 0.8 to 5 GiB) shows it. All the decodes are identical bit for bit, but at 1536² the time ranges from 6 to 48 s and at 2048² from 32 to 100 s, with no regular trend with VRAM.

**A rule tried and discarded.** Reserving VRAM for the workspaces, recognizing them by their size during each convolution, sends more activations to RAM. The slow writes make them expensive, and fragmentation increases the total memory. The result is slower in 16 cases out of 26 and no more regular. The code was not kept.

**The solution: the planned decode** ([decode.md](decode.md)). The decoder is run operation by operation with the same kernels, and each operation first decides where its tensors live: the cuDNN workspace stays in VRAM, the activations that do not fit go to RAM with a copy or are written there only once. All 97 test decodes are identical to the original; at 2048² with 5 GiB of VRAM the decode goes from 32 to 9.8 s and the time becomes regular.

**The model.** The planner runs a dry run of the decode (`PlannedDecode.plan`, on the same limits as the runtime) and derives from it the host RAM and the bytes that cross PCIe; the time is the decode in VRAM plus those transfers, at the calibrated speeds. On the VAST matrix the median error is +0.7%; decodes with the workspace in RAM are overestimated by up to 27%. The only slow case left is the physical one: a convolution whose workspace alone exceeds the available VRAM (1536² below about 2.3 GiB, 2048² below about 4 GiB of VRAM for the decode).

## The planner in control, on the VAST

[`tools/budget_matrix.sh`](../tools/budget_matrix.sh) gives the runtime only the budget: `capture.py --vram-budget-gib V --ram-gib R --machine profile.json`. Before each image `budget.plan` chooses the cache and the runtime applies it. The profile is the one produced by `tools/calibrate.py` on the VAST. In each process the resolutions alternate (512², 1024², 1344×768, then 1536² in a separate process), so the cache reorganizes itself between one image and the next.

The first matrix, of December 4, still used the pool for the exact decode; the one with the planned decode is in the next section.

| VRAM | RAM | Identical to the original | Peak RSS (predicted) | Total measured / predicted |
|---:|---:|---|---:|---|
| 5.5 GiB | 4 GiB | 3/3; 1536² refused (needs 4.9 GiB) | 3.89 (3.7) | 512² 20.1/21 · 1024² 26.7/27 · wide 26.2/26 |
| 5.5 GiB | 8 GiB | 4/4 | 7.74 (7.6) | 15.3/16 · 26.6/27 · 26.0/26 · 1536² 84.8/82 (72–96) |
| 5.5 GiB | 12 GiB | 4/4 | 11.71 (11.6) | 18.3/18 · 25.4/26 · 24.9/25 · 1536² 87.4/85 (76–99) |
| 4.0 GiB | 6 GiB | 4/4 | 5.88 (5.7) | 20.7/22 · 26.4/27 · 25.8/26 · 1536² 76.5/89 (75–109) |
| 3.5 GiB | 10 GiB | 4/4 | 9.65 (9.6) | 17.6/18 · 25.7/35* · 25.0/34* · 1536² 80.7/96 (79–119) |

Times in seconds. Full report and manifests in [evidence/budget](evidence/budget/).

- **Bits:** all the images are identical to the original.
- **RAM:** it never exceeded the budget, and the prediction is off by at most 0.2 GiB.
- **Times:** outside the exact decode in RAM, prediction and measurement differ by at most 5%.
- **The two cases with the asterisk.** At 3.5 GiB the 1024² decode fit in VRAM, while the model assumed it did not. After this matrix the threshold became `2920 byte × pixel` of VRAM: with the new threshold the prediction is 25 s for both.
- **At 1536² the decode in RAM always falls inside the predicted range.** The RAM prediction is conservative: with the final rule, 1536² with 4 GiB of VRAM and 6 GiB of RAM would be refused (it asks for 6.3), even though the measurement stopped at 5.8.

## With the planned decode, on the VAST

The same matrix, on December 5, with the planned decode ([decode.md](decode.md)), the recalibrated profile and a 2048² in every configuration. The predictions come from the first calibration of the decode, with a single probe decode; the current calibration uses two and changes only the predicted decode time. Times in seconds. Report and manifests in [evidence/decode](evidence/decode/).

| VRAM | RAM | Identical | Peak RSS (predicted) | 512² · 1024² · wide | 1536² | 2048² |
|---:|---:|---|---:|---|---|---|
| 5.5 GiB | 4 GiB | 4/4 | 3.65 (3.6) | 20.5/21 · 26.6/27 · 26.0/26 | 63.8/62 | refused: needs 6.7 GiB of RAM |
| 5.5 GiB | 8 GiB | 5/5 | 7.71 (7.6) | 15.3/16 · 26.7/27 · 26.1/26 | 66.7/65 | 134.3/132 |
| 5.5 GiB | 12 GiB | 5/5 | 11.81 (11.7) | 18.3/19 · 25.4/26 · 24.8/26 | 69.3/68 | 133.0/131 |
| 4.0 GiB | 6 GiB | 4/4 | 5.69 (5.6) | 20.5/22 · 26.3/27 · 25.7/26 | 67.5/66 | refused: needs 11.7 GiB |
| 3.5 GiB | 10 GiB | 4/4 | 9.73 (9.6) | 17.6/18 · 25.6/27 · 25.0/26 | 70.0/69 | refused: needs 11.7 GiB |
| 3.0 GiB | 12 GiB | 5/5 | 11.67 (11.6) | 18.9/20 · 25.3/26 · 24.7/25 | 73.2/72 | 186.1/178 (164–197) |

- **Bits:** 27 images out of 27 identical to the original.
- **RAM:** always below the budget; the prediction is off by at most 0.15 GiB. In the first run of this matrix, at 3.0/12 the process had reached 12.85 GiB at 2048²: the decode kept pinned buffers in RAM that were already free. Now it releases them before pinning new ones, and the planner counts the maximum of those kept; at 3.0/12 the RSS is 11.53 GiB.
- **Times:** prediction and measurement differ by at most 7%; the slowest 2048² (3.0/12, with the workspace in RAM) falls inside the predicted range. 1536² now costs 64–73 s instead of 77–87 s.
- **1536² with 5.5 GiB of VRAM and 4 GiB of RAM** now fits: the planned decode asks for much less RAM than the pool.
- **2048²** needs at least 4 GiB of RAM for the decode with 5.5 GiB of VRAM; with 3.0–4.0 GiB of VRAM the decode has its workspace in RAM and it needs 9. The planner says so before starting.

## On the laptop

RTX 3060 Laptop 6 GB, 24 GB of RAM, NVMe, Windows 11. The calibration (`python tools/calibrate.py models/Z-Image-Turbo profile.json`, about two minutes plus a 512² image) gave:

| Measurement | Laptop | VAST |
|---|---:|---:|
| CUDA context | 1014 MiB | 113 MiB |
| Copies to the GPU | 5.3 GB/s | 13.2 GB/s |
| Disk | 1.8 GB/s (probe), 2.0 GB/s (image) | 3.7 GB/s |
| DiT block at 4128 tokens (1024²) | 88 ms | 82 ms |
| Decode in mapped RAM, per GiB | 14.7 s | 8.2 s |
| Process RAM without cache | 2.2 GiB | 2.4 GiB |

The CUDA context is this process's alone: on Linux, where CUDA counts every process, the calibration takes the driver's count after the context less the count before it, so what other programs hold while it runs is not taken as context; on Windows CUDA's own count already leaves the others out. The compute is almost the same as on the VAST; the disk and PCIe change. Without cache the laptop is always stalled waiting for the weights.

Two corrections came out of this:

- The calibration decode at 1280² (9.4 s instead of about 1 s) was close to the VRAM limit, and cuDNN had chosen another algorithm. The calibration now uses only sizes far from the limit.
- The disk speed changes from one session to another (2.3 GB/s in the smoke test, 2.0 today). The calibration takes it from the real image, which reads 80 GB, instead of from the short probe.

**The planner in control.** Budget of 5.8 GiB of VRAM (the desktop uses the integrated GPU) and 9 GiB of RAM, three images in the same process and the 1536² in a separate process:

| Image | Total measured / predicted | Peak RSS (predicted) | PNG |
|---|---|---:|---|
| hanfu 1024² (first of the process) | 36.1 / 34 s | 8.62 (8.6) | same as the smoke test |
| cat 1024² | 32.2 / 29 s | 8.63 (8.6) | same as the smoke test |
| neon_sign 1344×768 | 31.7 / 29 s | 8.63 (8.6) | no previous test |
| hanfu 1536², exact decode in RAM | 87.8 / 107 s (87–135) | 8.22 (8.6) | same as the smoke test |

- **RAM:** below the budget, within 0.05 GiB of the prediction.
- **Bits:** the original does not run on the laptop, so the comparison is with the images of the previous tests, made with different caches and budgets: the three that existed have the same SHA-256.
- **Times:** the steady-state step is underestimated by about 8% (2.9 s predicted, 3.2 measured). The exact decode at 1536² costs less than the calibration probe says: the measurement falls on the low edge of the range.

Over all 11 laptop images, replayed in the model with their configuration ([laptop-check.txt](evidence/budget/laptop-check.txt)): total +5.2% median and 18.9% at the 90th percentile; RAM −0.7% and 4.7%. The large error is in the exact decode and in the first images of the processes.

Predicted times on the laptop with the December 5 calibration, the one with the planned decode (`python -m zimage_consumer.budget --machine profile.json --size 1024x1024 --table`), in seconds; "–" = refused for RAM:

| VRAM \ RAM | 4 GiB | 6 GiB | 8 GiB | 10 GiB | 12 GiB | 16 GiB |
|---:|---:|---:|---:|---:|---:|---:|
| **1024²** | | | | | | |
| 3.0 GiB | 55 | 46 | 37 | 31 | 30 | 29 |
| 4.0 GiB | 46 | 37 | 30 | 29 | 28 | 27 |
| 5.5 GiB | 40 | 31 | 30 | 29 | 28 | 28 |
| **1536²** | | | | | | |
| 3.0 GiB | – | – | 160 | 159 | 158 | 158 |
| 3.5 GiB | – | – | 101 | 100 | 99 | 98 |
| 4.0 GiB | – | 70 | 69 | 68 | 68 | 68 |
| 5.5 GiB | 69 | 68 | 67 | 66 | 66 | 66 |
| **2048²** | | | | | | |
| 4.0 GiB | – | – | – | – | 287 | 285 |
| 5.0–5.5 GiB | – | – | – | – | 193 | 191 |
| 6.0 GiB | – | – | 139 | 138 | 137 | 137 |

Compared with the table made with the pool ([evidence/budget](evidence/budget/)):
- 1024² no longer has the jump between 4.0 and 4.5 GiB of VRAM.
- 2048² now fits in 8 GiB of RAM, as long as at least 4.1 GiB of VRAM are left for the decode: on the laptop that takes a 5.8 GiB budget. Before, it needed at least 10.6.
- Below that threshold, the largest convolution has its workspace in RAM: it needs 12 GiB of RAM and the prediction is pessimistic ([decode.md](decode.md#on-the-laptop)).

**The planner in control, with the planned decode.** Full images with `--machine` and the new profile:

| Budget | Image | Total measured / predicted | Decode | Peak RSS (predicted) |
|---|---|---|---:|---:|
| 5.8 GiB / 9 GiB | hanfu 1536² | 74.8 / 70 s | 3.7 s | 8.67 (8.6) |
| 3.5 GiB / 9 GiB | hanfu 1536², workspace in RAM | 99.3 / 101 s (90–120) | 29.4 s | 8.10 (8.6) |
| 5.8 GiB / 9 GiB | hanfu 2048² | 148.9 / 140 s (139–142) | 12.5 s | 8.70 (8.6) |

The 2048² in exact mode, with 9 GiB of RAM, was not possible on the laptop before. The DiT step at 16,512 tokens is underestimated by 5%: 16.4 s measured against 15.5 predicted.

Later, performance mode's matrix found that the smallest VRAM for 2048² was underestimated: the planner now counts 0.125 MiB of activations per token instead of 0.11, so 2048² needs 3.8 GiB of VRAM on the laptop ([performance.md](performance.md#a-fix-to-the-vram-minimum)).

The same 1536² with 5.8/9 GiB and the pool took 87.8 s. RAM always stays below the budget.

**Bits.** The two 1536² images are identical, in all 109 tensors, to the 1536² images made earlier on the laptop with the pool. They are not identical to the VAST reference, but the difference starts from the initial latents: the noise generated on the GPU changes from one card to another. The decode, instead, is identical to the original on the laptop too, starting from the same latents ([decode.md](decode.md#on-the-laptop)). The full comparison with the original run on the same laptop came later, and found the images identical ([references.md](references.md#the-original-on-the-laptop)).
