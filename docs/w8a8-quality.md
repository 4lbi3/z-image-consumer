# W8A8 quality: which Linears to quantize, and SmoothQuant

> Not wired: 0.2.0 runs ConvRot instead ([convrot.md](convrot.md), [performance.md](performance.md#profiles)). The study below is kept as it was written.

December 7, 2026, the laptop (RTX 3060 Laptop 6 GB, torch 2.15.0+cu132, triton-windows 3.9.0.post30, the `ao-venv` of [compiled.md](compiled.md)). A follow-up of [compiled.md](compiled.md) on the branch `exp/w8a8-quality`: still a prototype, not wired into the engine, the planner or the UI. Evidence in [evidence/w8a8-quality](evidence/w8a8-quality/).

**The question.** Compiled W8A8 halves the 1024² image (29.7 → 14.6 s) but its images drift further from the exact ones than today's FP8 transformer. Can mixed precision (some Linears kept in bf16) or SmoothQuant bring it at least as close to exact as FP8, while the warm 1024² image stays at or under 25.0 s (5.5 GiB VRAM, 8 GiB RAM; 10% + 2 s under the 29.67 s baseline)?

**The answer.** Mixed precision works; SmoothQuant does not.
- **W8A8 with `w2`, `k` and `v` kept in bf16** (int8: q, out, w1, w3) is as close to exact as FP8 within what these measures can tell apart.
  - Its per-step error is 13% below FP8's on the evaluation items.
  - Over 8 items it beats FP8 on half, in PSNR and in SSIM: mean SSIM 0.879 against 0.870, mean PSNR 23.4 against 23.7 dB.
- **Speed:** its warm 1024² image takes 19.2 s against the baseline's 29.3 s (−34%), with 0 recompiles and 5,135 MiB of VRAM at most.
- **SmoothQuant made every configuration worse.** The input of `w2` carries channels up to 8,000 times the median, and moving them into the weights ruins `w2`'s per-row scales.

## Method

### What can be measured cheaply

- **A simulation of any variant without converting it.** With `CompiledBlocks(simulate=True)` ([zimage_consumer/compiled.py](../zimage_consumer/compiled.py)) the runtime streams the bf16 weights, and before each block the GPU smooths and quantizes them with the converter's own functions. It is bit for bit the converted file: the all-int8 simulation gave the same image as the INT8 file of [compiled.md](compiled.md), freshly compiled (below for "freshly").
- **A policy** says which Linears are int8, per Linear type (q, k, v, out, w1, w3, w2) and per block (`layers=0-4;refiners=0`). Each Linear chooses its arithmetic by its weight: int8 with a scale, or bf16 without. Every distinct pattern of int8 and bf16 Linears is one more compiled graph per token count.
- **SmoothQuant** moves per-channel scales from the activations to the weights: per input channel, s_j = max|X_j|^α / max|W_j|^(1−α), W over the Linears that read X. 1/s is folded into the preceding operation, so the run time does not change at all:
  - q, k, v read `rms(x) · attention_norm1 · (1 + scale_msa)`: into `attention_norm1`'s weight;
  - w1, w3: into `ffn_norm1`'s weight;
  - out reads the attention output, which is linear in v: into the rows of v;
  - w2 reads `silu(w1 h) · w3 h`: into the rows of w3.
  - Folded without quantizing, the smoothing leaves the bf16 result where it was (0.0194 against 0.0198 in the proxy below): the folding is right.
- **The calibration** ([tools/w8a8_quality.py](../tools/w8a8_quality.py) `calibrate`): the per-channel maxima of each group's input over every block, step and token of five corpus prompts that are not evaluated: `portrait-512`, `landscape-512`, `anime-512`, `long_scene-1024` and `interior-wide`, seed 42.

### The proxy: teacher-forced velocity error

- **The reference** is the exact runtime's run of the item: the transformer's inputs and output at each of the 8 steps (its image has the bits of the exact reference).
- **Teacher-forced:** each step of the candidate's run gets the exact run's inputs (latent, timestep, caption features), so the errors do not compound. The error of a step is the relative L2 of the transformer's output, the velocity, against the exact output; the proxy is its mean over the 8 steps.
- **Items:** `hanfu-512-s42` and `neon_sign-512-s42`, 512² (the two prompts the FP8 comparison found hardest). A configuration takes about a minute.
- **Why not image PSNR for the sweep:** a free-running image amplifies any change. Two compiles of the very same W8A8 configuration gave images 25.6 dB apart (`hanfu-512`), and their PSNR against exact moved from 22.4 to 24.1 dB. The velocity error of one step is not amplified.

### Compiles are not reproducible

Inductor benchmarks kernel choices on the device when it compiles, and different choices round differently. Within one inductor cache the images are bit for bit the same (a rerun from [compiled.md](compiled.md)'s cache reproduced its image); a new cache can give another image. So each image PSNR below is one draw: ±2 dB on an item is noise. `TORCHINDUCTOR_DETERMINISTIC=1` turns the benchmarking off, but did not help: two fresh compiles of the finalist still gave different images, at the same speed (19.2–19.5 s). Two fresh compiles of the finalist differ from each other by 25–34 dB per item. For the product: a performance-mode image is reproducible as long as the inductor cache is kept.

## Path 1: which Linears, which layers

Teacher-forced velocity error at 512², mean of `hanfu` and `neon_sign`; one Linear type, or one group of layers, int8 and everything else bf16 ([sweep-512.jsonl](evidence/w8a8-quality/sweep-512.jsonl)):

| Configuration (int8 part) | hanfu | neon_sign | Mean |
|---|---:|---:|---:|
| nothing (compiled bf16: the floor) | 0.0201 | 0.0195 | 0.0198 |
| **everything (today's W8A8)** | 0.0970 | 0.0957 | **0.0964** |
| q only | 0.0347 | 0.0338 | 0.0343 |
| k only | 0.0511 | 0.0512 | 0.0511 |
| v only | 0.0453 | 0.0473 | 0.0463 |
| out only | 0.0267 | 0.0221 | 0.0244 |
| w1 only | 0.0340 | 0.0352 | 0.0346 |
| w3 only | 0.0342 | 0.0377 | 0.0360 |
| **w2 only** | 0.0706 | 0.0781 | **0.0743** |
| layers 0–4 only | 0.0358 | 0.0429 | 0.0394 |
| layers 5–9 only | 0.0416 | 0.0389 | 0.0403 |
| layers 10–14 only | 0.0437 | 0.0415 | 0.0426 |
| layers 15–19 only | 0.0549 | 0.0561 | 0.0555 |
| layers 20–24 only | 0.0640 | 0.0621 | 0.0630 |
| layers 25–29 only | 0.0391 | 0.0389 | 0.0390 |
| the 4 refiners only | 0.0462 | 0.0421 | 0.0441 |
| *FP8 transformer (today), for the target* | 0.0577 | 0.0622 | *0.0600* |

- **`w2` carries most of the error.** Its excess over the floor (in squares, which add roughly) is 5.1 of the 8.9 thousandths of the whole; k and v come next (2.2 and 1.8), q, w1, w3 near 0.8 each, out 0.2.
- **The reason is in the calibration:** the input of `w2`, `silu(w1 h) · w3 h`, has channels far above the rest. In `layers.0` the largest is 7,900 times the median, in `layers.10` 2,200 times, in `layers.28` 100 times. With one scale per token, most of the other channels of that token round to a few levels or to zero. In the six blocks looked at, the inputs of q, k, v, w1 and w3 stay within 10–260 times the median, and that of out within 4–30.
- **Across the depth, layers 15–24 matter most** and layers 25–29 least, though the last layers have the largest error of their own update (7–9.5%, against 1–4% in layers 5–16, [probe-512.jsonl](evidence/w8a8-quality/probe-512.jsonl)). A block's own error does not say how much it moves the result.
- **The refiners** are not where the error is: keeping them bf16 on top of `w2` changed nothing (0.0758 against 0.0754).

### Keeping the sensitive Linears in bf16

| int8 Linears (everything else bf16) | Proxy 512² | Proxy, evaluation items |
|---|---:|---:|
| q, k, v, out, w1, w3, w2 (today) | 0.0964 | 0.0870 |
| q, k, v, out, w1, w3 (`w2` bf16) | 0.0754 | 0.0665 |
| q, v, out, w1, w3 (`w2`, `k` bf16) | 0.0667 | 0.0584 |
| **q, out, w1, w3 (`w2`, `k`, `v` bf16)** | **0.0541** | **0.0481** |
| out, w1, w3 | 0.0489 | – |
| out | 0.0244 | – |
| *FP8 transformer* | *0.0600* | *0.0552* |

The "evaluation items" column is the same proxy at the evaluation sizes, on `cat-1024`, `hanfu-1024` and `neon_sign-wide` (references from the exact runtime), with the converted files themselves ([eval-tf.jsonl](evidence/w8a8-quality/eval-tf.jsonl)). With `w2`, `k` and `v` in bf16 the error is below FP8's on each of the three: 0.041, 0.050 and 0.052 against 0.050, 0.055 and 0.061.

## Path 2: SmoothQuant

All seven Linears int8, smoothed with the calibration's maxima ([sweep-512.jsonl](evidence/w8a8-quality/sweep-512.jsonl)):

| Smoothing | Mean proxy (512²) |
|---|---:|
| none | 0.0964 |
| α 0.3, all groups | 0.1126 |
| α 0.5, all groups | 0.1310 |
| α 0.7, all groups | 0.3045 |
| α 0.85, all groups | 0.4351 |
| α 0.5, q k v and w1 w3 only (folded into the norms) | 0.0945 |
| α 0.5, out only | 0.0954 |
| α 0.2, w2 only | 0.1070 |
| α 0.5, w2 only | 0.1390 |
| α 0.5 folded, nothing quantized (check) | 0.0194 |
| `w2` bf16, plus α 0.5 on q k v and w1 w3 | 0.0773 (without: 0.0754) |

- **Every smoothing of `w2` is worse than none.** The weights of `w2` are quantized with one scale per output row. s moves the outlier channels' range into a few columns of `w2`, which then set every row's scale, and the other 10,000 columns lose their precision. At α 0.2 most of the outliers' range stays in the activations, and the weights already suffer.
- **Elsewhere it is nearly neutral:** 0.0945 against 0.0964 for the groups folded into the norms, and nothing on top of the mixed precision.
- **Its run-time cost is zero** (everything folded), but nothing here is worth keeping. Splitting the few outlier channels of `w2` off into a small bf16 product (LLM.int8's decomposition) would attack the actual cause; it was not tried.

## Full images

Each W8A8 file converted by [tools/convert_int8.py](../tools/convert_int8.py) `--policy`, then images as in [compiled.md](compiled.md): a cold process (empty inductor cache), the four evaluation items, then three warm `hanfu-1024` ([full/](evidence/w8a8-quality/full/), [summary.json](evidence/w8a8-quality/summary.json)). Same timer boundaries, the planner's plan for each file at 5.5 GiB VRAM and 8 GiB RAM. The baseline (the planner's performance pick, the exact profile) and today's W8A8 were measured again in the same session, after the disk had settled ([recheck/](evidence/w8a8-quality/recheck/)).

| | Baseline (exact) | W8A8, all int8 | `w2` bf16 | `w2`, `k` bf16 | **`w2`, `k`, `v` bf16** |
|---|---:|---:|---:|---:|---:|
| Bytes per block | 362 MB (compressed: less on disk) | 185 MB | 224 MB | 239 MB | **254 MB** |
| Transformer on disk | 12.3 GB in bf16 (it streams the compressed copy) | 6.3 GB | 7.6 GB | 8.1 GB | **8.6 GB** |
| Resident blocks, transformer blocks cached in RAM | 6, 2 | 16, 0 | 13, 3 | 12, 4 | **11, 4** |
| Block, measured by the runtime | 85–95 ms | 38 ms | 47 ms | 50 ms | **54 ms** |
| Warm images | 29.27, 29.26, 29.84 s | 16.02, 15.18, 14.79 s | 17.50, 17.51, 17.57 s | 18.50, 18.68, 18.84 s | **19.41, 19.10, 19.18 s** |
| **Warm median** | **29.27 s** | **15.18 s** (−48%) | **17.51 s** (−40%) | **18.68 s** (−36%) | **19.18 s** (−34%) |
| Gate: ≤ 25.0 s (≤ 24.3 s in this session) | – | yes | yes | yes | **yes** |
| First image, cold (2 graphs) | 33.5 s | 27.2 s (cached) – 48.4 s | 41.6 s | 45.1 s | **45.3 s** |
| Recompiles after warm-up | – | 0 | 0 | 0 | **0** |
| Graphs per token count | – | 1 | 1 | 1 | **1** |
| Peak VRAM (device) | 4,937 MiB | 5,155 MiB | 5,155 MiB | 5,275 MiB | **5,135 MiB** |
| Disk read per warm image | 51.2 GB | 29.0 GB | 34.7 GB | 37.0 GB | **40.7 GB** |

- **The mixed blocks keep one graph per token count:** every block has the same pattern (the policy applies to all of them), so the compile count is that of [compiled.md](compiled.md): 6 graphs for the 4 items, 43–55 s cold.
- **Bigger blocks, fewer resident:** with `w2`, `k` and `v` in bf16 a block is 254 MB, 11 stay resident against 16, and the disk reads 40.7 GB per image. The step (1.92 s) is 12% over the block compute (32 × 54 ms = 1.72 s): a little disk-bound at 8 GiB.
- **The all-int8 rows of the first run** (19.24, 14.63, 20.75 s) came right after the conversions had written 23 GB: the disk was still flushing them, and the baseline's steps of that run jumped to 4.7 s. Both were measured again later; the table has the second run.

Quality against the exact images (PSNR dB, SSIM), the four evaluation items, then four more seeds of the same prompts:

| Item | FP8 transformer | W8A8, all int8 | `w2` bf16 | `w2`, `k` bf16 | **`w2`, `k`, `v` bf16**, compile 1 | **compile 2** |
|---|---:|---:|---:|---:|---:|---:|
| cat-1024-s42 | 31.06, 0.966 | 22.11, 0.858 | 23.68, 0.882 | 23.57, 0.882 | 24.57, 0.899 | 25.50, 0.911 |
| hanfu-1024-s42 | 25.15, 0.922 | 21.74, 0.871 | 22.98, 0.884 | 24.55, 0.926 | 22.87, 0.886 | 24.35, 0.909 |
| hanfu-512-s42 | 24.68, 0.914 | 22.93, 0.896 | 25.52, 0.930 | 25.58, 0.923 | 25.20, 0.922 | 25.59, 0.926 |
| neon_sign-wide-s42 | 21.78, 0.769 | 21.74, 0.802 | 19.49, 0.691 | 24.09, 0.849 | 24.56, 0.865 | 22.82, 0.843 |
| **Mean, 4 items** | **25.67, 0.893** | 22.13, 0.857 | 22.92, 0.847 | 24.45, 0.895 | **24.30, 0.893** | **24.57, 0.897** |
| cat-1024-s7 | 25.52, 0.920 | | | | | 23.65, 0.891 |
| hanfu-1024-s7 | 21.59, 0.876 | | | | | 23.51, 0.919 |
| hanfu-1024-s1234 | 19.67, 0.854 | | | | | 18.95, 0.832 |
| neon_sign-wide-s7 | 20.18, 0.739 | | | | | 22.58, 0.803 |
| **Mean, 8 items** | **23.70, 0.870** | | | | | **23.37, 0.879** |

- **Against FP8 the finalist wins 4 of the 8 items, in PSNR and in SSIM alike.** Its SSIM mean is equal or higher; its PSNR mean is 0.3 dB lower over 8 items, 1.1–1.4 dB over the first 4. The gap comes from `cat-1024-s42`, where FP8 stays unusually close (31 dB; 25.5 on seed 7).
- **The two compiles of the finalist** differ by up to 1.7 dB on an item (`neon_sign-wide`: 24.6 and 22.8), as much as the configurations do from each other: the per-item numbers are single draws.
- **Today's W8A8 measured again** (a fresh compile) gives 22.1 dB on average, as in [compiled.md](compiled.md) (22.0).

By eye ([sheet-exact-fp8-w8a8.png](evidence/w8a8-quality/sheet-exact-fp8-w8a8.png), [crops-exact-fp8-w8a8.png](evidence/w8a8-quality/crops-exact-fp8-w8a8.png): exact, FP8, all int8, `w2` `k` `v` bf16; [grid-int8-keep-w2-k-v.png](evidence/w8a8-quality/grid-int8-keep-w2-k-v.png): exact, finalist, difference ×4):

- **The finalist redraws about as much as FP8.** The hanfu fan keeps the exact image's pine, which all-int8 had replaced with another motif; the birds differ a little, as they do in FP8. The neon sign and the shop are those of exact, the clerk a little fainter. The cat's eyes, fur and whiskers are those of exact.
- **No artefacts** in any of them: no noise, banding, colour shift or broken text.

## How the planner would see it

[compiled.md](compiled.md)'s sketch holds, with the variant as one more transformer kind: its bytes per block from the file (254 MB), its block time (54 ms at 4224 tokens here), one graph per token count, and its loss price. The planner's estimate for the finalist was 19.7 s for the 19.2 s measured.

## Verdict

- **Go for `w2`, `k`, `v` in bf16, the rest W8A8,** as the compiled performance transformer.
  - Warm 1024² in 19.2 s, against 29.3 s for today's performance pick (−34%; the gate is 24.3–25.0 s).
  - 5,135 MiB of VRAM at most, 0 recompiles after warm-up.
  - As close to exact as the FP8 transformer by every measure here: per-step error below FP8's on all five items measured; PSNR and SSIM within the run-to-run spread, half the items better.
- **Not settled by these numbers:** the mean PSNR over the 4 evaluation items is 1.1–1.4 dB under FP8's, all of it from the cat at seed 42. If the bar is "PSNR mean of these 4 items ≥ FP8's", it misses. If the bar is "no worse than FP8 beyond the noise", it passes.
- **Not done:**
  - not wired into the engine or the planner;
  - SmoothQuant and per-depth mixes are not worth wiring;
  - the outlier decomposition of `w2` might allow `w2` back in int8 and is the next thing to try if 19.2 s is to come down toward 15 s;
  - Sage stays out.

## Files and disk

- Code:
  - [zimage_consumer/compiled.py](../zimage_consumer/compiled.py): the per-weight Linear choice, `policy`, `simulate`, `probe`, `calibrate`, SmoothQuant's `smoothing_scales`, `smooth` and `smooth_one`, and a GPU quantization equal to the CPU's;
  - [tools/convert_int8.py](../tools/convert_int8.py): `--policy`, `--calibration`, `--alpha`, `--groups`;
  - [tools/compiled_probe.py](../tools/compiled_probe.py): reads the policy from the converted file's marker;
  - [tools/w8a8_quality.py](../tools/w8a8_quality.py): new;
  - [tests/test_compiled.py](../tests/test_compiled.py): 7 more tests.
  - No shared core file changed: `runtime.py`, `streaming.py`, `budget.py` and `engine.py` are as in `experimental`.
- Models kept: `models/Z-Image-Turbo-int8` (6.3 GB, [compiled.md](compiled.md)), `models/Z-Image-Turbo-int8-keep-w2-k-v` (8.6 GB, the finalist). The `keep-w2` and `keep-w2-k` conversions (7.6 and 8.1 GB) were deleted after the runs.

## Limits

- One laptop, the GPU at 70–84 °C and 1.44–1.95 GHz.
- The 4 + 4 items are a sample of 3 prompts; the PSNR of one image moves by up to 2 dB between two compiles of the same file.
- The calibration's five prompts were seed 42 only; SmoothQuant failed for a structural reason (per-row weight scales against channel outliers), which more calibration would not change.
- The proxy items `hanfu-512` and `neon_sign-512` are an evaluation item and a size of an evaluation prompt: the choice of the finalist was made on them, then confirmed on the other items.
