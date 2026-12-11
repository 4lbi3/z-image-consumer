# `w2` back to int8: outlier decomposition, and what the error really is

> Not wired: 0.2.0 runs ConvRot instead ([convrot.md](convrot.md), [performance.md](performance.md#profiles)). The study below is kept as it was written.

December 7, 2026, the laptop (RTX 3060 Laptop 6 GB, torch 2.15.0+cu132, triton-windows 3.9.0.post30, the `ao-venv` of [compiled.md](compiled.md)). A follow-up of [w8a8-quality.md](w8a8-quality.md) on the branch `exp/w2-outliers`: a prototype, not wired into the engine, the planner or the UI. Evidence in [evidence/w2-outliers](evidence/w2-outliers/).

**The question.** The W8A8 finalist keeps `w2`, `k` and `v` in bf16 (19.2 s warm at 1024², 54 ms per block). Can `w2` go back to int8 with an LLM.int8-style decomposition, so that the block gets faster without losing quality? The decomposition keeps a fixed set of outlier input channels in bf16 and quantizes the rest.

**The answer.**
- **No-go for the decomposition.** Static outlier channels remove little of `w2`'s error: 0.0743 → 0.0636 with 128 channels, against a 0.0198 floor. Every full configuration with a decomposed `w2` stays above FP8 (0.0600): the best is 0.0772, against the finalist's 0.0541. So no candidate reached steps 3–5. Nothing was converted, and no full images were made.
- **What the error is.** A diagnosis on `w2` alone (simulated) shows that the error comes from the activations' per-token scales, not from the weights:
  - int8 weights with bf16 activations: 0.0221, near the floor;
  - int8 activations per token with bf16 weights: 0.0734, all of the error.
  - The outliers are large in different channels on different tokens, so a fixed channel set cannot catch them.
- **What fixes it: per-group activation scales.** One scale per token and per 128 consecutive input channels; the weights stay int8 per row, as in today's all-int8 file. In simulation, on all seven Linears:
  - proxy 0.0376, against 0.0541 for the finalist and 0.0600 for FP8;
  - per-step error on the 3 evaluation items 0.029 / 0.034 / 0.038, against 0.041 / 0.050 / 0.052 for the finalist.
  - Its speed is unknown: it needs an int8 GEMM that applies one scale per 128-wide K tile, which `torch._int_mm` cannot do (below).

## Method (reused, nothing recomputed)

- **Proxy:** the teacher-forced velocity error of [w8a8-quality.md](w8a8-quality.md#the-proxy-teacher-forced-velocity-error), on `hanfu-512-s42` and `neon_sign-512-s42`, mean of the two. It uses the same exact references (`logs/w8a8q/ref`) and the same simulation (`CompiledBlocks(simulate=True)`). The historical numbers are quoted from [evidence/w8a8-quality](evidence/w8a8-quality/), not re-measured.
- **Outlier channels:** per block, the `k` input channels of `w2` with the largest maxima in the existing calibration (`logs/w8a8q/calibration.pt`, 5 prompts not evaluated). The same `k` in every block gives one graph per token count.
- **The decomposed Linear** (`_linear_w8a8_split` in [compiled.py](../zimage_consumer/compiled.py)):
  - for the input with the outlier channels set to zero: per-token int8 scales over the other channels, then `_int_mm` with the int8 weight, whose outlier columns are zero and whose row scales ignore them;
  - plus the bf16 product of the outlier channels with their bf16 weight columns;
  - the two parts summed in float32.
  - The converter (`--outliers K`) stores the indices (`<w2>.outlier_index`, int64) and the columns (`<w2>.weight_outlier`, bf16, 3840 × k) next to the int8 weight. The simulation derives them at load from the calibration.
- **The diagnosis** (`fake=` in a policy, simulate only, `fake_tensors` in [compiled.py](../zimage_consumer/compiled.py)) computes in float32 with the rounding of each variant:
  - `weight`: int8 weights per row, bf16 activations;
  - `act`: int8 activations per token, bf16 weights;
  - `act-gN`: activations per token and N channels, bf16 weights;
  - `w8a8-gN`: activations per token and N channels, int8 weights per row;
  - `wgroup-gN`: activations per token, weights per row and N columns.
  - `fake_on=` limits it to some Linears.
  - Control: `fake=w8a8` (the same rounding as the real W8A8, in float32) gives 0.0734, against 0.0743 for the real W8A8 of `w2`.
- **Block timing** (`w8a8_quality.py time`): one block at 4224 tokens (1024² plus a caption) with random weights of the real shapes, compiled, median of 30 calls. The two historical configurations ran as anchors in the same process.

## Step 1: `w2` alone decomposed (rest bf16)

| `w2` | proxy (hanfu / neon) | mean |
|---|---|---:|
| bf16 (floor, historical) | 0.0201 / 0.0195 | 0.0198 |
| W8A8 per token (historical) | 0.0706 / 0.0781 | 0.0743 |
| decomposed, k = 16 | 0.0677 / 0.0710 | 0.0693 |
| decomposed, k = 32 | 0.0648 / 0.0669 | 0.0658 |
| decomposed, k = 64 | 0.0642 / 0.0672 | 0.0657 |
| decomposed, k = 128 | 0.0635 / 0.0636 | 0.0636 |

From k = 16 to 128 the gain flattens, at less than a fifth of the way to the floor.

## The diagnosis: weights or activations (`w2` alone, simulated)

| `w2` arithmetic | mean proxy |
|---|---:|
| control: W8A8 per token, float32 (`fake=w8a8`) | 0.0734 |
| int8 weights, bf16 activations (`weight`) | **0.0221** |
| int8 activations per token, bf16 weights (`act`) | **0.0734** |
| activations per 128 channels, bf16 weights (`act-g128`) | 0.0248 |
| W8A8, activations per 128 channels (`w8a8-g128`) | 0.0263 |
| W8A8, activations per 256 channels | 0.0304 |
| W8A8, activations per 512 channels | 0.0355 |
| W8A8, activations per 1024 channels | 0.0391 |
| W8A8, weights per 128 columns (`wgroup-g128`) | 0.0736 |

The error of `w2` is all in the per-token activation scale. Finer weight scales change nothing, and finer activation scales remove almost all of it. The calibration's maxima (up to ~8,000× the median in `layers.0`) are maxima over every token: the channels that are extreme vary from token to token, which a fixed channel set does not follow.

## Step 2: full configurations

| configuration (int8 / bf16) | `w2` | mean proxy |
|---|---|---:|
| FP8 transformer (historical) | — | 0.0600 |
| finalist: q, out, w1, w3 / k, v, w2 (historical) | bf16 | 0.0541 |
| all seven int8 (historical) | per token | 0.0964 |
| all seven | decomposed k = 128 | 0.0919 |
| k in bf16 | decomposed k = 128 | 0.0846 |
| k, v in bf16 | decomposed k = 128 | 0.0772 |
| all seven | per 128 channels (simulated), the rest per token | 0.0778 |
| k in bf16 | per 128 channels (simulated), the rest per token | 0.0667 |
| k, v in bf16 | per 128 channels (simulated), the rest per token | 0.0575 |
| **all seven, every Linear per 128 channels (simulated)** | per 128 | **0.0376** |
| all seven, every Linear per 256 channels (simulated) | per 256 | 0.0434 |
| k, v in bf16, the other five per 128 channels (simulated) | per 128 | 0.0339 |

- The decomposition misses the target (≤ 0.0541) and even FP8's 0.0600 in every configuration.
- Even a `w2` almost at the floor (per 128 channels) leaves the k, v-bf16 configuration at 0.0575: the other Linears' per-token scales cost as much. So the fix has to apply to every Linear.

**Evaluation items, per-step error (cat-1024 / hanfu-1024 / neon_sign-wide, seed 42):**

| configuration | cat | hanfu | neon |
|---|---:|---:|---:|
| all seven int8, per token (historical) | 0.081 | 0.089 | 0.092 |
| FP8 (historical) | 0.050 | 0.055 | 0.061 |
| finalist (historical) | 0.041 | 0.050 | 0.052 |
| **all seven, per 128 channels (simulated)** | **0.029** | **0.034** | **0.038** |

## Step 3: block timing (4224 tokens, synthetic weights)

| configuration | block, median | historical, in the run |
|---|---:|---:|
| all seven int8 (anchor) | 42.5 ms | 38 ms |
| finalist (anchor) | 58.1 ms | 54 ms |
| all seven, `w2` decomposed k = 128 | 43.6 ms | — |
| k, v in bf16, `w2` decomposed k = 128 | 50.5 ms | — |
| k, v in bf16, `w2` decomposed k = 32 | 50.6 ms | — |

- The synthetic block runs 8–12% above the historical in-run times (the GPU was at 75–76 °C and 1.16–1.73 GHz); the ratios are what count.
- The decomposition itself is cheap, about 1 ms per block over plain W8A8 (2.6%). Its problem is quality, not speed.
- The per-group arithmetic was not timed: `torch._int_mm` has one scale per row and per column only, and the float32 simulation says nothing about speed.

## Steps 4 and 5

Not run: no decomposed candidate passed step 2, so the gate (proxy ≤ 0.0541 first) leaves nothing to convert, run as full images or crop. The baseline, FP8 and the old configurations were not re-run.

## Gate

| gate | decomposed `w2` (best: k, v bf16, k = 128) | result |
|---|---|---|
| proxy ≤ 0.0541 at 512² | 0.0772 | **fail** |
| ≤ the finalist on the 3 evaluation items | not measured (failed above) | — |
| 8-item PSNR / SSIM ≥ FP8 within noise | not run | — |
| warm 1024² clearly under 19.18 s | not run (block 50.5 against 58.1 ms) | — |
| ≤ 5.5 GiB, 0 recompiles after warm-up | not run | — |

## Verdict

- **No-go for the static outlier decomposition of `w2`.** It is cheap to run, but it lowers `w2`'s error by at most 14% (a fifth of the gap to the floor), and every configuration that uses it is worse than FP8.
- **Proposed next step: per-group activation scales (128 channels) on every Linear, the weights int8 per row.** In simulation it is the best configuration measured so far, with every Linear int8: proxy 0.0376, and the evaluation items 28–32% below the finalist's per-step error.
  - **Weights:** the same as today's all-int8 file (`models/Z-Image-Turbo-int8`, 185 MB per block), so no new conversion.
  - **What is missing:** a W8A8 GEMM with one activation scale per token and per 128-wide K tile. It would be a Triton kernel: the int8 dot of each K tile into int32, then multiplied by that tile's activation scale and accumulated in float32. The per-group quantization of the input is an elementwise pass that inductor fuses.
  - **The question it has to answer:** whether that kernel stays near `_int_mm`'s 38 ms per block. The all-int8 file's whole-image time is 15.2 s warm; the finalist's is 19.2 s.

## Files and disk

- Code:
  - [zimage_consumer/compiled.py](../zimage_consumer/compiled.py):
    - `_linear_w8a8_split`, `outlier_channels`, `split_columns`;
    - the `outliers=` and `fake=` / `fake_on=` policy keys, and `_linear_fake` with `fake_tensors` (simulate only);
    - `CompiledBlocks(outliers=, outlier_k=)`, and the block function's optional `i2`, `o2`.
  - [tools/convert_int8.py](../tools/convert_int8.py): `--outliers K`.
  - [tools/compiled_probe.py](../tools/compiled_probe.py): the outlier count from the marker.
  - [tools/w8a8_quality.py](../tools/w8a8_quality.py): outliers and `fake=` in `sweep`, and the new `time` subcommand.
  - [tests/test_compiled.py](../tests/test_compiled.py): 6 more tests:
    - the decomposed Linear equals the int8 product over the masked input plus the bf16 outlier product, on the CPU uncompiled;
    - the policy keys;
    - the simulated tensors;
    - `prepare`'s placeholders;
    - the converter's output;
    - the diagnosis.
  - No shared core file changed: `runtime.py`, `streaming.py`, `budget.py`, `engine.py` and `weights.py` are as in `experimental`. Exact mode is untouched; the block function's new arguments default to None.
- Models: no conversion was made by this task. Kept from earlier tasks: `models/Z-Image-Turbo-int8` (6.3 GB) and `models/Z-Image-Turbo-int8-keep-w2-k-v` (8.6 GB).

## Limits

- The proxy items are two 512² prompts (plus the 3 evaluation items for the per-group configuration), the same ones the finalist was chosen on.
- The per-group result is a float32 simulation: a real kernel rounds its float32 accumulation differently, by far less than the effects measured here (the control is within 0.001 of the real W8A8).
- One laptop, the GPU at 60–87 °C and 1.0–1.97 GHz during the sweeps.
