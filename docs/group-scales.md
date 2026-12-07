# W8A8 with per-group activation scales: a Triton kernel

> Not wired: 0.2.0 runs ConvRot instead ([convrot.md](convrot.md), [performance.md](performance.md#profiles)). The study below is kept as it was written.

December 7, 2026, the laptop (RTX 3060 Laptop 6 GB, sm_86, torch 2.15.0+cu132, triton-windows 3.9.0.post30, the `ao-venv` of [compiled.md](compiled.md)). A follow-up of [w2-outliers.md](w2-outliers.md) on the branch `exp/group-scales`: a prototype, not wired into the engine, the planner or the UI. Evidence in [evidence/group-scales](evidence/group-scales/).

**The question.** [w2-outliers.md](w2-outliers.md) found that the W8A8 error comes from the activations' per-token scales. With one scale per token and per 128 input channels, all seven Linears int8 simulate at a proxy of 0.0376, against 0.0541 for the finalist (`w2`, `k`, `v` in bf16) and 0.0600 for FP8. Can a real kernel run that fast enough: a block near 38–42 ms at 4224 tokens, and at most about 48 ms, against 54–58 ms for the finalist?

**The answer: no-go at step 3.**
- **The kernel is correct.** It matches its float32 arithmetic to 2–4·10⁻⁵ and the simulation to 1·10⁻⁴, and it runs inside the compiled block as one graph.
- **The block takes 53.3–53.6 ms,** against 57.7 ms for the finalist and 42.1 ms for all-int8, measured in the same process. That is 7.5% faster than the finalist, not the ≤ 48 ms the plan asked for.
- **Triton on this GPU is the limit, not the scales.** A plain Triton int8 GEMM, with no group scales at all, is already 1.35–1.4× slower than cuBLAS's `_int_mm` at these shapes. Even a free scaling would leave the block at about 51 ms.
- So steps 4–6 (the proxy with the real kernel, full images, crops) were not run in the first pass.
- **They were measured afterwards anyway, at the user's request, despite the step-3 gate** (branch `exp/group-scales-images`, [below](#steps-46-measured-despite-the-step-3-gate)).
  - Against the finalist the per-group configuration wins on every measure: warm 1024² in 18.30 s against 19.18 s (−4.6%), 8-item mean 25.40 dB / 0.914 against 23.37 dB / 0.879, peak VRAM 5,077 against 5,135 MiB, and 29.0 against 40.7 GB read from disk per image.
  - **Go against the finalist**; the speed margin is small (0.9 s).

## Step 0: a ready-made kernel?

- **torchao 0.18** (installed): `torchao/kernel/blockwise_quantization.py` has a block-scaled GEMM, but only for fp8 (`blockwise_fp8_gemm`, `float8_e4m3fn`). The RTX 3060 (sm_86) has no fp8 tensor cores. Its `intmm_triton.py` has one scale per row and column, as `_int_mm`. No int8 kernel with per-token-group scales.
- **vLLM / SGLang** `w8a8_block_int8_matmul`: block-wise int8 with per-token-group scales (Apache-2.0), but part of large frameworks that are not installed. Not depended on, and not vendored: the kernel is about 40 lines in the same pattern (below).
- **DeepGEMM:** fp8 only, sm_90.

## Step 1: the kernel

[zimage_consumer/group_gemm.py](../zimage_consumer/group_gemm.py):
- **`quantize_groups`:** the input rounded to int8 per token and per 128 channels, giving float32 scales of shape (M, K/128). It is plain torch: inductor fuses it with the operation that produces the input, in one kernel (0.42 ms for `w2`'s 4224 × 10240 input, profiled).
- **`w8a8_group_mm`:** a Triton kernel registered with `torch.library.triton_op`, so the compiled block stays one graph.
  - Per K tile (the 128-wide group, or half of it): the int8 `tl.dot` into int32, converted to float32, times that tile's token scales, added to a float32 accumulator.
  - The weight's row scales at the end; the output in bf16.
  - The token scales are transposed to (K/128, M), so that a tile's 128 scales are one contiguous load.
  - Loads have no masks when the tile sizes divide M and N.
  - Autotuned over 7 tile configurations. The key is the next power of two of M, because the eager context refiners change M with every caption. The results are cached on disk (`cache_results=True`), so later processes do not tune again.
- **The weights** are today's all-int8 file's (`models/Z-Image-Turbo-int8`, one scale per row): no new conversion.
- **Run-time switch:**
  - `CompiledBlocks(act_group=128)`, through `make_block_function(..., act_group=128)`, takes this kernel for every int8 Linear. bf16 Linears and the decomposed `w2` of [w2-outliers.md](w2-outliers.md) keep theirs.
  - From the tools: `--act-group 128` in `compiled_probe.py` and `w8a8_quality.py`, or `act_group=128` in a `time` configuration.
  - `convert_int8.py` refuses it: it is not a property of the file.

## Step 2: correctness

On real shapes and inputs with one channel 300 times the others (relative L2):

| M × N × K | kernel vs its float32 arithmetic | kernel vs `fake=w8a8-g128` | kernel vs bf16 | per-token W8A8 vs bf16 |
|---|---:|---:|---:|---:|
| 4224 × 3840 × 3840 | 2.4·10⁻⁵ | 8.4·10⁻⁵ | 0.0225 | 0.114 |
| 4224 × 3840 × 10240 | 3.2·10⁻⁵ | 1.1·10⁻⁴ | 0.0225 | 0.183 |
| 37 × 10240 × 3840 | 4.1·10⁻⁵ | 7.9·10⁻⁵ | 0.0234 | 0.117 |
| 1 × 3840 × 3840 | 0 | 1.3·10⁻⁷ | 0.0244 | 0.128 |

- The differences are at the level of bf16 output rounding.
- Compiled, the fused quantization rounds a few values differently from eager: 1·10⁻³ relative, against an error of 0.022.

Tests, in [tests/test_group_gemm.py](../tests/test_group_gemm.py):
- on the CPU:
  - the quantization;
  - the reference as a sum over groups;
  - the Linear against the simulation;
  - the block function's dispatch;
- skipped without CUDA and Triton: the kernel against the reference at 3 shapes, and the kernel in `torch.compile(fullgraph=True)`. Both pass in the `ao-venv`.

## Step 3: timing (4224 tokens, one process, the anchors alongside)

**One block** (`w8a8_quality.py time`, random weights of the real shapes, median of 30 calls):

| configuration | block | historical, in a real run |
|---|---:|---:|
| all seven int8, per token (anchor) | 42.2 / 42.1 ms | 38 ms |
| finalist: k, v, w2 bf16 (anchor) | 57.7 ms | 54 ms |
| **all seven int8, per token and 128 channels** | **53.3 / 53.6 ms** | — |
| gate | ≤ ~48 ms | |

**Each Linear alone** (median ms):

| Linear (N × K) | bf16 | W8A8 per token: quantization + `_int_mm` | W8A8 per group: quantization + kernel | `_int_mm` alone | group kernel alone |
|---|---:|---:|---:|---:|---:|
| q, k, v, out (3840 × 3840) | 6.08 | 2.35 | 3.41 | 1.50 | 3.01 |
| w1, w3 (10240 × 3840) | 14.45 | 6.53 | 8.71 | 5.61 | 8.14 |
| w2 (3840 × 10240) | 14.63 | 5.90 | 10.19 | 5.05 | 7.83 |

- In the w2 row the standalone quantization of the 10240-wide input is 2.4 ms. In the block it is fused with `silu(w1 h) · w3 h`.

**Why it can't reach 48 ms** (`do_bench`, [kernel-variants.json](evidence/group-scales/kernel-variants.json), best of 13 tile configurations each):

| shape | `_int_mm` (cuBLAS) | Triton int8, no group scales | Triton, group scales |
|---|---:|---:|---:|
| 4224 × 3840 × 3840 | 1.86 | 2.58 | 2.99 |
| 4224 × 10240 × 3840 | 5.88 | 7.83 | 8.14 |
| 4224 × 3840 × 10240 | 5.64 | 7.58 | 8.74 |

- Triton's int8 GEMM alone costs 8.7 ms more per block than cuBLAS's (4 × 0.72 + 2 × 1.95 + 1.94). Even with free scaling the block would be about 51 ms.
- The scaling itself adds 0.3–1.2 ms per Linear.
- The transposed scales and unmasked loads changed the block by less than the noise (53.4 → 53.3–53.9 ms).

## Steps 4–6, measured despite the step-3 gate

Steps 4–6 were not run in the first pass: step 3 failed its gate (≤ ~48 ms). The user asked for them anyway, as a measurement to keep ready, on the branch `exp/group-scales-images`.
- The protocol is the one of [w8a8-quality.md](w8a8-quality.md#full-images).
- The kernel is used with the all-int8 file (`models/Z-Image-Turbo-int8`) and `--act-group 128`.
- Every historical number below is quoted from [evidence/w8a8-quality](evidence/w8a8-quality/), not re-run: the baseline, FP8 and the finalist.

### Step 4: the proxy with the real kernel

| item | simulated (`fake=w8a8-g128`) | real kernel | finalist (historical) | FP8 (historical) |
|---|---:|---:|---:|---:|
| hanfu-512 / neon_sign-512, mean | 0.0376 | 0.0396 (0.0390 / 0.0401) | 0.0541 | 0.0600 |
| cat-1024-s42 | 0.0287 | 0.0297 | 0.0414 | 0.0497 |
| hanfu-1024-s42 | 0.0343 | 0.0341 | 0.0504 | 0.0555 |
| neon_sign-wide-s42 | 0.0378 | 0.0362 | 0.0523 | 0.0605 |

- The real kernel is within 0.002 of the simulation, as asked: at 512² it is 0.002 higher, and on the evaluation items within 0.0016 either way.
- Its likely source is the fused quantization in the compiled graph (1·10⁻³ relative per Linear against eager, step 2).
- It is 28–35% below the finalist on every item.

### Step 5: full images

One process, cold: fresh inductor and Triton caches, so the autotuning is included. The run was the 4 evaluation items, the 4 extra seeds, then 3 warm `hanfu-1024-s42`, at 5.5 GiB VRAM and 8 GiB RAM (`--block-ms 53` for the planner). Evidence: [full/run.json](evidence/group-scales/full/run.json), [summary-images.json](evidence/group-scales/summary-images.json).

| | baseline (historical) | all int8, per token (historical) | finalist (historical) | **per-group scales** |
|---|---:|---:|---:|---:|
| Warm hanfu-1024 | 29.27, 29.26, 29.84 s | 16.02, 15.18, 14.79 s | 19.41, 19.10, 19.18 s | **18.18, 18.30, 18.33 s** |
| **Warm median** | 29.27 s | 15.18 s | 19.18 s | **18.30 s** (−37% vs baseline, −4.6% vs finalist) |
| First image (cold) | — | 48.35 s | 45.27 s | 66.97 s (with the Triton autotuning) |
| Compiles (whole run) | — | 6, 44.0 s | 6, 49.5 s | 6, 92.5 s |
| Compiles after warm-up (same token count) | — | 0 | 0 | **0** |
| Block measured in the run (4224 tokens) | — | 31–39 ms | 53–54 ms | 48–52 ms |
| Resident blocks | — | 16 | 11 | 16 |
| Disk read per warm image | 51.2 GB | 29.0 GB | 40.7 GB | **29.0 GB** |
| Peak VRAM | — | 5,155 MiB | 5,135 MiB | **5,077 MiB** |

- The 6 compiles are one graph per token count (4224, 4128, 4096, 4032, 1152, 1024), as for the finalist. None came after the first image of a token count.
- The second to fourth items compiled because their token counts were new.
- The cold first image is 22 s slower than the finalist's. It is the Triton autotuning, about 10 s per new GEMM shape and M bucket (compile time 92.5 against 49.5 s). The Triton cache keeps it for later processes.

**Quality against the exact images** (PSNR dB / SSIM; FP8 and the finalist's second compile over the same 8 items, historical):

| item | FP8 | finalist | **per-group scales** |
|---|---:|---:|---:|
| cat-1024-s42 | 31.06 / 0.966 | 25.50 / 0.911 | 29.43 / 0.951 |
| hanfu-1024-s42 | 25.15 / 0.922 | 24.35 / 0.909 | **27.92 / 0.949** |
| hanfu-512-s42 | 24.68 / 0.914 | 25.59 / 0.926 | **26.32 / 0.932** |
| neon_sign-wide-s42 | 21.78 / 0.769 | 22.82 / 0.843 | **25.20 / 0.875** |
| cat-1024-s7 | 25.52 / 0.920 | 23.65 / 0.891 | 24.37 / 0.901 |
| hanfu-1024-s7 | 21.59 / 0.876 | 23.51 / 0.919 | **23.76 / 0.929** |
| hanfu-1024-s1234 | 19.67 / 0.854 | 18.95 / 0.832 | **22.28 / 0.926** |
| neon_sign-wide-s7 | 20.18 / 0.739 | 22.58 / 0.803 | **23.94 / 0.845** |
| **mean** | 23.70 / 0.870 | 23.37 / 0.879 | **25.40 / 0.914** |

- Better than the finalist on all 8 items, in PSNR and in SSIM.
- Better than FP8 on 6 of 8: not on the two cats.
- The mean is 1.7 dB and 0.044 SSIM over FP8. One image moves by up to ±2 dB between two compiles, but the mean moves much less: the finalist's two compiles differed by 0.3 dB on the mean of their 4 shared items, and by up to 1.7 dB on one item.

### Step 6: crops

[crops-exact-fp8-finalist-group128.png](evidence/group-scales/crops-exact-fp8-finalist-group128.png): exact, FP8, the finalist (first compile) and per-group scales, at full resolution, on the same crops as [w8a8-quality.md](w8a8-quality.md).

### Against the finalist's gate

| gate | per-group scales | result |
|---|---|---|
| proxy ≤ 0.0541 at 512², ≤ the finalist on the evaluation items | 0.0396; 0.030 / 0.034 / 0.036 against 0.041 / 0.050 / 0.052 | pass |
| 8-item PSNR / SSIM ≥ FP8 (23.70 / 0.870) within noise | 25.40 / 0.914 | pass |
| warm 1024² clearly under 19.18 s | 18.30 s (18.18–18.33), −0.88 s | pass, by a small margin |
| ≤ 5.5 GiB | 5,077 MiB | pass |
| 0 recompiles after warm-up | 0 | pass |
| (step 3) block ≤ ~48 ms at 4224 tokens | 53.3–53.6 ms synthetic, 48–52 ms in the run | fail |

## Gate

| gate | per-group W8A8, all seven Linears | result |
|---|---|---|
| block clearly faster than the finalist, ≤ ~48 ms | 53.3–53.6 ms (finalist 57.7, same run) | **fail** |
| proxy ≤ 0.0541, ≤ the finalist on the eval items | 0.0376; 0.029 / 0.034 / 0.038 (simulated, [w2-outliers.md](w2-outliers.md)) | pass in simulation; real kernel measured later (above) |
| 8-item PSNR / SSIM ≥ FP8, warm 1024² < 19.18 s, ≤ 5.5 GiB, 0 recompiles | not run in the first pass | measured later: all pass (above) |

## Verdict

- **First pass, no-go as specified:** a Triton int8 GEMM on sm_86 cannot keep the block near `_int_mm`'s 38–42 ms. Per-group scales cost about 11 ms per block over per-token W8A8.
- **Measured anyway (steps 4–6): go against the finalist.** It passes every gate of the finalist's own comparison except step 3's block target:
  - quality clearly better: 25.40 dB / 0.914 against 23.37 / 0.879, better on all 8 items, and above FP8's 23.70 / 0.870;
  - a little faster: 18.30 against 19.18 s;
  - less disk read (29.0 against 40.7 GB per image) and slightly less VRAM;
  - no conversion beyond today's all-int8 file.
  - The cost: a cold first image 22 s slower (the autotuning, once per machine), and a Triton kernel to keep.
- **What the numbers still say.** Against the finalist, the per-group configuration is the better trade on both axes measured: its block is 4.3 ms (7.5%) faster, and its simulated proxy is 30% lower (0.0376 against 0.0541). The estimate from the block alone: 30 blocks × 4.3 ms × 8 steps ≈ 1 s per 1024² image, so about 18.2 s warm against 19.2 s, at better quality. That is not clearly under 19.18 s; only a full-image run would show it. The full-image run later measured 18.30 s (steps 4–6 above).
- **What could change the answer:**
  - an int8 GEMM nearer to cuBLAS on Ampere (CUTLASS with a per-group epilogue: a C++/CUDA build, not available here);
  - a newer Triton whose int8 path on sm_86 is faster.
  - The kernel and its switch are in place; the steps 4–6 protocol would apply as is.

## Files

- Code:
  - [zimage_consumer/group_gemm.py](../zimage_consumer/group_gemm.py): new.
  - [zimage_consumer/compiled.py](../zimage_consumer/compiled.py): `make_block_function(act_group=)`, `CompiledBlocks(act_group=)`, the `act_group=` policy key, and `act_group` in `report()`.
  - [tools/compiled_probe.py](../tools/compiled_probe.py): `--act-group`.
  - [tools/w8a8_quality.py](../tools/w8a8_quality.py): `--act-group`, `act_group=` in `time`, and `time --per-linear`.
  - [tools/convert_int8.py](../tools/convert_int8.py): refuses `act_group=`.
  - [tests/test_group_gemm.py](../tests/test_group_gemm.py): new, 6 tests (2 need CUDA and Triton).
- No shared core file changed: `runtime.py`, `streaming.py`, `budget.py`, `engine.py` and `weights.py` are as in `experimental`. Exact mode is untouched: `act_group` defaults to 0.
- Models: none converted. The kernel uses `models/Z-Image-Turbo-int8` as it is.

## Limits

- Synthetic block timing (random weights, no streaming). The anchors in the same process run 7–11% above their historical in-run times, so the comparison is between rows of one run.
- The GPU ran at 59–73 °C during the timing run, with clocks varying from 1.07 to 1.97 GHz within it.
- One Triton version (triton-windows 3.9.0.post30).
- The quality numbers are the float32 simulation's. The kernel matches it to 1·10⁻⁴ per Linear, but its proxy over whole runs was not measured.
