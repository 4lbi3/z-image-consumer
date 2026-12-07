# W8A8 with per-group activation scales: a Triton kernel

December 7, 2026, the laptop (RTX 3060 Laptop 6 GB, sm_86, torch 2.15.0+cu132, triton-windows 3.9.0.post30, the `ao-venv` of [compiled.md](compiled.md)). A follow-up of [w2-outliers.md](w2-outliers.md) on the branch `exp/group-scales`: a prototype, not wired into the engine, the planner or the UI. Evidence in [evidence/group-scales](evidence/group-scales/).

**The question.** [w2-outliers.md](w2-outliers.md) found that the W8A8 error comes from the activations' per-token scales. With one scale per token and per 128 input channels, all seven Linears int8 simulate at a proxy of 0.0376, against 0.0541 for the finalist (`w2`, `k`, `v` in bf16) and 0.0600 for FP8. Can a real kernel run that fast enough: a block near 38–42 ms at 4224 tokens, and at most about 48 ms, against 54–58 ms for the finalist?

**The answer: no-go at step 3.**
- **The kernel is correct.** It matches its float32 arithmetic to 2–4·10⁻⁵ and the simulation to 1·10⁻⁴, and it runs inside the compiled block as one graph.
- **The block takes 53.3–53.6 ms,** against 57.7 ms for the finalist and 42.1 ms for all-int8, measured in the same process. That is 7.5% faster than the finalist, not the ≤ 48 ms the plan asked for.
- **Triton on this GPU is the limit, not the scales.** A plain Triton int8 GEMM, with no group scales at all, is already 1.35–1.4× slower than cuBLAS's `_int_mm` at these shapes. Even a free scaling would leave the block at about 51 ms.
- So steps 4–6 (the proxy with the real kernel, full images, crops) were not run.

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

## Steps 4–6

Not run: step 3 failed its gate (≤ ~48 ms). The baseline, FP8 and the old configurations were not re-run.

## Gate

| gate | per-group W8A8, all seven Linears | result |
|---|---|---|
| block clearly faster than the finalist, ≤ ~48 ms | 53.3–53.6 ms (finalist 57.7, same run) | **fail** |
| proxy ≤ 0.0541, ≤ the finalist on the eval items | 0.0376; 0.029 / 0.034 / 0.038 (simulated, [w2-outliers.md](w2-outliers.md)) | pass in simulation, real kernel not run |
| 8-item PSNR / SSIM ≥ FP8, warm 1024² < 19.18 s, ≤ 5.5 GiB, 0 recompiles | not run | — |

## Verdict

- **No-go as specified:** a Triton int8 GEMM on sm_86 cannot keep the block near `_int_mm`'s 38–42 ms. Per-group scales cost about 11 ms per block over per-token W8A8.
- **What the numbers still say.** Against the finalist, the per-group configuration is the better trade on both axes measured: its block is 4.3 ms (7.5%) faster, and its simulated proxy is 30% lower (0.0376 against 0.0541). The estimate from the block alone: 30 blocks × 4.3 ms × 8 steps ≈ 1 s per 1024² image, so about 18.2 s warm against 19.2 s, at better quality. That is not clearly under 19.18 s; only a full-image run would show it.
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
