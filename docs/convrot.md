# ConvRot: W8A8 with a regular Hadamard rotation

> Wired in 0.2.0: see [performance.md](performance.md#profiles). The engine runs Comfy-Org's ConvRot file, imported with `tools/import_comfy_int8.py`, once Triton is checked ([models.md](models.md#triton)). The study below is kept as it was written.

December 7, 2026, the laptop (RTX 3060 Laptop 6 GB, sm_86, torch 2.15.0+cu132, triton-windows 3.9.0.post30, the `ao-venv` of [compiled.md](compiled.md)). A follow-up of [group-scales.md](group-scales.md) on the branch `exp/convrot`: a prototype, not wired into the engine, the planner or the UI. Evidence in [evidence/convrot](evidence/convrot/).

**The question.** [w2-outliers.md](w2-outliers.md) found that the W8A8 error comes from the per-token activation scales. Group scales fixed it but need a slower Triton GEMM ([group-scales.md](group-scales.md): 53 ms per block, warm 1024² in 18.30 s). ConvRot (arXiv 2512.03673) keeps per-token and per-row scales, and with them cuBLAS's fast `_int_mm`. It rotates each Linear's input, and the weight's columns the same way, with a block-diagonal "regular" Hadamard matrix: H256 = (1/16)·H4^⊗4, from the 4×4 matrix with rows (1,1,1,−1), (1,1,−1,1), (1,−1,1,1), (−1,1,1,1).
- Since (x·H)(W·H)ᵀ = x·Wᵀ, the product does not change; only what is rounded to int8 does.
- An outlier channel is spread over the 256 channels of its group.
- Unlike Sylvester's Hadamard, every row of H has the same sum, so a token's common offset does not pile up in one channel.

**The answer: go.** ConvRot over 256 channels on all seven Linears is the best W8A8 measured here, on every axis:
- **Warm 1024²:** 15.92 s with our own rotation, against 18.30 s for group scales, 19.18 s for the finalist and 29.27 s for the baseline. That is 0.7 s from per-token all-int8's 15.18 s.
- **Quality:** the 8-item mean is 26.69 dB / 0.930 against exact, against 25.40 / 0.914 for group scales, 23.70 / 0.870 for FP8 and 23.37 / 0.879 for the finalist.
- **Memory and compiles:** peak 5,157 MiB, 0 recompiles after warm-up.
- **The file:** the converted file is the all-int8 file's size (6.3 GB).
- **comfy-kitchen's fused Linear** (optional, Apache-2.0) takes it to 15.40 s at the same quality. That is 0.5 s more, for a 70 MB alpha dependency.

## Step 1: simulation (`fake=w8a8-r256`)

In the float32 `fake=` framework of [w2-outliers.md](w2-outliers.md), `-rN` rotates both sides per N channels (`compiled.rotate_groups`, `hadamard_regular`). The weights are then quantized per row and the activations per token. Proxy: the teacher-forced velocity error, mean of `hanfu-512-s42` and `neon_sign-512-s42`.

| configuration (all seven Linears int8) | proxy |
|---|---:|
| per token (historical) | 0.0964 |
| finalist: k, v, w2 bf16 (historical) | 0.0541 |
| FP8 transformer (historical) | 0.0600 |
| per token and 128 channels, simulated (historical) | 0.0376 |
| per token and 128 channels, real kernel (historical) | 0.0396 |
| **rotated per 256, per token** | **0.0320** (0.0315 / 0.0326) |
| rotated per 256, per token and 128 channels (curiosity) | 0.0293 (0.0305 / 0.0281) |
| rotated per 1024 | not applicable: K = 3840 is not a multiple of 1024 (only `w2`'s 10240 is) |

Rotation alone does better than group scales alone.

## Step 2: the real path

- **Conversion:** `convert_int8.py --rotate 256` rotates each int8 weight's columns per 256 (W·H, in float32) and then quantizes per row. The marker records `"rotate": 256` in its policy.
  - `models/Z-Image-Turbo-int8-rot256`: 238 Linears, 6.30 GB, 75 s.
  - Weight round-trip error: mean 0.0089, max 0.0121.
  - It refuses `--alpha` and `--outliers` together with `--rotate`.
- **Run time:** `CompiledBlocks(rotate=256)` (from the file's marker, in `compiled_probe.py`) rotates the input of every int8 Linear in the compiled block function before the usual per-token quantization and `_int_mm`.
  - **Once per input:** q, k, v share their input and so do w1 and w3, so a block rotates 4 inputs: qkv, out, w1/w3 and w2.
  - **The matrix:** a bf16 batched matmul, `x.unflatten(-1, (-1, 256)) @ H256`, with H256 built inside the graph from `arange` (`_hadamard_traced`) so that no tensor is captured.
- **Block timing**, at 4224 tokens with random weights of the real shapes. Each run had its anchors in the same process:

| configuration | run 1 | run 2 | run 3 |
|---|---:|---:|---:|
| all seven int8, per token (anchor) | 41.9 / 42.3 | 41.6 / 42.3 | 41.0 / 41.5 |
| finalist (anchor) | 57.2 | 57.5 | 56.6 |
| group-128 (anchor) | 53.1 | 53.0 | 52.5 |
| ConvRot, each Linear rotating its own input (7 rotations) | 47.0 / 47.3 | | |
| **ConvRot, one rotation per shared input (4)** | | **45.4 / 45.8** | **45.1 / 45.0** |
| ConvRot with comfy-kitchen's fused Linear | | | **42.4 / 42.7** |

- The 4 rotations cost about 3.5 ms per block.
- The gate was clearly faster than group-128 (≤ ~48 ms): 45 ms, pass.

## Step 3: comfy-kitchen

- **Package:** `comfy-kitchen` 0.2.42 (Comfy-Org, Apache-2.0, [github.com/Comfy-Org/comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen)). The cp312-abi3 Windows wheel is 70 MB, installed with `uv pip install --no-deps` into the `ao-venv` only. It declares no requirement (its `cublas` extra was not installed) and changed nothing else in the environment.
- **It runs on CUDA, with no fallback:** `list_backends()` shows `cuda` available. `int8_linear` dispatches to `comfy_kitchen.backends.cuda.int8_linear`. Its Hadamard matrix is ours bit for bit (`torch.equal`), and it accepts our per-row scales.
- **Its `int8_linear(convrot=True)`** rotates, quantizes and multiplies in fused kernels. Its error against bf16 is ours within 0.0003; it differs from ours by 0.6–0.8% relative, different rounding.
- **One Linear alone** ([kitchen-linear.json](evidence/convrot/kitchen-linear.json), median ms):

| Linear (N × K) | ours (rotate + quantize + `_int_mm`, compiled) | comfy-kitchen | `_int_mm` alone |
|---|---:|---:|---:|
| q, k, v, out (3840 × 3840) | 2.76 | 2.21 | 1.63 |
| w1, w3 (10240 × 3840) | 6.68 | 5.77 | 5.31 |
| w2 (3840 × 10240) | 6.69 | 5.74 | 4.18 |

- **In the block:** [zimage_consumer/kitchen.py](../zimage_consumer/kitchen.py) wraps it as a `torch.library.custom_op` (`zimage::kitchen_int8_linear`), so the compiled block stays one graph. Switches: `make_block_function(kitchen=True)`, `--kitchen` in the tools.
  - It is 2.6 ms faster per block than our rotation (42.4–42.7 against 45.0 ms), within 1.3 ms of plain per-token W8A8.
  - It is not imported unless asked for.
- **Attribution:** it is used, not redistributed. If it were vendored or shipped, its LICENSE and NOTICE would go with it.

## Step 4: the real path's proxy and full images

**Proxy**, with the converted file through the streaming runtime:

| item | ConvRot, ours | ConvRot, comfy-kitchen | group-128 (historical) | finalist (historical) | FP8 (historical) |
|---|---:|---:|---:|---:|---:|
| 512² (hanfu / neon), mean | 0.0328 | 0.0323 | 0.0396 | 0.0541 | 0.0600 |
| cat-1024-s42 | 0.0232 | 0.0242 | 0.0297 | 0.0414 | 0.0497 |
| hanfu-1024-s42 | 0.0323 | 0.0305 | 0.0341 | 0.0504 | 0.0555 |
| neon_sign-wide-s42 | 0.0319 | 0.0327 | 0.0362 | 0.0523 | 0.0605 |

The real path is within 0.001 of its simulation at 512² (0.0328 against 0.0320).

**Full images.** Protocol of [w8a8-quality.md](w8a8-quality.md#full-images):
- one cold process per variant, with fresh inductor and Triton caches;
- the 4 evaluation items, the 4 extra seeds, then 3 warm `hanfu-1024-s42`;
- 5.5 GiB VRAM, 8 GiB RAM.

Evidence: [full/](evidence/convrot/full/), [summary-images.json](evidence/convrot/summary-images.json).

| | baseline (hist.) | all int8, per token (hist.) | finalist (hist.) | group-128 (hist.) | **ConvRot, ours** | **ConvRot, comfy-kitchen** |
|---|---:|---:|---:|---:|---:|---:|
| Warm hanfu-1024 | 29.27, 29.26, 29.84 s | 16.02, 15.18, 14.79 s | 19.41, 19.10, 19.18 s | 18.18, 18.30, 18.33 s | 15.92, 15.88, 16.01 s | 15.31, 15.40, 15.69 s |
| **Warm median** | 29.27 s | 15.18 s | 19.18 s | 18.30 s | **15.92 s** | **15.40 s** |
| First image (cold) | — | 48.35 s | 45.27 s | 66.97 s | 47.43 s | 38.68 s |
| Compiles (whole run) | — | 6, 44.0 s | 6, 49.5 s | 6, 92.5 s | 6, 60.2 s | 6, 44.1 s |
| Compiles after warm-up | — | 0 | 0 | 0 | **0** | **0** |
| Block measured in the run (4224 tokens) | — | 31–39 ms | 53–54 ms | 48–52 ms | 40–44 ms | 32–43 ms |
| Resident blocks | — | 16 | 11 | 16 | 16 | 16 |
| Disk read per warm image | 51.2 GB | 29.0 GB | 40.7 GB | 29.0 GB | 29.0 GB | 29.0 GB |
| Peak VRAM | — | 5,155 MiB | 5,135 MiB | 5,077 MiB | **5,157 MiB** | **5,095 MiB** |

- The warm 1024² image is 2.4 s (13%) faster than group-128's and 3.3 s (17%) faster than the finalist's.
- The 6 compiles are one graph per token count. Items 5–8 (the extra seeds, with token counts already seen) compiled nothing.

**Quality against the exact images** (PSNR dB / SSIM; FP8, the finalist's second compile and group-128 historical, over the same 8 items):

| item | FP8 | finalist | group-128 | **ConvRot, ours** | **ConvRot, comfy-kitchen** |
|---|---:|---:|---:|---:|---:|
| cat-1024-s42 | 31.06 / 0.966 | 25.50 / 0.911 | 29.43 / 0.951 | 33.84 / 0.979 | 36.41 / 0.987 |
| hanfu-1024-s42 | 25.15 / 0.922 | 24.35 / 0.909 | 27.92 / 0.949 | 25.04 / 0.922 | 26.06 / 0.930 |
| hanfu-512-s42 | 24.68 / 0.914 | 25.59 / 0.926 | 26.32 / 0.932 | 24.56 / 0.919 | 25.52 / 0.932 |
| neon_sign-wide-s42 | 21.78 / 0.769 | 22.82 / 0.843 | 25.20 / 0.875 | 26.13 / 0.906 | 25.50 / 0.891 |
| cat-1024-s7 | 25.52 / 0.920 | 23.65 / 0.891 | 24.37 / 0.901 | 32.18 / 0.970 | 33.52 / 0.976 |
| hanfu-1024-s7 | 21.59 / 0.876 | 23.51 / 0.919 | 23.76 / 0.929 | 24.06 / 0.921 | 23.66 / 0.912 |
| hanfu-1024-s1234 | 19.67 / 0.854 | 18.95 / 0.832 | 22.28 / 0.926 | 20.65 / 0.908 | 22.63 / 0.916 |
| neon_sign-wide-s7 | 20.18 / 0.739 | 22.58 / 0.803 | 23.94 / 0.845 | 27.09 / 0.912 | 25.45 / 0.883 |
| **mean** | 23.70 / 0.870 | 23.37 / 0.879 | 25.40 / 0.914 | **26.69 / 0.930** | **27.34 / 0.929** |

- One image moves by up to ±2 dB between two compiles of the same file, so the per-item order between ConvRot and group-128 is not settled: ours wins 5 of the 8 items in PSNR.
- The means are settled against the finalist and FP8 (+3.0 to +4.0 dB), and favour ConvRot over group-128 by 1.3–1.9 dB.
- The cats, which every earlier W8A8 variant lost against FP8, are now its best items (32–36 dB).
- Ours and comfy-kitchen's differ by 0.65 dB on the mean, within that noise.

**Crops:** [crops-exact-fp8-group128-convrot.png](evidence/convrot/crops-exact-fp8-group128-convrot.png). It shows exact, FP8, group-128 and ConvRot (ours) at full resolution, on the crops of [w8a8-quality.md](w8a8-quality.md).

## Step 5: Comfy-Org's own conversion

**Verdict: usable with an adapter.** Comfy-Org's file uses the same scheme as ours, in a different layout. [tools/import_comfy_int8.py](../tools/import_comfy_int8.py) rewrites it in our layout in 10.5 s, and the runtime then loads it unchanged. On the same GPU its proxy equals ours within noise. Our own ConvRot transformer therefore does not need to be published.

All of this ran on the VAST box (RTX 3060 12 GB, emulating the laptop's 5.5 GiB budget with the laptop's machine profile). The user approved downloading this one file, which was the only download.

**The file:**
- Hugging Face `Comfy-Org/Z-Image-Turbo`, `split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors`.
- 6,201,001,296 bytes, Apache-2.0. Its SHA-256 (`be517ebd…358635`) matches the hub's LFS id.

### Header

The header was read with two HTTP range requests before downloading. Summary: [header-summary.json](evidence/convrot/comfy/header-summary.json).

- One file, 857 tensors, no `__metadata__`.
- **int8:** 202 tensors.
  - In every block (`layers`, `noise_refiner`, `context_refiner`): the fused `attention.qkv`, `attention.out` and `feed_forward.w1`/`w2`/`w3`.
  - The adaLN Linear of the 32 modulated blocks, which we keep in bf16.
  - Each one has a float32 `weight_scale` of shape (N, 1), one scale per output row.
  - Each one has a `comfy_quant` byte tensor: `{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}`. Despite the name, the scale is per row.
- **float32:** everything else (norms, biases, embedders, final layer, pad tokens), 251 tensors.
- **Names:** ComfyUI's. The mapping to ours:
  - `attention.qkv` holds q, k and v stacked by rows;
  - `attention.out` is our `to_out.0`;
  - `q_norm`/`k_norm` are our `norm_q`/`norm_k`;
  - `final_layer` and `x_embedder` are our `all_final_layer.2-1` and `all_x_embedder.2-1`.

### Tensor by tensor

The comparison is against our `convert_int8.py --rotate 256`, converted on the VAST from the same original (69 s), and against the original bf16. Full results: [compare.json](evidence/convrot/comfy/compare.json).

| | result |
|---|---|
| Rotation | **ours**: the regular Hadamard H256 of `hadamard_regular`, applied as W·H per run of 256 input channels (block-diagonal over K). Rotating Comfy's dequantized weights back with it gives 0.87% relative error to the original, the int8 error. With Sylvester's H256 the error is 141%; with no rotation, 137%. H is symmetric, so W·H and W·Hᵀ are the same. |
| Scales | Comfy's own, at or below amax / 127: 0.92–1.00 × amax / 127 on the three Linears inspected (`attention.out` and `w2` of block 10, the adaLN of block 0), where 0.02–0.18% of the values clip. Ours are amax / 127. Up to 4.5% apart over all Linears. |
| int8 values | 54% equal on average (30% at worst), 92% within ±1, at most 11 apart: they follow from the different scales. q = round(W·H / s) with Comfy's own s reproduces 99.9% or more of its values on those three. |
| Weight error | Comfy's is a little lower: 0.874% mean relative error (dequantized, rotated back), against 0.889% for ours. |
| Everything else | All 251 float32 tensors are bf16 values, **bit for bit the original** once cast back. |
| adaLN (32 Linears) | int8 with the same rotation, 0.69% relative error. The adapter dequantizes them and rotates them back to bf16, so here Comfy's file is not the original. |

**Classification:** same scheme, different layout (adapter).

**After the import:**
- the keys, shards, shapes, dtypes and total bytes (6,299,009,152) are those of our conversion;
- the tensors that differ are only the int8 weights, their scales and the adaLN weights.

### The adapter

[tools/import_comfy_int8.py](../tools/import_comfy_int8.py) `COMFY_FILE SNAPSHOT OUTPUT` writes a W8A8 directory, exactly as `convert_int8.py` does:
- it splits qkv by rows;
- it stores the (N, 1) scales as (N,);
- it renames the keys;
- it casts the float32 tensors to bf16, checked to be exact;
- it dequantizes the adaLN and rotates it back;
- it follows the snapshot index's shards;
- it writes the `CONVERSION_INT8.json` marker with policy `rotate=256` and the SHA-256 of every tensor.

It refuses any `comfy_quant` that is not `int8_tensorwise` with `convrot` and a group size of 256.

The snapshot is read only for `transformer/config.json` and the shard index, not for weights, so the original transformer is not needed. On the VAST it took 10.5 s, with a peak RSS of 6.8 GB (one shard in memory), and needs the output's 6.3 GB next to the 6.2 GB download.

**Why a converter rather than a loader option:** the runtime streams each tensor as a byte range of a file. The row split and the scale reshape would fit that, but the float32-to-bf16 cast and the int8 adaLN would not: they would need a transform in the streaming path (`weights.py`/`engine.py`). A one-time import changes no runtime code, and exact mode is untouched.

Tests: [tests/test_import_comfy.py](../tests/test_import_comfy.py), on a synthetic one-block Comfy file. They check:
- names, shards and the marker;
- the qkv split and the scale shape;
- the bf16 tensors bit for bit;
- the adaLN within the int8 error;
- the rotated int8 product equals the original product;
- the refusal of a non-ConvRot `comfy_quant`.

### Proxy

Teacher-forced velocity error of the real path (`sweep --runtime compiled-w8a8`), on the VAST. The references were made on the VAST too; same process settings, one after the other. Results: [proxy-vast.jsonl](evidence/convrot/comfy/proxy-vast.jsonl).

| weights | hanfu-512-s42 | neon_sign-512-s42 | mean |
|---|---:|---:|---:|
| ours, `convert_int8.py --rotate 256` | 0.0324 | 0.0295 | 0.0310 |
| Comfy-Org's, imported | 0.0299 | 0.0308 | 0.0304 |

- The means differ by 0.0006, under the 0.002 that would have called for full images, and in neither file's favour across the two items.
- **Laptop context**, not comparable across GPUs: ours was 0.0353 / 0.0303 on these items. comfy-kitchen running the same weights gave 0.0323 / 0.0323. Kernels alone thus move these items by ±0.003, more than the gap here.
- Full images: not run.

### Disk on the VAST

- `/workspace/zic-convrot-comfy/comfy/z_image_turbo_int8_convrot.safetensors`: 6.2 GB, kept for the manager's decision.
- The two 5.9 GiB directories made for the comparison (our rot256 and the import) were deleted after the runs; each can be remade in 69 s and 10.5 s.

## Gate for ConvRot over group-128

| gate | ConvRot, ours | ConvRot, comfy-kitchen | result |
|---|---|---|---|
| 8-item mean within noise of group-128 (≥ ~24.9 dB) and above FP8 (23.70 / 0.870) | 26.69 / 0.930 | 27.34 / 0.929 | pass |
| warm 1024² clearly under 18.30 s | 15.92 s | 15.40 s | pass |
| ≤ 5.5 GiB | 5,157 MiB | 5,095 MiB | pass |
| 0 recompiles after warm-up | 0 | 0 | pass |

## Verdict

- **Go: ConvRot (rotation per 256 channels, all seven Linears int8, per-token and per-row scales) replaces group-128 and the finalist as the W8A8 candidate.**
  - Warm 1024² in 15.9 s, against 29.3 s for today's performance pick (−46%).
  - Closer to exact than FP8 by 3 dB on the mean of 8 items.
  - Within 5.5 GiB, the file at the all-int8 size, no new kernel: the rotation is a batched bf16 matmul in the compiled graph.
- **comfy-kitchen: optional, not needed.** Its fused Linear is 0.5 s per image faster (3%) at the same quality, but it is a 70 MB alpha-stage binary dependency. The default stays our own path; `--kitchen` remains for whoever installs it.
- **Comfy-Org's file is usable with an adapter** (step 5): imported with `tools/import_comfy_int8.py`, it equals ours on the proxy within noise, so it can be the download source of the ConvRot transformer.
- **Group scales** ([group-scales.md](group-scales.md)) are no longer needed for W8A8. Their Triton kernel stays in the code, unused by this candidate.
- **Not done:**
  - wiring into the engine and the planner (one more transformer kind: 185 MB per block, about 45 ms per block at 4224 tokens);
  - a faster rotation (a fused Walsh–Hadamard kernel could recover most of the 3.5 ms per block).

## Files and disk

- Code:
  - [zimage_consumer/compiled.py](../zimage_consumer/compiled.py):
    - `hadamard_regular`, `rotate_groups`, `_hadamard_traced`, `rotate_input`, `parse_fake` and the `-rN` fake option;
    - `make_block_function(rotate=, kitchen=)`, with one rotation per shared input;
    - `CompiledBlocks(rotate=, kitchen=)`;
    - the `rotate=` and `kitchen=` policy keys, and `rotate` and `kitchen` in `report()`.
  - [zimage_consumer/kitchen.py](../zimage_consumer/kitchen.py): new, the optional comfy-kitchen op.
  - [tools/convert_int8.py](../tools/convert_int8.py): `--rotate N`.
  - [tools/compiled_probe.py](../tools/compiled_probe.py): the rotation from the file's marker, and `--kitchen`.
  - [tools/w8a8_quality.py](../tools/w8a8_quality.py): `rotate=` and `kitchen=` in `time`, and `--kitchen`.
  - [tools/import_comfy_int8.py](../tools/import_comfy_int8.py): new (step 5), Comfy-Org's file in our layout.
  - [tests/test_import_comfy.py](../tests/test_import_comfy.py): new, 2 tests of the import.
  - [tests/test_convrot.py](../tests/test_convrot.py): new, 7 tests:
    - H256 orthonormal, regular and symmetric;
    - rotated-then-unrotated is the product, in float64 and in bf16;
    - the outlier spread;
    - the fake specs;
    - the block function's 4 rotations;
    - the converter;
    - comfy-kitchen against our path, skipped without it.
- No shared core file changed: `runtime.py`, `streaming.py`, `budget.py`, `engine.py` and `weights.py` are as in `experimental`. Exact mode is untouched: `rotate` defaults to 0.
- **Environment:** `comfy-kitchen` 0.2.42 in the `ao-venv` only; `pyproject.toml` and `uv.lock` unchanged.
- **Models:** new, `models/Z-Image-Turbo-int8-rot256` (6.3 GB), kept as the candidate. Also present, from earlier tasks: `Z-Image-Turbo-int8` (6.3 GB) and `Z-Image-Turbo-int8-keep-w2-k-v` (8.6 GB). The latter is superseded and can go.

## Limits

- One laptop. The GPU ran at 58–82 °C and 1.17–1.96 GHz, its clock moving within runs; the anchors ran in the same processes as the candidates.
- 8 items over 3 prompts. One compile per variant for the full images: a second compile would move single items by up to ±2 dB.
- The proxy items are the ones the earlier finalist was chosen on. The rotation has no calibration, so it was not fitted to them.
