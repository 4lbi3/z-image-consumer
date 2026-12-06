# INT8 compute (W8A8) on the laptop: one block

December 6, 2026, the laptop (RTX 3060 Laptop 6 GB, Ampere sm_86, torch 2.15.0+cu132, CUDA 13.2). A micro-test outside the engine: [tools/int8_probe.py](../tools/int8_probe.py), evidence in [evidence/int8](evidence/int8/).

**The question.** Ampere has no FP8 compute. The FP8 profile only stores weights as e4m3: at every use it dequantizes them into a bf16 work buffer, then computes in bf16. At 1024² a step is compute-bound: a block takes 0.094 s to compute and 0.068 s to copy from RAM, per the profile. On paper, GeForce Ampere's INT8 tensor cores run four times bf16's rate. If an INT8 W8A8 block took at most half the time of a bf16 block, INT8 could replace FP8 in performance mode on Ampere and Turing.

## Method

- **The block.** `layers.15` from the bf16 snapshot, built as diffusers' `ZImageTransformerBlock`. The weights are read from the files and never written.
- **Real inputs.** The runtime generated one real image, the corpus prompt "hanfu" with seed 42. Its 128 caption tokens give 4224 tokens at 1024² and 1152 at 512². The probe recorded the block's inputs and output at steps 0, 3 and 7, then stopped before the decode ([captures.txt](evidence/int8/captures.txt)).
  - On every captured input, the probe's bf16 block gives the runtime's output bit for bit.
- **Paths.** Each runs in plain eager PyTorch: no `torch.compile`, and torchao is not installed.
  - **a, bf16:** the block as the runtime runs it.
  - **b, FP8 as today:**
    - the e4m3 weights of the FP8 snapshot, one bf16 scale per row;
    - `q.to(bf16) * scale` into a bf16 work buffer at every use, as `Unit.bind` does;
    - then the bf16 block.
  - **c, INT8 W8A8, on all 8 Linears:**
    - the weights are int8 with one scale per output row;
    - the activations are int8 with one scale per token, computed at run time: amax, divide, round, clamp;
    - `torch._int_mm` multiplies them (int32 result), the result is multiplied by both scales, cast to bf16 and the bias added;
    - attention (SDPA), norms, RoPE and the elementwise operations stay bf16;
    - the adaLN Linear has a single input row, but `_int_mm` needs more than 16, so that row is padded to 32;
    - all other shapes meet `_int_mm`'s rules unpadded.
  - **c′, INT8 lean:** c's arithmetic, with the same output bits on every captured input, in fewer passes over memory:
    - q, k and v share one quantized input, and so do w1 and w3;
    - the quantize skips the clamp, which can never act;
    - the rescale converts and scales in one operation.
- **Timing.**
  - CUDA events, after 5 warmup runs.
  - Each path ran 3 rounds of 10 runs, the paths alternating by round so that clock drift falls on all of them.
  - Each figure is the median of the 30 runs, timed on step 3's inputs.
  - Two full runs, [bench-4.json](evidence/int8/bench-4.json) and [bench-5.json](evidence/int8/bench-5.json), agree within 1%; the tables show bench-4.
- **The GPU.** Under load it ran at 1.2–1.3 GHz and 84–85 W, 70–75 °C. It was idle before each run at 52–59 °C.

## Block times

| Tokens | a bf16 | b FP8 | c INT8 | c′ INT8 lean | c/a | c′/a |
|---:|---:|---:|---:|---:|---:|---:|
| 4224 (1024²) | 94.7 ms | 101.1 ms | 87.2 ms | 72.7 ms | **0.92** | **0.77** |
| 1152 (512²) | 24.0 ms | 30.5 ms | 21.7 ms | 17.8 ms | 0.90 | 0.74 |

FP8 computes slower than bf16: dequantizing the 8 weights adds 6.3–6.5 ms per use of a block.

## Each Linear alone

Medians in ms, at 4224 rows. Each row is one shape; "×" is how many Linears of the block have it. The 1152-row table is in the evidence.

| Shape (k → n) | × | bf16 matmul | `_int_mm` alone | INT8 c | INT8 c′ |
|---|---:|---:|---:|---:|---:|
| 3840 → 3840 (q, k, v, out) | 4 | 6.29 | 1.60 | 5.60 | 4.35 |
| 3840 → 10240 (w1, w3) | 2 | 14.95 | 4.37 | 12.07 | 9.97 |
| 10240 → 3840 (w2) | 1 | 14.77 | 4.03 | 12.28 | 9.54 |
| 256 → 15360 (adaLN, 1 row) | 1 | 0.04 | 0.04 | 0.36 | 0.26 |
| **The block's Linears** | | **69.9** | **19.2** | **59.2** | **47.1** |

- **The raw ratio holds.** `_int_mm` runs at 76–82 TOPS against bf16's 20–22 TFLOPS: 3.6 times faster.
- **In eager PyTorch the quantize and the rescale lose most of it.** Each is a chain of elementwise operations over the whole activation, and the int32 result is read and written several times.
  - c spends 40 ms of its 59 on them: the Linears get 1.18 times faster, not 3.6.
  - c′ spends 28 ms: 1.48 times faster.
- **The rest of the block stays bf16.** Attention (SDPA), norms and the elementwise operations take 25 ms of the 95 at 4224 tokens. INT8 GEMMs cannot shorten that part.

## What fused kernels could reach (estimate, not measured)

Two figures, both estimates:
- **Quantize and rescale for free:** the bf16 block with its GEMMs replaced by `_int_mm` alone.
- **With fused kernels:** the same, plus the least memory traffic quantize and rescale need, at the copy bandwidth measured here (316 GB/s). Each distinct input is read twice and written once as int8. Each output goes once more through int32.

| Tokens | Quantize and rescale for free | With fused kernels | Fused / bf16 |
|---:|---:|---:|---:|
| 4224 | 44.1 ms (0.47) | 49.8 ms | **0.53** |
| 1152 | 8.2 ms (0.34) | 9.7 ms | 0.41 |

Fused kernels would mean custom CUDA or Triton kernels: neither is plain PyTorch, and Triton is a separate install on Windows.

## Numerics

The relative L2 error of each path against bf16, over steps 0, 3 and 7 of the 1024² image:
- **"Output"** is the block's output. It includes its input, which dominates it.
- **"Update"** is what the block adds to its input: the output minus the input. It is the stricter measure.

| Path | Output | Update | Update cosine |
|---|---:|---:|---:|
| FP8 (today) | 0.16% | 2.0–2.4% | 0.9997–0.9998 |
| INT8 weight-only (dequantized, bf16 matmul) | 0.14–0.16% | 1.9–2.1% | 0.9998 |
| INT8 W8A8 | 0.26–0.28% | 3.3–3.9% | 0.9993–0.9995 |

At 512² the update's error is 1.5–1.6% for FP8, 1.35–1.5% for INT8 weight-only and 2.7–3.9% for W8A8.
- INT8 weights per row are as accurate as FP8 per row.
- Quantizing the activations per token makes the error 1.6–1.7 times larger at 1024², and up to 2.6 times at 512² (step 0).
- This is a quality proxy for one block, not an image test.

## The 1024² step

The estimate uses the laptop's profile (H2D from pinned RAM 5.33 GB/s, disk 2.39 GB/s). For each block it takes the longer of compute and transfer, times the 34 blocks of a step:
- the weight transfer of a block is 362 MB in bf16 and 181 MB in FP8 or INT8;
- the step's fixed extra time, and the resident blocks that need no transfer, are not counted.

| Path | Compute / block | Step, weights from RAM | Step, weights from disk |
|---|---:|---:|---:|
| bf16 | 94.7 ms | 3.22 s | 5.15 s (disk-bound) |
| FP8 | 101.1 ms | 3.44 s | 3.44 s |
| INT8 c | 87.2 ms | 2.97 s | 2.97 s |
| INT8 c′ lean | 72.7 ms | 2.47 s | 2.58 s (disk-bound) |
| INT8, fused kernels (estimate) | 49.8 ms | 1.69 s | 2.58 s (disk-bound) |

At 512² every path is transfer-bound: 68 ms for a bf16 block, 34 ms for FP8 or INT8, against 18–31 ms of compute. INT8 gains nothing there over FP8: they move the same bytes.

## The verdict

- **The test fails its threshold.** An INT8 W8A8 block takes 0.92 of the bf16 block as specified, and 0.77 in the leaner eager form, against at most 0.5 required.
- **Fused kernels would not change the answer.** The estimate with them is 0.53, and even a free quantize gives 0.47. A quarter of the block, attention and the elementwise operations, stays bf16 whatever the Linears do.
- **Do not build INT8 W8A8 into the engine as the replacement for FP8 on Ampere.**

What the test does show:
- **Lean eager INT8 is faster than both bf16 and FP8 at 1024².** It takes 72.7 against 94.7 and 101.1 ms per block: an estimated 2.47 s per step against 3.22 and 3.44.
  - It needs no custom kernels.
  - Its block error is 1.6–1.7 times FP8's at 1024².
  - Whether that error shows in images was not tested. Building it would mean an image-quality test first.
- **FP8 as it runs today is slower than bf16 on compute.** At 1024² from RAM its step is 7% longer than bf16's. It only pays where the weight transfer dominates: from the disk, or at small sizes.
