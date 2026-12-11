# ConvRot with the step cache

> Wired in 0.2.0: see [performance.md](performance.md#profiles). The planner and the runtime now price the step cache's tensors (`budget.step_cache_reserve`) and the compiled blocks' room (`budget.compiled_reserve`). The study below is kept as it was written.

The step cache ([step-cache.md](step-cache.md)) and ConvRot ([convrot.md](convrot.md)) are both in `experimental`. They had never run together. This note measures them combined: full images on the laptop (RTX 3060 Laptop, 6 GB), with the protocol of convrot.md step 4.

**Verdict: they compose; skip 7 is the useful combination.**
- **Skip 7:** warm 1024² in 14.6 s, against 15.9 s for ConvRot alone (−8%). It costs 1.2 dB against exact (25.50 dB / 0.904), still 1.8 dB above FP8.
- **Skip 5+7:** saves only 0.5 s more (14.1 s) for another 0.7 dB. Its SSIM falls to FP8's level (0.869 against 0.870), so it is not worth it.
- **Memory:** the combination needs room the runtime's activation reserve does not price (see "Memory").

## How they compose

`CompiledBlocks.install` replaces each block's `forward`. `install_step_cache` then wraps each block module in a `StepCachedBlock`. On a skipped step the wrapper returns the residual without calling the block, so the compiled function never runs. On a full step it calls the block, so the compiled `forward` runs.

The counts confirm it, per image:

| | compiled calls | layer stacks skipped |
|---|---:|---:|
| ConvRot alone | 256 | — |
| skip 7 | 226 (256 − 30) | 1 |
| skip 5+7 | 196 (256 − 60) | 2 |

- The runtime's prefetch already leaves out the skipped units: disk reads per warm 1024² image are 27.4 GB with skip 7 and 24.0 GB with skip 5+7, against 29.0 GB for ConvRot alone.

**Plumbing:** `tools/compiled_probe.py images --step-cache 7` (or `5,7`) calls `rt.set_step_cache`. Each image record also has `compiled_calls`.

## Memory

The first run, at 5.5 GiB VRAM, ran out of memory in the first 1024² image. ConvRot alone ran fine on the same code.

**Cause:** the step cache keeps tensors on the GPU across blocks, and the runtime's activation reserve (`reserve_mib_per_token`) does not count them. Per token, with 3840 channels:
- the float32 residual: 4 bytes per channel;
- the stack's bf16 input, held through a full step: 2 bytes;
- the two float32 copies made when the residual is computed: 8 bytes.

At 4224 tokens that is ~220 MiB. ConvRot alone already sits ~100 MiB from the allocator cap. The step-cache study ran in bf16 on the VAST, with 12 GB, so it never met this.

**What I did:** the probe adds those 14 bytes per channel per token to the reserve when the step cache is on, so the layout keeps 15 resident blocks instead of 16. A first try with 6 bytes per channel left the layout at 16 blocks and ran out of memory the same way.

**For the wiring:** the runtime (or `budget`) should price this itself whenever a step cache is set. Until then, any mode that combines the step cache with a tight budget can run out of memory.

## Full images

Protocol:
- one cold process per variant, with fresh inductor and Triton caches;
- 5.5 GiB VRAM, 8 GiB RAM, our own rotation (no comfy-kitchen);
- the 8 items, then hanfu-1024-s42 three more times, warm.

The ConvRot-alone anchor is the historical run ([evidence/convrot/full/rot256.json](evidence/convrot/full/rot256.json)), not rerun.

| | ConvRot alone (anchor) | + skip 7 | + skip 5+7 |
|---|---:|---:|---:|
| warm hanfu-1024 (3 runs) | 15.92 / 15.88 / 16.01 s | 14.56 / 14.59 / 14.61 s | 13.96 / 14.58 / 14.07 s |
| warm median | 15.92 s | **14.59 s** | 14.07 s |
| first image (cold) | 47.4 s | 42.7 s | 42.2 s |
| compiles | 6, 60.2 s | 6, 55.4 s | 6, 55.7 s |
| compiles after warm-up | 0 | 0 | 0 |
| peak VRAM | 5,157 MiB | 5,215 MiB | 5,175 MiB |
| resident blocks at 1024² | 16 | 15 | 15 |
| mean vs exact, 8 items (PSNR / SSIM) | 26.69 / 0.930 | **25.50 / 0.904** | 24.77 / 0.869 |
| mean vs ConvRot alone | — | 28.27 / 0.936 | 27.37 / 0.900 |

References: FP8 23.70 / 0.870, group-128 25.40 / 0.914, the finalist 23.37 / 0.879. The step cache alone on the VAST, in exact bf16, gave skip 7 33.66 dB and skip 5+7 28.54 dB against exact.

### Per item (PSNR dB / SSIM)

| item | ConvRot alone vs exact | skip 7 vs exact | skip 7 vs ConvRot alone | skip 5+7 vs exact | skip 5+7 vs ConvRot alone |
|---|---:|---:|---:|---:|---:|
| cat-1024-s42 | 33.84 / 0.979 | 32.78 / 0.972 | 33.92 / 0.978 | 29.93 / 0.952 | 29.36 / 0.947 |
| hanfu-1024-s42 | 25.04 / 0.922 | 24.87 / 0.910 | 28.87 / 0.957 | 23.86 / 0.877 | 28.07 / 0.933 |
| hanfu-512-s42 | 24.56 / 0.919 | 25.14 / 0.915 | 27.59 / 0.944 | 24.17 / 0.877 | 24.75 / 0.893 |
| neon_sign-wide-s42 | 26.13 / 0.906 | 23.58 / 0.834 | 27.09 / 0.893 | 23.88 / 0.779 | 26.40 / 0.822 |
| cat-1024-s7 | 32.18 / 0.970 | 26.75 / 0.928 | 29.33 / 0.951 | 28.78 / 0.949 | 30.78 / 0.966 |
| hanfu-1024-s7 | 24.06 / 0.921 | 24.21 / 0.912 | 26.10 / 0.934 | 23.16 / 0.882 | 27.08 / 0.930 |
| hanfu-1024-s1234 | 20.65 / 0.908 | 19.85 / 0.883 | 24.93 / 0.930 | 19.94 / 0.864 | 27.30 / 0.927 |
| neon_sign-wide-s7 | 27.09 / 0.912 | 26.79 / 0.880 | 28.34 / 0.902 | 24.48 / 0.774 | 25.21 / 0.783 |
| **mean** | **26.69 / 0.930** | **25.50 / 0.904** | **28.27 / 0.936** | **24.77 / 0.869** | **27.37 / 0.900** |

**Reading:**
- **Two losses, with skip 7:**
  - the int8 loss: ConvRot alone against exact, 26.7 dB;
  - the step cache's own loss, against ConvRot alone: 28.3 dB.

  The combination against exact sits only 1.2 dB under ConvRot alone, because against exact the int8 loss dominates.
- **Compile noise:** each column comes from a different compile (±2 dB per image between compiles, convrot.md). Single items here are within that noise, but the cat-1024-s7 drop (−5.4 dB with skip 7, −3.4 with 5+7) is at its edge. The means rest on 8 items.
- **The neon sign** loses SSIM most with skip 5+7 (0.78): its fine texture is where the second skipped step shows.
- **The gains** are smaller than on the VAST. There, skipping a step saved 2.9 s at 1024². Here skip 7 saves 1.3 s and skip 5+7 1.9 s.
  - One skipped step of ConvRot compute is ~1.35 s (30 × 45 ms).
  - Both variants also keep one block fewer on the GPU (the reserve above) and stream it at every step.
  - Not broken down further within the time box.

## Limits

- One laptop, one compile per variant. The GPU was not otherwise busy during the measured runs.
- An earlier, failed attempt overlapped with a ConvRot-alone check run. Neither of those is used here; both measured runs ran alone.
- 8 items over 3 prompts.

## Files

- [tools/compiled_probe.py](../tools/compiled_probe.py): `images --step-cache STEPS`, the reserve for the step cache's tensors, and `compiled_calls` per image.
- Evidence ([evidence/convrot-step-cache/](evidence/convrot-step-cache/)):
  - `summary-images.json`: per image times, compiles, compiled calls, stacks skipped, peak, disk; quality against exact and against ConvRot alone;
  - `full/rot256-sc7.json`, `full/rot256-sc57.json`: the probe's run records.
- No shared core file changed (`runtime.py`, `compiled.py`, `budget.py`, `engine.py`, `streaming.py`, `weights.py`). Exact mode is untouched.
- **Laptop logs and images:**
  - in `logs/w8a8q/rot256-sc7/` and `logs/w8a8q/rot256-sc57/`;
  - the cold inductor caches `logs/w8a8q/inductor-rot256-sc7*` and `inductor-rot256-sc57*`;
  - the check run in `logs/w8a8q/rot256-check/` and `inductor-rot256-check*`.

  None of these are committed.
