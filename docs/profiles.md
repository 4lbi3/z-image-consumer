# Phase 4: optional non-exact profiles

On December 4, 2026 three optional deviations from the exact profile of Phases 2 and 3 were measured on the VAST:
- weights in FP8;
- text encoder without padding;
- tiled VAE decode for resolutions above 1024².

The conditions are the same as in the previous phases: a VRAM budget of 5.5 GiB, `O_DIRECT` reads, 6 GiB of weight cache except where stated. Tests and visual comparisons are in [evidence/phase4](evidence/phase4/).

**In short:**
- **FP8** produces images of similar visual quality but with different details, and it does not speed things up. Its advantage is RAM: without cache it runs as fast as the exact profile with 6 GiB of cache.
- **Text encoder without padding** is not worth losing the equivalence.
- **Resolutions above 1024²** now work within the budget, at the same speed as the original and with the exact DiT:
  - 1536² is decoded at full size, almost identical to the original (65 dB);
  - 2048² is decoded in tiles (43 dB).

## How quality is measured

[`tools/quality.py`](../tools/quality.py) compares each image with the reference one. It computes:
- **PSNR** on the RGB pixels;
- **SSIM** on the luminance;
- the **share of pixels that differ by more than 16 levels** out of 255.

With `--grid` it produces a comparison sheet: reference, candidate and the difference amplified 4 times.

A PSNR alone does not say whether a difference is large. It needs a scale, and the scale here is the **natural variation**: the same exact runtime with another attention backend (`--sdpa no-flash`). The computation stays correct but the bits are different, and the difference is amplified over the 8 steps of the diffusion.

| 24 images, 12 prompts at 1024² and 512² | Median PSNR (min) | Median SSIM (min) | Pixels with difference > 16 |
|---|---:|---:|---:|
| Natural variation (other attention backend) | 32.0 dB (22.6) | 0.980 (0.840) | 3% |

A deviation is "invisible" if it is above this threshold; if it is below, it changes the result more than legitimate numerical choices change it.

## FP8

[`tools/convert_fp8.py`](../tools/convert_fp8.py) writes a copy of the weights in which every matrix of the blocks is in float8 e4m3, with a bf16 scale per row. Everything else stays bf16: norms, biases, embedders, token embeddings.

| | Converted matrices | Relative error per matrix | On disk |
|---|---:|---:|---:|
| DiT | 270 | 2.6% | 5.8 GB (vs 12.3) |
| Text encoder | 252 | 2.6% | 4.2 GB (vs 7.5), of which 0.78 GB of bf16 embeddings |

In the runtime the FP8 bytes travel from the disk or the RAM to the GPU, so half the data. Before each block they are converted back to bf16 (`q.to(bf16) * scale`) in a shared work buffer. The blocks resident in VRAM also stay in FP8, so with the same budget about twice as many fit: 19 instead of 9 at 1024², 22 instead of 10 at 512².

### Quality

| 24 images | Median PSNR (min) | Median SSIM (min) | Pixels > 16 | Below the natural variation |
|---|---:|---:|---:|---:|
| FP8 DiT only | 23.7 dB (16.8) | 0.907 (0.649) | 12% | 24/24 |
| FP8 DiT and text encoder | 22.7 dB (17.4) | 0.904 (0.674) | 13% | 24/24 |

The [comparison sheet](evidence/phase4/grid-fp8-dit.jpg) shows what these numbers mean. The FP8 images have:
- the same composition, the same subject and the same lighting;
- correct text (Chinese and neon sign);
- comparable visual quality.

Many details change instead: the ornaments of the hairstyle, the texture of the moon, the objects in the shop window. It is a *variant* of the original image, about three times farther away than the natural variation ([comparison](evidence/phase4/grid-natural-variation.jpg)).

### Speed and memory

With 6 GiB of cache, on the same 24 images:

| | 1024² total (step) | 512² total (step) | Block at 1024² |
|---|---:|---:|---:|
| Exact | 25.9 s (2.67 s) | 7.5 s (0.72 s) | 80 ms |
| FP8 DiT only | 25.9 s (2.84 s) | 8.4 s (0.84 s) | 85 ms |
| FP8 DiT and text encoder | 25.6 s (2.84 s) | 8.2 s (0.84 s) | 85 ms |

On the VAST, with the cache, FP8 does not speed things up: the conversion back costs 5 ms per block, and the disk was no longer the limit.

Its advantage is **RAM**. On the mixed load of 8 different prompts from Phase 3:

| Mixed load, 8 different prompts | RSS | Total | 512² | 1024² |
|---|---:|---:|---:|---:|
| Exact, no cache | 2.45 GiB | 189 s | 21.0 s | 26.1 s |
| Exact, 6 GiB of cache | 8.5 GiB | 150 s | 9.6 s | 25.2 s |
| **FP8 DiT and text encoder, no cache** | **2.24 GiB** | **144 s** | 9.6 s | 26.4 s |
| FP8 DiT and text encoder, 3 GiB of cache | 5.2 GiB | 141 s | 8.8 s | 25.6 s |

**When it is worth it:**
- **Free RAM.** On the laptop, if the free RAM is not enough for the 6 GiB of cache, FP8 without cache gives the speed of the exact profile with cache, with 6 GiB less RAM.
- **PCIe.** On the laptop the PCIe (Gen4 x4, about 6.5 GB/s estimated) will limit 512² more than on the VAST. There, halving the transferred bytes should matter more. To be measured on the laptop.
- **Cost.** The images change in the details, and another 9.9 GB on disk are needed.

Performance mode ([performance.md](performance.md)) now makes this choice per image. It also measured the text encoder alone in FP8: it changes the image as much as the transformer does.

## Text encoder without padding: discarded

The pipeline pads every prompt to 512 tokens. Removing the padding would change the choice of kernels, and with it the bits. The maximum gain, however, is tiny:
- the computation of 512 tokens is about 4 TFLOP, about 0.15 s at the speed of the VAST;
- with all the weights in RAM the text encoder phase takes 0.55 s, as long as the copy of the 7 GB to the GPU alone, so the computation is already hidden behind the transfers;
- with the prompt cache, a prompt already seen does not go through the text encoder at all.

The gain does not justify losing the equivalence.

## Resolutions above 1024²

A small reference corpus ([`benchmarks/corpus-highres.json`](../benchmarks/corpus-highres.json)) contains 4 prompts at 1536² and at 2048², run with the original in `group` mode on the VAST.

### Two problems found and solved

1. **VRAM fragmentation at 2048².** With 16,512 tokens the DiT stopped with out of memory in a feed-forward, even though the reserve for activations was enough: at most 1.8 GiB used (measured without resident blocks) against 2.47 GiB reserved. The limit was the fragmentation of the PyTorch allocator.

   The runtime now enables `expandable_segments` (option `expandable_segments=True`, the default). Normal images stay identical bit for bit, verified on 4 images at 1024², 512² and 1344×768.

2. **Full-size decode at 1536².** The memory estimate of Phase 0 (2.4 KiB per pixel, CUDA context included) predicted 5.5 GB, over the budget. In reality the full-size decode at 1536² fits within the 5 GiB limit of the allocator.

   The `--vae-tiling auto` rule is now this:
   - if the estimate exceeds the available memory by more than 25%, the decode is tiled right away (2048²);
   - otherwise full size is tried and, if VRAM runs out, it is repeated in tiles;
   - the decode does not modify any state, so repeating it is safe.

### Results

| 4 prompts | Original (12 GB) | Consumer (5.5 GiB) | Decode | PSNR (min) | SSIM (min) |
|---|---:|---:|---|---:|---:|
| 1536² | 61.6–66.0 s | 61.4–67.8 s | full size | 65.2 dB (65.1) | 0.9999 |
| 2048² | 125.9–145.7 s | 125.2–125.3 s | tiled | 43.3 dB (38.3) | 0.994 (0.983) |

- **VRAM and resident blocks.** The VRAM peak stays within 5171 MiB. The resident blocks are 7 at 1536² and 4 at 2048². At these resolutions the step is limited by computation, and the runtime runs at the speed of the original.
- **The DiT is exact here too.** At 1536² and at 2048² all tensors are identical bit for bit up to the input of the VAE. The first difference is always `vae.decode_output`.
- **Why 1536² is not identical.** At full size only bit-for-bit exactness is missing (65 dB, practically indistinguishable). The cause is the VRAM limit: with less memory cuDNN picks another convolution algorithm. Proof: the same image with an 11 GiB budget is identical bit for bit to the original, 109/109 tensors and the same PNG.
- **2048² in tiles.** The tiles are 1024 px with 25% overlap. The difference (43 dB) is well below the natural variation (32 dB): you only find it by looking for it at the borders between tiles ([comparison](evidence/phase4/grid-high-resolution.jpg)).

## Summary of the profiles

| Profile | Exact | When |
|---|---|---|
| Base (Phases 2 and 3) | yes, bit for bit, up to 1344×768 | always |
| High resolution | DiT yes; decode at 1536² almost (65 dB), at 2048² tiled (43 dB) | automatic above 1024² |
| Exact mode (`--vae-tiling exact`) | yes, bit for bit, at every resolution and budget: see [exact.md](exact.md) | bit-identical mode |
| FP8 (`--transformer-dir`, `--text-encoder-dir`) | no: a variant with different details | chosen by performance mode when it saves at least 10% + 2 s: see [performance.md](performance.md) |

## Reproduce

```bash
# FP8 conversion (about 10 GB on disk)
.venv/bin/python tools/convert_fp8.py models/Z-Image-Turbo models/Z-Image-Turbo-fp8 --component transformer
.venv/bin/python tools/convert_fp8.py models/Z-Image-Turbo models/Z-Image-Turbo-fp8 --component text_encoder
# One FP8 run and its quality against the reference
.venv/bin/python tools/capture.py models/Z-Image-Turbo benchmarks/corpus.json runs/fp8 --runtime consumer \
    --ram-cache-gib 6 --transformer-dir models/Z-Image-Turbo-fp8/transformer \
    --text-encoder-dir models/Z-Image-Turbo-fp8/text_encoder
.venv/bin/python tools/quality.py runs/reference-group runs/fp8 --grid runs/fp8/grid.png
# High resolution: reference and runtime
.venv/bin/python tools/capture.py models/Z-Image-Turbo benchmarks/corpus-highres.json runs/reference-highres --runtime group
.venv/bin/python tools/capture.py models/Z-Image-Turbo benchmarks/corpus-highres.json runs/highres --runtime consumer --ram-cache-gib 6
```
