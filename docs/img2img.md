# Image to image

Version 0.3, in progress on `experimental`. The result starts from an input image instead of pure noise. The same two modes, the same budgets, no new download: the VAE encoder is already in the snapshot.

## What it does

- **The reference** is diffusers' `ZImageImg2ImgPipeline`, unmodified, with the settings of text to image: 8 steps, guidance 0, a CUDA generator seeded per image. The exact mode gives its bits on the same GPU.
- **The input image** is turned upright, put over white if it is transparent, cropped at the center to the proportions of the size asked for, and resized (Lanczos). The size proposed for it keeps its proportions, up to one megapixel. This happens before the pipeline, in [`img2img.py`](../zimage_consumer/img2img.py): an image already of the right size reaches the pipeline as it is.
- **The strength** says how much may change. diffusers drops the first steps of the schedule, so with 8 steps only eight strengths differ, the multiples of 1/8: at 0.625, 5 steps run. A value in between runs as the next multiple above, with the same schedule (0.6 is 0.625). At 1 all the steps run from pure noise, and the input image no longer counts. The page's slider has these eight stops.

  The original changes little at low strength with these 8 steps. In the cases below, 0.25 and 0.5 keep the picture almost as it is, 0.75 adds what the prompt asks for (a scarf) and keeps the scene, 0.875 changes the scene too (a summer lake turns to winter) and keeps the composition. A photograph did not become a watercolor below 1. The default is 0.75 (diffusers' is 0.6).
- **One image at a time.** Several seeds run one after the other.

```
uv run python -m zimage_consumer generate "a watercolor painting" --image photo.jpg --strength 0.875
```

On the page: **Start from an image…** (or drop or paste one), or **Start from this image** under a result. The server keeps the last four input images in memory only; the PNG records the strength and the SHA-256 of the input pixels, not the image.

## The encode

The only new computation is the VAE encoder. It runs after the prompt and before the transformer, with the VRAM to itself, and is planned operation by operation as the decode is ([decode.md](decode.md)): what does not fit the budget moves to host RAM, and the planner knows how much before it runs.

**The layout counts.** diffusers makes the pixels from a numpy image (height × width × channels), and PyTorch keeps that layout, `channels_last`, through the whole encoder. cuDNN then runs other kernels than for a contiguous tensor. Our first version made the tensors contiguous, as in the decoder: every convolution was right and the last bits were not the original's. The encode now keeps the original's layout, which also needs less memory: no workspace for transposed copies.

## Choices

- **No step cache.** It skips step 7 of 8; with fewer steps each one weighs more. Not planned for image to image until its quality is measured.
- **The decode may be tiled** in the performance mode, as in text to image; the encode is always the full frame.
- **Out of scope for 0.3:** inpainting, several input images, ControlNet, groups of images.

## Checked

`tools/img2img_check.py` runs the original and then ours through `Engine.generate`, and compares the pixels. On the VAST (RTX 3060 12 GB, the budget as a limit on our process), December 11, 2026 ([evidence](evidence/img2img/)):

**Exact mode: 23 of 23 runs identical to the original**, over 11 cases (1024², 512², 1344×768, 1184×880 and 2048², strengths from 0.25 to 1): 17 at 5.5 GiB of VRAM, 5 at 3 GiB (1024²) and one at 4 GiB (2048²).

The encoder alone, from 512² to 2048²: 35 of 35 planned encodes identical to the original's, with limits from 100 MiB to 8 GiB. At 1024² it takes 768 MiB and 0.4 s; at 2048², 3 GiB and 2.1 s, or 3.7 s with 1 GiB of it in host RAM.

**Time**, 1024², the prompt already encoded, 5.5 GiB of VRAM and 8 of RAM:

| Strength | Steps | Exact | Performance (ConvRot) | Performance against exact |
|---|---|---|---|---|
| 0.5 | 4 | 13.1 s | 7.7 s | 42.3 dB |
| 0.625 | 5 | 15.8 s | 8.9 s | 41.5 dB |
| 0.75 | 6 | 18.5 s | 10.1 s | 41.5 dB |
| 0.875 | 7 | 21.2 s | 11.3 s | 35.2 dB |
| 1 | 8 | 23.8 s | 12.5 s | 31.0 dB |

The dB are of one picture and one seed each. The fewer steps run, the closer the performance mode stays to the exact one. In this table the planner said up to 1 s more than the exact mode took, and 1 to 1.5 s more than performance. At 2048² in performance it said 42 s and the image took 52.

### On the laptop

RTX 3060 Laptop 6 GB, 24 GB of RAM, Windows 11, December 12, 2026, 5.5 GiB of VRAM and 8 of RAM. The original ran on the same laptop with its weights read from disk (`--runtime disk`, [references.md](references.md#the-original-on-the-laptop)), earlier that day and without control of its starting temperature. Each of our images started with the GPU at 60 °C (`--start-temp 60`); it warms to 68–78 °C while it runs. NVIDIA's *CUDA - Sysmem Fallback Policy* was set to *Prefer No Sysmem Fallback*. **Exact mode: 4 of 4 images identical to the original.**

| Image | Strength | Original, from disk | Exact | Performance (ConvRot) | Performance against exact |
|---|---|---|---|---|---|
| 1024² | 0.5 | 154 s | 20.6 s, the first image | 15.1 s, the first image | 42.6 dB |
| 1024² | 0.75 | 171 s | 20.9 s | 12.5 s | 40.5 dB |
| 512² | 0.6 | 138 s | 13.3 s | 7.7 s | 41.0 dB |
| 1344×768 | 0.6 | 145 s | 20.1 s | 13.1 s | 39.5 dB |

Every row but the second encodes a new prompt. The images peaked at 7.5 of the 8 GiB of RAM at most, and took 5 to 20% less than planned. 2048² at 0.6 took 66 s in performance mode (one image, its first, before the starting temperature was controlled); the original was not run at that size, so its pixels are not compared here.

From the page, at its own budget (4 GiB of VRAM, 7.5 of RAM), 1024² at 0.75 took 31.9 s in exact mode (the server's first image, 27 planned), and 14.4 s in performance mode with a new prompt each time.

That check found a fault of the planner: after an exact image, the performance mode stayed on the exact weights at 0.75, at 21 s an image, because one image of six steps did not pay for the change of weights. Now the choice counts a quarter of that cost ([performance.md](performance.md#how-the-planner-chooses)). Checked on the VAST with a new prompt each time: 25.9 s in exact mode, then 19.6 s in performance mode with the change, then 10.9 s. On the laptop, each from 60 °C: 26.6 s, then 20.0 s with the change, then 14.1 and 13.9 s. At low strength, where ConvRot saves little, the mode may still keep the exact weights.
