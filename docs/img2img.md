# Image to image

Version 0.3, in progress on `experimental`. The result starts from an input image instead of pure noise. The same two modes, the same budgets, no new download: the VAE encoder is already in the snapshot.

## What it does

- **The reference** is diffusers' `ZImageImg2ImgPipeline`, unmodified, with the settings of text to image: 8 steps, guidance 0, a CUDA generator seeded per image. The exact mode gives its bits on the same GPU.
- **The input image** is turned upright, put over white if it is transparent, cropped at the center to the proportions of the size asked for, and resized (Lanczos). The size proposed for it keeps its proportions, up to one megapixel. This happens before the pipeline, in [`img2img.py`](../zimage_consumer/img2img.py): an image already of the right size reaches the pipeline as it is.
- **The strength** says how much may change. diffusers drops the first steps of the schedule, so with 8 steps only eight strengths differ, the multiples of 1/8: at 0.625, 5 steps run. A value in between runs as the next multiple above, with the same image (0.6 is 0.625). At 1 all the steps run from pure noise, and the input image no longer counts. The page's slider has these eight stops.
- **One image at a time.** Several seeds run one after the other.

```
uv run python -m zimage_consumer generate "a watercolor painting" --image photo.jpg --strength 0.6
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

`tools/img2img_check.py` runs the original and then ours through `Engine.generate`, and compares the pixels.
