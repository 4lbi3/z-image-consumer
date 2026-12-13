# Image to image

Since version 0.3. The result starts from an input image instead of pure noise. The same two modes, the same budgets, no new download: the VAE encoder is already in the snapshot.

## What it does

- **The reference** is diffusers' `ZImageImg2ImgPipeline`, unmodified, with the settings of text to image: 8 steps, guidance 0, a CUDA generator seeded per image. The exact mode gives its bits on the same GPU.
- **The input image** is turned upright, put over white if it is transparent, cropped at the center to the proportions of the size asked for, and resized (Lanczos). This happens before the pipeline, in [`img2img.py`](../zimage_consumer/img2img.py): an image already of the right size reaches the pipeline as it is.
- **The strength** says how much may change. diffusers drops the first steps of the schedule, so with 8 steps only eight strengths differ, the multiples of 1/8: at 0.625, 5 steps run. A value in between runs as the next multiple above, with the same schedule (0.6 is 0.625). At 1 all the steps run from pure noise, and the input image no longer counts. The page's slider has these eight stops.

  The original changes little at low strength with these 8 steps. In the cases below, 0.25 and 0.5 keep the picture almost as it is, 0.75 adds what the prompt asks for (a scarf) and keeps the scene, 0.875 changes the scene too (a summer lake turns to winter) and keeps the composition. A photograph did not become a watercolor below 1. The default is 0.75 (diffusers' is 0.6).
- **One image at a time.** Several seeds run one after the other.

```
uv run python -m zimage_consumer generate "a watercolor painting" --image photo.jpg --strength 0.875
```

On the page: the **Image to image** tab, where you choose, drop or paste an image; or **Start from this image** under a result, which opens it. Choosing an image removes the one before at once. Until the server has the new one, or if it cannot read it, or if the page is loaded again meanwhile, the tab has no image, and without an image it generates nothing. The **Text to image** tab neither sends the image nor waits for it, or for its plan; the image stays in its own tab ([the page](ui.md)).

## The input image

- **Formats**: JPEG, PNG, WebP (the first frame) and BMP; the page takes files up to 64 MB. GIF, HEIC, AVIF, TIFF and raw files are refused, and so is a PNG with more than 2 MiB of text in it. One channel of 16 bits is reduced to 8. Transparency is put over white before anything is resized.
- **Large pictures.** Above 8.4 megapixels (2 × 2048 × 2048) a picture is reduced to that as it is read: enough for every result of a picture up to 2:1. Above 50 megapixels it is refused before its pixels are read, except a JPEG, whose decoder can reduce it by itself: those are read up to 178 megapixels.
- **The size proposed** is the picture's own, up to one megapixel (1024 × 1024), with both sides from 256 to 2048 in steps of 16. Of the sizes around it on that grid, the page and the command line take the one nearest its proportions, so the crop is small: a 4000×600 panorama gets 2048×304. A size farther on the grid may fit better (1920×288, here exact). A picture longer than 8:1 is always cropped, because no size has its proportions.
- **Where it stays.** The server keeps the last four input images, in memory only, and the PNG records the strength and the SHA-256 of the input pixels, not the image. A queued job keeps its own until it has run, then only the digest. While it arrives, the file goes through a temporary file of the system, deleted when it has been read: nothing of it waits in RAM.
- **Within the RAM budget.** Reading a picture takes RAM: about 230 MiB for a progressive JPEG of 48 megapixels and 10 MB, for example. The server reads one at a time, and while an image is being made only within what that image's plan leaves free. It asks for the most that opening, flattening, resizing and the small copy may take, and counts what stays: 4 bytes a pixel, with nothing of the file or its decoder. Both were measured on the process, for each format and each kind of pixels, below and above 8.4 megapixels ([test](../tests/test_img2img.py)). A picture that needs more waits until the image is done, and Generate on the page waits with it. The next image is then planned with what the picture took.
- **The settings of an earlier result** (*Use these settings*) bring back its size and strength, and expect the input image it started from, known by the digest. With another image chosen, the server refuses and the page says so, with a button to go on with that one. With none, the page asks for that image. Through the API it is `made_from`: `[SHA-256, width, height]`.

## The encode

The only new computation is the VAE encoder. It runs after the prompt and before the transformer, with the VRAM to itself, and is planned operation by operation as the decode is ([decode.md](decode.md)): what does not fit the budget moves to host RAM, and the planner knows how much before it runs.

**The layout counts.** diffusers makes the pixels from a numpy image (height × width × channels), and PyTorch keeps that layout, `channels_last`, through the whole encoder. cuDNN then runs other kernels than for a contiguous tensor. Our first version made the tensors contiguous, as in the decoder: every convolution was right and the last bits were not the original's. The encode now keeps the original's layout, which also needs less memory: no workspace for transposed copies.

**Once per input image.** The encoder's output depends only on the pixels and the size, not on the prompt, the seed or the strength: the seed's sample is drawn after it. The runtime keeps it in host RAM for the last four images (`runtime.ImageCache`; 1 MiB each at 1024², 4 at 2048²), under the SHA-256 of the pixels and the size, until the runtime closes. The next image from the same input does not load or run the encoder, and the planner knows it: no encode time, no encoder memory. Same bits with and without it, also when the encoding kept comes from another seed's image: 24 of 24, both modes, three images, several seeds and strengths ([data](evidence/img2img/vast-review/encoded.json)). It saves 0.34 s at 1024² and 2.2 s at 2048².

## More VRAM was slower

With the same request, 5.5 GiB of VRAM took longer than 3 (the exact mode always, ConvRot from 3.5 GiB up). The blocks that stay in VRAM were loaded before the first step, while the GPU waited: 1.25 s for ConvRot's 20 blocks at 5.5 GiB, 0.32 s for the 5 at 3 GiB. With so few steps, what they saved later did not pay it back.

Now they arrive during the first step, in their turn among the streamed blocks, each into its own buffer, while the GPU computes the blocks before them ([runtime.md](runtime.md)). The wait before the first step is 0.02 s at any budget. The gain is also text to image's. Planning got faster too: 0.12 s an image in performance mode instead of 0.28.

On the VAST, 1024², 8 GiB of RAM, a new prompt for every image, the median of 3, in seconds (image to image at strength 0.75, the same input image: "after" also has its encoding kept, 0.3 s):

| GiB of VRAM | 3 | 3.5 | 4 | 4.5 | 5 | 5.5 |
|---|---|---|---|---|---|---|
| Image to image, performance, before | 10.99 | 10.49 | 10.59 | 10.72 | 10.89 | 11.01 |
| after | 10.07 | 9.79 | 9.78 | 9.76 | 9.77 | 9.75 |
| Image to image, exact, before | 19.34 | 19.48 | 19.73 | 19.85 | 20.10 | 20.20 |
| after | 18.85 | 18.95 | 18.96 | 18.98 | 18.99 | 18.99 |
| Text to image, performance, before | 12.74 | 12.84 | 12.77 | 12.72 | 12.66 | 12.66 |
| after | 11.97 | 11.94 | 11.76 | 11.57 | 11.37 | 11.26 |
| Text to image, exact, before | 24.06 | 24.17 | 24.36 | 24.48 | 24.71 | 24.81 |
| after | 23.86 | 23.95 | 23.98 | 23.99 | 24.01 | 24.01 |

On the laptop only image to image got faster ([below](#on-the-laptop)). The performance mode no longer loses with more VRAM. At 1024² the exact mode is flat: 0.15 s between 3 and 5.5 GiB, under 1%. At 2048² it is not, because there the VAE does not fit a small budget: 103.9 s at 4 GiB, 84.5 at 5.5 (one image each). On this machine the weights arrive from RAM faster than the GPU uses them, so in exact mode more resident blocks save nothing.

At 2048², strength 0.625, 5.5 GiB, the second image: 52.3 s before and 49.5 after in performance mode, 86.6 and 84.5 in exact mode. Most of it is the encode not repeated.

## Choices

- **No step cache.** It skips step 7 of 8; with fewer steps each one weighs more. Measured, not planned ([below](#the-step-cache-measured-only)).
- **The decode may be tiled** in the performance mode, as in text to image; the encode is always the full frame.
- **Out of scope for 0.3:** inpainting, several input images, ControlNet, groups of images.

## Checked

`tools/img2img_check.py` runs the original and then ours through `Engine.generate`, and compares the pixels. On the VAST (RTX 3060 12 GB, the budget as a limit on our process), December 11, 2026 ([evidence](evidence/img2img/)):

**Exact mode: 23 of 23 runs identical to the original**, over 11 cases (1024², 512², 1344×768, 1184×880 and 2048², strengths from 0.25 to 1): 17 at 5.5 GiB of VRAM, 5 at 3 GiB (1024²) and one at 4 GiB (2048²).

The encoder alone, from 512² to 2048²: 35 of 35 planned encodes identical to the original's, seven sizes with limits from 100 MiB to 8 GiB ([every case](evidence/img2img/vast-review/encoder.json)). At 1024² it takes 768 MiB and 0.3 s; at 2048², 3 GiB and 1.7 s, or 2.7 s with 1 GiB of it in host RAM. With very little VRAM it is slow: 12 s at 1024² with 100 MiB.

**Time**, 1024², the prompt already encoded, 5.5 GiB of VRAM and 8 of RAM (before the two changes above; [the times now](#more-vram-was-slower)):

| Strength | Steps | Exact | Performance (ConvRot) | Performance against exact |
|---|---|---|---|---|
| 0.5 | 4 | 13.1 s | 7.7 s | 42.3 dB |
| 0.625 | 5 | 15.8 s | 8.9 s | 41.5 dB |
| 0.75 | 6 | 18.5 s | 10.1 s | 41.5 dB |
| 0.875 | 7 | 21.2 s | 11.3 s | 35.2 dB |
| 1 | 8 | 23.8 s | 12.5 s | 31.0 dB |

The dB are of one picture and one seed each. The fewer steps run, the closer the performance mode stays to the exact one. In this table the planner said up to 1 s more than the exact mode took, and 1 to 1.5 s more than performance. At 2048² in performance it said 42 s and the image took 52.

### After the changes of December 12

With the encoding kept and the resident blocks arriving during the first step, the exact mode is identical to the original in 17 of 17 runs again: the 11 cases at 5.5 GiB of VRAM, and 1024² at 3 GiB from 0.25 to 1. With the lossless transformer, on another RTX 3060, 14 of 14: six strengths at 1024² and one image at 512², at 5.5 and 3 GiB. On that machine too a new text to image prompt at 5.5 GiB went from 12.7 to 11.1 s in performance mode, and from 24.8 to 24.0 in exact mode. The laptop's check is [below](#on-the-laptop). Evidence: [evidence/img2img/vast-speed](evidence/img2img/vast-speed/), made by `tools/img2img_speed.py` and `tools/img2img_check.py`.

### After the external reviews

The fixes of both reviews changed how the VRAM of the encode and the decode is counted. On December 12 the original ran again after the first, and after each both transformers of the exact mode were compared with it: **36 of 36 identical** both times. With the bf16 transformer and with the lossless one: the 11 cases at 5.5 GiB of VRAM, and at 3 GiB the six strengths at 1024² and the image at 512².

The planner and the run now take the limit of the VAE from one rule. In seven images at 2032×1712, 2048² and 1024², with a prompt of 512 tokens, the VRAM limit and the host RAM of the encode were the planner's every time, and those of the exact decode too; the tiled decode took no more host RAM than planned. Two of them are the two sides of the budget where 849 MiB of the encode move to host RAM. The decode is the same code for text to image groups, which the second review found planned as one image's: for 1, 2 and 8 images of 1024², on both sides of the budget where 512 MiB move, the plan and the run agree too. Evidence: [evidence/img2img/vast-review](evidence/img2img/vast-review/).

### Every profile

The performance mode with each profile forced (`--dit`, `--text`, `--decode`), 5.5 GiB of VRAM and 12 of RAM, against the original, the cat:

| Transformer | Text encoder | 1024² at 0.5, first image | 1024² at 0.75 | 2048² at 0.6, exact decode | 2048² at 0.6, tiled decode |
|---|---|---|---|---|---|
| exact (bf16) | exact (bf16) | identical, 23.0 s | identical, 17.4 s | identical, 92.7 s | 44.3 dB, 87.3 s |
| exact (bf16) | FP8 | 44.1 dB, 22.5 s | 40.2 dB, 17.2 s | 50.8 dB, 91.4 s | 43.7 dB, 83.9 s |
| FP8 | exact (bf16) | 38.3 dB, 22.1 s | 31.5 dB, 18.2 s | 42.2 dB, 93.0 s | 40.5 dB, 87.2 s |
| FP8 | FP8 | 38.5 dB, 21.1 s | 31.2 dB, 18.2 s | 42.1 dB, 91.6 s | 40.5 dB, 84.7 s |
| ConvRot | exact (bf16) | 42.3 dB, 17.1 s | 41.5 dB, 8.4 s | 47.5 dB, 64.4 s | 42.9 dB, 59.0 s |
| ConvRot | FP8 | 42.0 dB, 16.2 s | 38.8 dB, 8.3 s | 47.1 dB, 63.0 s | 42.8 dB, 55.9 s |

The images at 0.75 find the prompt and the input image already encoded; the others are the first of their process, loads included. The exact profile is identical, and no picture has artifacts. An FP8 transformer saves no time here, where the weights fit the RAM: it is for machines where they do not. The lossless weights were not on that machine, so they are not in this table ([above](#after-the-changes-of-december-12)). ConvRot at 2048² still takes 6 to 10 s more than planned.

Through the server's API (`/api/image`, `/api/plan`, `/api/generate`), both modes at 0.625 and 0.75: the exact images identical to the original, the performance ones on ConvRot at 41.5 dB, the encode planned at 0 s from each mode's second image on. An image the server no longer holds and a strength of 0 are refused.

### The step cache, measured only

The planner does not take it for image to image. ConvRot at 1024², with each step skipped in turn, against the exact mode: five input images, two seeds, the mean and the worst of ten; the prompt and the input image already encoded.

| Steps run (strength) | ConvRot alone | Skip the next to last | The other steps, mean |
|---|---|---|---|
| 5 (0.625) | 40.5 dB (worst 33.2), SSIM 0.991, 7.3 s | 34.0 dB (worst 31.5), SSIM 0.971, 6.2 s | 2: 31.5, 3: 33.5, 5: 32.2 dB |
| 6 (0.75) | 37.5 dB (worst 31.9), SSIM 0.984, 8.5 s | 32.9 dB (worst 30.7), SSIM 0.965, 7.3 s | 2: 28.2, 3: 31.7, 4: 32.8, 6: 31.4 dB |
| 7 (0.875) | 34.2 dB (worst 22.6), SSIM 0.964, 9.7 s | 31.3 dB (worst 22.5), SSIM 0.947, 8.5 s | 2: 23.3, 3: 28.4, 4: 30.7, 5: 31.3, 7: 30.0 dB |
| 8 (1) | 27.8 dB (worst 17.8), SSIM 0.930, 10.9 s | 26.8 dB (worst 17.7), SSIM 0.917, 9.7 s | 2: 20.2, 3: 23.5, 4: 25.7, 5: 26.6, 6: 26.9, 8: 26.1 dB |

- **It saves 1.1 s** at any strength: 13% of an image at 0.75.
- **The step to skip is the next to last**, the same step 7 of the schedule as in text to image, or the one before it, which is as good. The first ones cost the most: skipping the second changes the picture.
- **The loss** is 1 dB at 8 steps, 3 at 7, 4.6 at 6 and 6.5 at 5: the fewer the steps, the more one weighs. But it starts from closer to the exact image: at 6 steps ConvRot with the skip (32.9 dB) is still closer than ConvRot alone at 8 (27.8 dB). By eye, at 6 and 8 steps the pictures keep their composition, text and detail.
- **Recommended** for a later version, from 6 steps up, as one more choice of the performance mode. Below that, 1.1 s does not seem worth it.

### On the laptop

RTX 3060 Laptop 6 GB, 24 GB of RAM, Windows 11, December 12, 2026, 5.5 GiB of VRAM and 8 of RAM. The original ran on the same laptop with its weights read from disk (`--runtime disk`, [references.md](references.md#the-original-on-the-laptop)), earlier that day and without control of its starting temperature. Each of our images started with the GPU at 60 °C (`--start-temp 60`); it warms to 67–78 °C while it runs. NVIDIA's *CUDA - Sysmem Fallback Policy* was set to *Prefer No Sysmem Fallback*. **Exact mode: 4 of 4 images identical to the original.**

| Image | Strength | Original, from disk | Exact | Performance (ConvRot) | Performance against exact |
|---|---|---|---|---|---|
| 1024² | 0.5 | 154 s | 21.8 s, the first image | 14.5 s, the first image | 42.6 dB |
| 1024² | 0.75 | 171 s | 19.9 s | 10.8 s | 40.5 dB |
| 512² | 0.6 | 138 s | 12.6 s | 7.3 s | 41.0 dB |
| 1344×768 | 0.6 | 145 s | 19.6 s | 11.8 s | 39.5 dB |

Every row but the second encodes a new prompt; the second finds its input image encoded too. The images peaked at 7.6 of the 8 GiB of RAM at most, and took 6 to 22% less than planned.

**What the changes of December 12 gave here.** The same images were made that morning with the code before them, also from 60 °C; their pixels are the same in both modes. One run each:

- image to image in performance mode: 0.3 to 1.8 s less. With the input image already encoded, 12.5 s became 10.8, and a new prompt on it 14.0 became 12.8 (the mean of two);
- image to image in exact mode: from 1 s less to 1.2 more;
- text to image: no clear gain. In performance mode at 4 / 6 GiB, 17.2 and 16.5 s became 17.2 and 15.8; in exact mode at 5.5 / 8, 34.2 and 28.9 became 33.9 and 29.8.

2048² at 0.6 took 66 s in performance mode (one image, its first, before those changes and before the starting temperature was controlled); the original was not run at that size, so its pixels are not compared here.

From the page, before those changes, at its own budget (4 GiB of VRAM, 7.5 of RAM), 1024² at 0.75 took 31.9 s in exact mode (the server's first image, 27 planned), and 14.4 s in performance mode with a new prompt each time.

That check found a fault of the planner: after an exact image, the performance mode stayed on the exact weights at 0.75, at 21 s an image, because one image of six steps did not pay for the change of weights. Now the choice counts a quarter of that cost ([performance.md](performance.md#how-the-planner-chooses)). Checked on the VAST with a new prompt each time: 25.9 s in exact mode, then 19.6 s in performance mode with the change, then 10.9 s. On the laptop, each from 60 °C: 26.8 s, then 19.0 s with the change, then 12.9 and 12.6 s. At low strength, where ConvRot saves little, the mode may still keep the exact weights.
