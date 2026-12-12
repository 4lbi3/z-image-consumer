# Image to image: the VAST, December 11, 2026, and the laptop, December 12

Results of `tools/img2img_check.py` ([docs/img2img.md](../../img2img.md)): per image, the request, the profile that ran, the pixels' SHA-256, seconds, memory and, against the original, `same` and `psnr`.

- `reference*.json`: the original, diffusers' `ZImageImg2ImgPipeline`.
- `ours-VRAM*.json`: the exact mode, with 16 GiB of RAM unless the name says 8.
- `warm-VRAM.json`: the performance mode with 8 GiB of RAM, ConvRot's graph loaded first.
- `laptop-*.json`: the same on the laptop; `laptop-reference.json` is the original with `--runtime disk`. `laptop-warm-5.5-2048.json` has no original to compare with. `laptop-5.5-ram-8.json`, `laptop-warm-5.5.json` and `laptop-switch.json` record the GPU's temperature at the start and the end of each image (`gpu_celsius`).
- `laptop-switch.json`: one process, a new prompt each time: an exact image, then three in performance mode; then text to image, two in performance mode at 4 / 6 GiB and two exact ones at 5.5 / 8, whose pixels are the original's (`same_as_…`).
- `laptop-before/`: those last three with the code before the changes of December 12 (the input image encoded once, the resident blocks during the first step).
- `vast-speed/`: the VAST, December 12, the input image encoded once and the resident blocks arriving during the first step:
  - `budgets.json`: `code` is `before` or `after` that change; a row of VRAM budgets, a new prompt at every image (`tools/img2img_speed.py budgets`; `image`: false is text to image).
  - `encoded.json`: each image with the encoding kept and without it.
  - `exact.json`: the exact mode against the original, at 5.5 and 3 GiB.
  - `lossless.json`: the exact mode with the lossless transformer, on another RTX 3060.
  - `circuits.json`: every profile forced, by `transformer-text encoder` (`-exact-2048`, `-tiles-2048`: the decode at 2048²).
  - `api.json`: the same through the server.
  - `step-cache.json`: ConvRot with each step skipped in turn; not in the product.
