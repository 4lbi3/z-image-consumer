# Image to image: the VAST, December 11, 2026, and the laptop, December 12

Results of `tools/img2img_check.py` ([docs/img2img.md](../../img2img.md)): per image, the request, the profile that ran, the pixels' SHA-256, seconds, memory and, against the original, `same` and `psnr`.

- `reference*.json`: the original, diffusers' `ZImageImg2ImgPipeline`.
- `ours-VRAM*.json`: the exact mode, with 16 GiB of RAM unless the name says 8.
- `warm-VRAM.json`: the performance mode with 8 GiB of RAM, ConvRot's graph loaded first.
- `laptop-*.json`: the same on the laptop; `laptop-reference.json` is the original with `--runtime disk`. `laptop-warm-5.5-2048.json` has no original to compare with.
