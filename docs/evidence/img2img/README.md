# Image to image on the VAST, December 11, 2026

Results of `tools/img2img_check.py` ([docs/img2img.md](../../img2img.md)): per image, the request, the profile that ran, the pixels' SHA-256, seconds, memory and, against the original, `same` and `psnr`.

- `reference*.json`: the original, diffusers' `ZImageImg2ImgPipeline`.
- `ours-VRAM*.json`: the exact mode, with 16 GiB of RAM unless the name says 8.
- `warm-VRAM.json`: the performance mode with 8 GiB of RAM, ConvRot's graph loaded first.
