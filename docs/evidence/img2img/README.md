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
- `vast-review/`: the VAST, December 12, after the fixes of 0.3.0's external reviews, 8 GiB of RAM unless noted. `exact.json`, `limits.json` and `groups.json` are with the code after the second one:
  - `reference.json`: the original, run again; `exact.json`: the exact mode against it, by transformer and GiB of VRAM.
  - `encoder.json`: the VAE encoder alone, the original's output and ours at each VRAM limit (`tools/img2img_check.py encoder`). `device_peak_MiB` counts the tensors of the encode, sampled at each operation.
  - `encoded.json`: each image from its own encoding and from the one that another seed left (`tools/img2img_speed.py encoded`).
  - `limits.json`: pairs of the planner's figure and the run's, for the encode and the decode, with 14 GiB of RAM (`tools/img2img_check.py limits`). `gpu_peak_GiB` is PyTorch's count, which includes a decode's workspace placed in host RAM: that is why it can pass the budget.
  - `groups.json`: the decode of text to image groups of 1, 2 and 8 images of 1024² with prompts of 512 tokens, 10 GiB of RAM, at two budgets 1 MiB apart, the ones between which 512 MiB go to host RAM (`tools/img2img_check.py groups`): pairs of the planner's figure and the run's. `live_MiB` is what the allocator held at the first decode beside the VAE and its input. `pixels`: each image has the same pixels at every budget and group size. The RAM peaks are up to 0.44 GiB above the plan's, and one, 10.03 GiB, above the budget: several groups had run in the process.
