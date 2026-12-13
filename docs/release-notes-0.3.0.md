# Release notes: 0.3.0

December 2026. What changed since [0.2.0](release-notes-0.2.0.md). No new download: image to image uses the models already installed.

## What is new

- **Image to image.** The result starts from an image of yours instead of pure noise, and a strength says how much may change. On the page it has its own tab, *Image to image*: choose, drop or paste an image, or press *Start from this image* under a result. On the command line: `generate "…" --image photo.jpg --strength 0.75`. The reference is diffusers' `ZImageImg2ImgPipeline`, and the exact mode gives its bits on the same GPU ([img2img.md](img2img.md)).
- **More VRAM no longer makes a 1024² image slower** (from 3 to 5.5 GiB the exact mode takes the same time within 1%; at 2048² more VRAM is faster). The blocks that stay in VRAM now arrive during the first step, while the GPU computes, instead of before it. On a desktop RTX 3060 it is faster at every budget from 3 to 5.5 GiB, text to image too: at 5.5 GiB, 1.4 s less in performance mode and 0.8 in exact mode ([numbers](img2img.md#more-vram-was-slower)). On the laptop text to image takes about the same as before ([numbers](img2img.md#on-the-laptop)).
- **The input image**: JPEG, PNG, WebP or BMP (up to 64 MB from the page). One above 8.4 megapixels is reduced as it is read. The size proposed is up to one megapixel: of the sizes around the picture's own on the grid of 16, the nearest to its proportions ([details](img2img.md#the-input-image)).
- **A result's settings ask for its image.** *Use these settings* on an image to image result expects the image it started from, and says so when another one is chosen, or none.
- **An input image is encoded once.** Its encoding is kept in RAM for the last four images, so another prompt, seed or strength on the same image skips the encoder: the same bits, 0.34 s less at 1024² and 2.2 s at 2048² on the desktop card. On the laptop the first image on an input takes 14.5 s at 1024² and strength 0.5, and a new prompt on it 12.8 s at strength 0.75, in performance mode at 5.5 GiB of VRAM and 8 of RAM.

## What changed in the performance mode

- **The FP8 text encoder beside ConvRot** is chosen only when it saves enough time to pay its whole loss. It made images farther from the exact ones (24.4 dB against 27.0 on average over 14) for about 1 s ([performance.md](performance.md#beside-convrot)). It concerns only installs that added the FP8 text encoder: the performance pack does not include it.
- **A change to ConvRot's weights** counts a quarter in the choice, as its compile does. After an exact image, one image to image request did not pay for the change, and the performance mode stayed on the exact weights, image after image.

## Fixed

- **`models` as a link.** With the models directory a symbolic link or a junction, the engine never trusted the compile that the Models panel had made, so the warm-up at start was skipped and the first ConvRot image was priced as if nothing had been compiled.
- **The decode of a group of images** is planned with what every image of the group holds in VRAM until its turn, 6 MiB each at 1024² with prompts of 512 tokens. Near a limit of the budget, the decode of a large group could put 0.5 GiB more in RAM than planned.
- **A change to the original's weights, when they are the only ones left,** is planned as a change: its time counts, and the RAM of the runtime that goes does not.

## Known limits

Those of [0.2.0](release-notes-0.2.0.md#known-limits) still hold. New ones:

- **One input image, one image at a time.** No inpainting, no ControlNet, no groups: several seeds run one after the other.
- **A large input image may wait.** While an image is being made, the server reads another input image only if it fits the RAM that image's plan leaves. Otherwise it is read when the image is done. WebP needs the most: four times the RAM of its pixels, where most JPEGs need twice. Until the server has it, the page has no input image: after a reload meanwhile, choose it again.
- **Queued images keep their input image.** The server holds the last four in RAM, and beside them those of the jobs still in the queue, 32 MiB each at most. The plan counts them.
- **The size proposed crops a little.** A size farther on the grid may have the exact proportions: 2048×304 is proposed for a 4000×600 panorama, and 1920×288 would not crop it.
- **Formats not read**: GIF, HEIC, AVIF, TIFF and raw files, and a PNG with more than 2 MiB of text in it. Above 50 megapixels only a JPEG is read, up to 178. 16-bit grayscale is reduced to 8 bits.
- **The input image is not in the PNG.** The PNG records the strength and the SHA-256 of the input's pixels after the crop and the resize. The server keeps input images in memory only: after a restart the page asks for the image again.
- **A large group's RAM** can pass its plan: eight 1024² images peaked up to 0.44 GiB above the planned RAM, once 0.03 GiB above the budget (10.03 of 10), on Linux, after other groups in the same process.
- **The strength has eight stops.** With 8 steps, only the multiples of 1/8 differ.
- **The step cache is not used** for image to image. It was measured: it would save 1.1 s ([img2img.md](img2img.md#the-step-cache-measured-only)).
- **ConvRot at 2048²** takes 6 to 10 s longer than planned on the VAST.
- **The original's times on the laptop** were taken without control of the GPU's starting temperature; ours start at 60 °C.

## Upgrading from 0.2.0

`git pull`, then `uv sync --inexact`, or run `install.bat` again. The models, the machine profile and the compiled graph are kept.
