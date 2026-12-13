# z-image-consumer

**Z-Image-Turbo, a 6-billion-parameter image model, on a 6 GB laptop GPU.** The same image as the original pipeline, bit for bit, or a 1024² image in about 15 seconds.

<table>
<tr><td width="25%"><img src="docs/images/gallery-20261208-052148-42.jpg" width="100%" alt="A hummingbird beside a red trumpet flower"></td><td width="25%"><img src="docs/images/gallery-20261208-052210-42.jpg" width="100%" alt="A Mediterranean hillside street at golden hour"></td><td width="25%"><img src="docs/images/gallery-20261208-052231-42.jpg" width="100%" alt="A small robot barista making latte art"></td><td width="25%"><img src="docs/images/gallery-20261208-052253-42.jpg" width="100%" alt="A misty pine forest with a cabin by a lake"></td></tr>
</table>
<sub>Made on a laptop with an RTX 3060 Laptop GPU (6 GB), in the performance mode (ConvRot, step 7 reused, FP8 text encoder), 1024², with a budget of 4 GiB of VRAM and 6 GiB of RAM: 14.8–15.1 s each, from the request to the PNG. In the laptop budgets checked since, the planner keeps the original text encoder beside ConvRot: about 1 s more, and closer to the exact image ([27.0 against 24.4 dB](docs/performance.md#beside-convrot)). More in the <a href="#gallery">gallery</a>.</sub>

[Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)'s transformer alone is 12.3 GB in bf16: it does not fit a 6 GB card, and leaves no room on a 12 GB one. z-image-consumer streams it from the SSD, block by block, while the GPU computes, and lets you choose what you want from it:

| | **Exact mode** | **Performance mode** |
|---|---|---|
| The image | The original pipeline's, **bit for bit**, on the same GPU (checked on RTX 3060s) | A close variant (27.0 dB from the exact image, mean of 14 images on the laptop; 25.5 dB over an earlier set of 8), labelled *Approximate* |
| 1024² on the 6 GB laptop | 32–37 s, **nearly 6× faster** than the original with diffusers' offload to disk (37 s against 213 s) | **about 15 s** (up to 19 s in long runs) |
| Models to download | 32.8 GB | 14.4 GB |

**You decide how much memory it may take.** Pick a preset, or move two sliders for VRAM and RAM. Before anything runs, the planner shows how it will fit and how long it should take; a request that cannot fit is refused before it starts, with the least it needs. In the exact mode a tight budget costs time, never bits.

**No terminal on Windows.** Download the zip, double-click `install.bat`, then `start.bat`: the page opens in the browser, and its Models panel downloads only the mode you want (the performance mode also installs Triton there, then asks for a restart) ([installation](#installation)).

**Everything can be checked.** Every PNG records its request, what ran, the time and the SHA-256 of its pixels, to compare with a run of the original. The figures below come with their measurements and logs in [docs/evidence](docs/evidence/).

> Version 0.3.0, December 2026: **image to image**, in both modes. Start from an image of yours and choose how much may change; the exact mode gives the bits of diffusers' own image to image pipeline ([docs](docs/img2img.md)). What changed: [release notes](docs/release-notes-0.3.0.md) ([0.2.0](docs/release-notes-0.2.0.md)); what it does not do yet: [known limits](docs/release-notes-0.3.0.md#known-limits).

## Highlights, in detail

Measured on the target, a laptop with an RTX 3060 Laptop GPU (6 GB) and 24 GB of RAM, on Windows 11.

- **Bit-exact on a 6 GB card.** The exact mode gives the original diffusers pipeline's image bit for bit on the same GPU: 109 intermediate tensors, the pixels and the PNG file are identical ([how](#how-exact-is-verified)). It is also **5–7 times faster** than the original run with diffusers' own offload: 37 s instead of 213 s for a 1024² image.
- **Fast when the bits do not matter.** The performance mode runs Comfy-Org's int8 ConvRot transformer, compiled with `torch.compile` and Triton, and reuses one of the 8 steps:
  - a 1024² image takes about 15 s on the laptop with only 4 GiB of VRAM and 6 GiB of RAM, against 31–42 s exact, and 12–13 s on a desktop RTX 3060. In a long run on the laptop it slowed to about 19 s, a slowdown not yet isolated that fits a hot GPU's lower clocks;
  - the image stays a close variant of the exact one: 27.0 dB on average over 14 images at 1024² on the laptop, at 15.5 s each (median); 25.5 dB over an earlier set of 8, where FP8 weights get 23.7 dB ([performance](docs/performance.md#beside-convrot));
  - one compiled graph serves every size and every prompt up to 512 tokens. It is compiled once, while the performance mode installs (about 47 s on the laptop); after that no image compiles. The server warms it up as it starts (about 4 s), so the first image takes 18.0 s against 15.1 s for the next ones ([warm-up](docs/evidence/warm-up/README.md)).
- **Image to image.** Start from a photo or from a result, and choose how much may change. In exact mode, 4 of 4 images on the laptop are diffusers' own image to image pipeline's bit for bit. At 1024², with 6 of the 8 steps, a new prompt on the same image takes about 13 s on the laptop in performance mode; in exact mode an image takes about 20 s once its prompt is encoded. Both with 5.5 GiB of VRAM and 8 of RAM ([image to image](docs/img2img.md)).
- **You set the budget; the planner keeps to it.** Before anything runs, the planner chooses how to fit and predicts the time and the memory peaks ([budget](docs/budget.md)):
  - **time:** how close it comes depends on the run ([performance](docs/performance.md#how-close-the-planned-time-comes)). With prompts of 15 to 500 tokens, warm images took a median 4% less than planned on the VAST (58 images) and 18% more on the laptop (41 images, in runs that slowed down as they went);
  - **RAM:** every image of the sequences measured after the release's held-memory changes (the laptop and the VAST at 5.5 / 8 and 4 / 6 GiB, the server's four 1024² images at 4 / 6) peaked within its budget, as the process's working set on Windows ([what the figures measure](docs/performance.md#host-ram-what-the-figures-measure), [ram-peak](docs/evidence/ram-peak/README.md)).
- **No silent loss of quality.** The exact mode never trades bits. The performance mode takes an approximation only when it saves enough time, labels the image *Approximate*, and says what it gave up.
- **Models that download themselves.** The page's Models panel downloads only the mode you want: 14.4 GB for the performance mode, 32.8 GB for the exact one. Downloads resume, every file is checked against a pinned digest, and Verify and Repair fix a damaged file without downloading the rest ([models](docs/models.md)).
- **More from the same weights.** A lossless DF11 copy of the transformer (8.3 GB instead of 12.3) decodes on the GPU into the same bytes. Groups of images read each streamed block once per step for the whole group: eight 512² images are estimated at 60 s instead of 289 s ([release notes](docs/release-notes-0.2.0.md#what-is-new)).
- **Tested against its own past bugs.** About 860 tests run on the CPU, and 443 negative controls (436 on Windows) each bring back a past bug to show its test catches it. 0.2.0 went through an internal review and ten rounds of external review; every P1 and P2 finding is fixed or listed in its [known limits](docs/release-notes-0.2.0.md#known-limits). Two external reviews of 0.3.0's candidates found four P1 and eleven P2. Each is fixed, those in the code with a test and a negative control, or is among the [known limits](docs/release-notes-0.3.0.md#known-limits). The fixes of the second have not been reviewed from outside.

## What it does

The reference is the unmodified diffusers `ZImagePipeline` (diffusers 0.43.0, bf16, 8 steps, guidance 0). Its bf16 transformer alone is 12.3 GB, so it does not fit a 6 GB card, and leaves no room on a 12 GB one. z-image-consumer runs the same pipeline with its own runtime underneath:

- **Weights streamed from the checkpoint files.** A loader thread reads each transformer block from disk into pinned RAM, then copies it to the GPU on a separate CUDA stream while the previous block computes.
- **Exact caches.** An optional pinned RAM cache keeps chosen blocks to skip the disk. A prompt cache keeps text encoder outputs.
- **A planned exact VAE decode.** The decoder runs op by op with the same kernels. Before each op the decoder places its tensors: cuDNN's workspace stays in VRAM when it fits, and goes to mapped host RAM when even alone it does not (slower, still exact). This gives bit-identical full-frame decodes at any resolution, even with a fraction of the VRAM the decoder normally needs.
- **A budget planner.** You give a VRAM budget and a RAM budget. The planner chooses the configuration and predicts memory peaks and time before anything runs, from a profile of your machine measured by `tools/calibrate.py`.
- **A command line and a local web UI.** A compact request panel: budget presets, with the sliders under Advanced settings, and the planner's estimate updated as the request changes. The runtime stays loaded between images, with its caches.

Two modes:

- **Exact**: bit-identical to the original on the same GPU, under any budget that fits. Tight budgets cost time, never bits.
- **Performance**: before each image the planner may choose ConvRot's int8 transformer (compiled with `torch.compile`; it needs Triton, which the page installs), the step cache (step 7 reuses step 6's result), FP8 weights, and the tiled VAE decode of diffusers. A choice that changes the image is taken only when it saves enough time, or when the request would not fit otherwise. When nothing is worth it, the image is exact. Its models are a 14.4 GB download with no original weights: someone who never uses the exact mode never downloads its 33 GB.

## Gallery

Images made with the web UI on the target laptop (RTX 3060 Laptop 6 GB), seed 42. Under each:
its prompt, abridged; size and mode; the VRAM / RAM budget; the time from the request to the
PNG in the running server (the first image of a process also builds the runtime, a few
seconds). The PNGs record all of it. The planner's estimate was within 5% of each time but the
fox's, the first image of its process (39 s planned, 44 s taken). The copies here are reduced JPEGs.
The performance mode of 0.2.0 (ConvRot, step 7 reused, FP8 text encoder) made the four images at the
[top](#z-image-consumer), 14.8–15.1 s each at 1024² and 4 / 6 GiB; at that budget today's planner keeps the original text encoder, for about 1 s more; the FP8 images below come
from 0.1.0's performance mode, which 0.2.0 still uses when ConvRot is not installed.

<table>
<tr><td width="25%" valign="top"><img src="docs/images/gallery-20261206-064532-42.jpg" width="100%" alt=""><br><sub><i>a red fox in fresh snow at dawn</i><br>1024² · exact<br>budget 5.5 / 7.5 GiB · <b>43.8 s</b></sub></td><td width="25%" valign="top"><img src="docs/images/gallery-20261206-065458-42.jpg" width="100%" alt=""><br><sub><i>Ritratto digitale di un samurai con armatura tecnologica…</i><br>1024² · exact<br>budget 5.5 / 7.5 GiB · <b>33.3 s</b></sub></td><td width="25%" valign="top"><img src="docs/images/gallery-20261206-065358-42.jpg" width="100%" alt=""><br><sub><i>Illustrazione 3D morbida e colorata di un piccolo robot…</i><br>1024² · exact<br>budget 5.5 / 7.5 GiB · <b>33.4 s</b></sub></td><td width="25%" valign="top"><img src="docs/images/gallery-20261206-070411-42.jpg" width="100%" alt=""><br><sub><i>Render 3D fotorealistico di un fucile al plasma futuristico con…</i><br>1536² · exact<br>budget 5.5 / 7.5 GiB · <b>70.4 s</b></sub></td></tr>
<tr><td width="25%" valign="top"><img src="docs/images/gallery-20261206-070558-42.jpg" width="100%" alt=""><br><sub><i>Asset per videogioco in vista isometrica di una fucina…</i><br>1024² · performance (FP8)<br>budget 5.5 / 7.5 GiB · <b>29.1 s</b></sub></td><td width="25%" valign="top"><img src="docs/images/gallery-20261206-071225-42.jpg" width="100%" alt=""><br><sub><i>Asset 3D low poly di un golem di pietra con cristalli viola…</i><br>1024² · performance (FP8)<br>budget 4 / 6 GiB · <b>28.3 s</b></sub></td><td width="25%" valign="top"><img src="docs/images/gallery-20261206-070737-42.jpg" width="100%" alt=""><br><sub><i>Sprite in pixel art 32x32 di un piccolo slime verde con corona…</i><br>512² · performance (FP8)<br>budget 5.5 / 7.5 GiB · <b>11.3 s</b></sub></td><td width="25%" valign="top"><img src="docs/images/gallery-20261206-071400-42.jpg" width="100%" alt=""><br><sub><i>Render 3D stilizzato di una strega giovane con cappello a punta…</i><br>512² · performance (FP8)<br>budget 4 / 6 GiB · <b>11.8 s</b></sub></td></tr>
<tr><td width="25%" valign="top"><img src="docs/images/gallery-20261206-072036-42.jpg" width="100%" alt=""><br><sub><i>A surreal editorial photograph of a glass greenhouse floating…</i><br>512² · performance (FP8)<br>budget 4 / 6 GiB · <b>11.7 s</b></sub></td><td width="25%" valign="top"><img src="docs/images/gallery-20261206-072059-42.jpg" width="100%" alt=""><br><sub><i>A cozy editorial gouache illustration of a small alpine cabin…</i><br>512² · performance (FP8)<br>budget 4 / 6 GiB · <b>12.3 s</b></sub></td><td width="25%" valign="top"><img src="docs/images/gallery-20261206-072251-42.jpg" width="100%" alt=""><br><sub><i>A high-quality studio photograph of a pug intently playing…</i><br>512² · performance (FP8)<br>budget 4 / 6 GiB · <b>11.8 s</b></sub></td><td width="25%" valign="top"><img src="docs/images/gallery-20261206-072317-42.jpg" width="100%" alt=""><br><sub><i>A professional-grade action shot of a penguin riding a roller…</i><br>512² · performance (FP8)<br>budget 4 / 6 GiB · <b>11.9 s</b></sub></td></tr>
</table>

The exact images come from the exact mode, the one checked bit for bit against the original
([how](#how-exact-is-verified)); these images themselves were not compared one by one. The
performance images are a close variant ([exact against performance](#exact-against-performance)).

## Requirements

- **GPU:** an NVIDIA card with at least 6 GB of VRAM, Turing (RTX 20) or newer. The pinned PyTorch is built for CUDA 13.2, which dropped Maxwell, Pascal and Volta (GTX 900, GTX 10, Titan V): those cards cannot run it. The model computes in bf16, native from Ampere (RTX 30) on; on Turing it is emulated, slower and untested.
- **Validated on two GPUs**, both RTX 3060 (Ampere, sm_86):
  - an RTX 3060 Laptop 6 GB on Windows 11, the target: the exact checks against the original run on the same laptop, and every time below;
  - an RTX 3060 12 GB desktop card on Linux (a rented VAST machine): the large exact corpus, the budget matrices and the decoder matrix.

  Bits match the original only on the same GPU model (see [How "exact" is verified](#how-exact-is-verified)); other GPUs should work, but nobody has checked them. `python -m zimage_consumer check` (installation step 3) tells before the download.
- **Driver:** recent enough for CUDA 13.2. Tested with 595.79 on Windows and 595.91 on Linux. The CUDA libraries come with PyTorch, so no CUDA toolkit is needed.
- **RAM:** 6–12 GB free, depending on the mode, the size and the budget. The performance mode makes a 1024² image within a 6 GiB budget.
- **Disk:** on an SSD, the Python environment (5.5 GB) and the models of the modes you use: 14.5 GB for the performance mode, 20.5 GB for the exact one, about 27 GB for both (they share the text encoder and the base files). A download needs some room more while it runs: the 6.2 GB Comfy-Org file until its import, or one 10 GB float32 shard of the exact transformer at a time. The page checks the disk before it starts. The optional FP8 weights take 10.6 GB more.
- **Software:** [uv](https://docs.astral.sh/uv/) (`install.bat` installs it), and [git](https://git-scm.com/) to clone the repository (not needed with the zip). uv installs Python 3.12 and every package at the versions pinned in `uv.lock`: torch 2.15, diffusers 0.43.0, transformers 5.26.

## Installation

**On Windows, without a terminal:** download the source code (on GitHub, **Code → Download
ZIP**, or the zip of a release), extract it to a folder on an SSD, and double-click
**`install.bat`**. It installs the program and its page only: uv (after asking, if it is
missing), the Python environment, and the check of the GPU. Then start the program with
**`start.bat`** (see [Starting](#starting)): the page opens on its **Models** panel, where you
download the models of the mode you want, with a progress bar, and measure this computer
([docs/models.md](docs/models.md)). The steps below do the same from a terminal.

Otherwise, the commands are the same on Windows (PowerShell) and Linux. Run them in a terminal.

**1. Install uv**, if you do not have it, then open a new terminal:

```powershell
# Windows
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

```sh
# Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**2. Get the code and its environment.** `uv sync --inexact` installs about 5.5 GB of packages, most of them PyTorch and its CUDA libraries.

```sh
git clone https://github.com/4lbi3/z-image-consumer.git
cd z-image-consumer
uv sync --inexact
```

`--inexact` keeps packages the lock does not list: Triton, which the Models panel installs for the ConvRot transformer, is one of them (a plain `uv sync` removes it).

The page's Models panel ([docs/models.md](docs/models.md)) does steps 4 to 6 per mode: it downloads a pack, measures this computer ("Measure now"), converts the optional FP8 weights (listed per component, below the packs), and installs and checks Triton for the ConvRot transformer, then compiles ConvRot for this GPU (about a minute, once, so that no image pays it); restart the server after the Triton install. From the command line, `uv run python -m zimage_consumer models install pack:exact` (or `pack:performance`) replaces step 4 only: step 5 is still needed, and Triton is installed from the page. Once Triton is checked, `pack:performance` also compiles ConvRot for this GPU, as `uv run python -m zimage_consumer models compile` does. For the performance mode alone, `pack:performance` downloads 14.4 GB (Comfy-Org's ConvRot transformer and the bf16 text encoder). The FP8 weights of step 6 are an optional extra that no pack installs.

**3. Check this computer** before downloading about 33 GB. This needs no weights: it says whether this PyTorch build has kernels for your GPU's architecture, whether the GPU computes bf16 natively, whether it is one of the validated GPUs, and whether the disk has room (an interrupted download counts what it already holds). Exit status 1 when it cannot run.

```sh
uv run python -m zimage_consumer check
```

**4. Download the weights** into `models/Z-Image-Turbo`. This is about 33 GB from Hugging Face (the transformer comes in float32). The tool:
- runs the check above first, and stops if this computer cannot run the model;
- pins the model at a fixed revision and checks every file against the Hub: the SHA-256 for the files stored in Git LFS (the weights), the git blob id for the ordinary files (configs, tokenizer);
- converts the transformer from float32 to bf16, with the same cast the pipeline does when it loads.

If it stops, run it again: a file is skipped only if it is there with the recorded size and SHA-256; anything else is fetched again.

```sh
uv run python tools/fetch_weights.py models/Z-Image-Turbo
```

**5. Measure this computer.** This writes `profile.json` and takes about two minutes. The planner uses it to know your disk, PCIe and GPU speeds. Run it again if the hardware changes.

```sh
uv run python tools/calibrate.py models/Z-Image-Turbo profile.json
```

This reads the bf16 transformer in `models/Z-Image-Turbo/transformer` and makes one real image in the exact mode. With only the performance pack installed that directory holds no shards: read the ConvRot transformer instead and skip the real image, as the page does:

```sh
uv run python tools/calibrate.py models/Z-Image-Turbo profile.json --disk-dir models/Z-Image-Turbo-convrot/transformer --quick
```

**6. Optional: FP8 weights for the performance mode.** These take 10 GB more. They are its fallback when Triton is missing (no ConvRot): without ConvRot or FP8, the performance mode can only choose the step cache and the tiled decode. A component is offered only once its conversion is complete; an interrupted one is ignored, and exact mode never needs it.

```sh
uv run python tools/convert_fp8.py models/Z-Image-Turbo models/Z-Image-Turbo-fp8 --component transformer
uv run python tools/convert_fp8.py models/Z-Image-Turbo models/Z-Image-Turbo-fp8 --component text_encoder
```

## Starting

**On Windows, without a terminal:** double-click **`start.bat`**. It starts the web UI and opens
the page in the browser. Close its window to stop it. If another program already uses port
7860 (another web UI for image generation, for example), `start.bat` says so: start it from a
terminal, or from a shortcut, with another port: `start.bat --port 7861`.

Otherwise, run these from the `z-image-consumer` folder.

### Web UI

```sh
uv run python -m zimage_consumer serve --open
```

The page opens at http://127.0.0.1:7860 (`--port` for another), and only this computer can
reach it. In the page:
- write a prompt, choose the mode and the size;
- to start from an image, open the **Image to image** tab, choose, drop or paste one, and set how much may change;
- check the estimated time above **Generate**: the planner's, before anything runs;
- press **Generate** (or Ctrl+Enter).

The first image also loads the runtime, so it takes a few seconds more. In the performance mode with ConvRot, ConvRot's compiled blocks were compiled when the mode was installed, once for every size and prompt; the server loads them from the disk and runs them once in the background as it starts (the page says "warming up ConvRot…" for about 3 s, and an image asked for meanwhile waits for it). This holds from the first start after installing. After upgrading from an earlier 0.2.0 build, run `models compile` (or let the first image do it) to record what the warm-up needs; until then the first image loads the blocks itself, about 7 s more on the laptop. If that compile was skipped or failed, or after a PyTorch or Triton upgrade, the first image compiles them instead, about 8–10 s more (the Models panel offers to compile them again). The page's estimate includes it. Stop the server with Ctrl+C in the terminal.

![The web UI on the laptop](docs/images/ui-page.png)

- **Left, the request.** Short enough to see whole on the laptop's screen: the prompt, the
  mode (*Exact* or *Performance*), the size (presets, or *Custom*), and one line for the budget.
- **Budget.** A preset of VRAM and RAM for the whole process: *Balanced* by default (on the
  laptop 4.0 GiB of VRAM and 6.0 of RAM, room left for other programs), *Fastest* (all that is
  free now) or *Lightest* (the least this size needs). When *Fastest* would save time, a
  button beside the line says how much.
- **Estimated time and Generate**, pinned at the bottom of the panel. The time comes with
  *Bit-exact* or *Approximate*, and says when it includes a one-time compile. A request that
  cannot fit is refused before running, with a button that sets the budget it needs.
- **Right, the image.** The newest image, or the one picked in the history below. While an
  image is made, the bar shows the step and the time against the estimate; *Cancel* stops
  it. More requests wait in a queue.
- **Under the image.** Its prompt, size, seed, mode, the time taken against the planned,
  the budgets, and the SHA-256 of its pixels (click to copy: the value to compare with a run
  of the original). *Use these settings* puts them back in the form; *Open PNG* opens the
  file, with all of it in its metadata.

**Advanced settings**, closed by default, holds the rest: the seed, with a dice and a new
seed for each image; any size in multiples of 16 from 256 to 2048; the presets and the two
sliders, with what the device has, what is free and the least this size needs (moving one
makes the budget *Custom*); and the planner's whole answer: the time and its parts, the
VRAM and RAM peaks against the budgets, what it keeps where, whether the time goes to
computing or to reading weights from the disk, and in the performance mode the profile it
chose and what it gives up.

<img src="docs/images/ui-advanced.png" alt="The request panel with Advanced settings open" width="410">

The page shows the GPU's model but no computer name: the machine profile's name, often the
computer's, is only in a tooltip of Advanced settings. Both screenshots come from
`tools/ui_screenshots.py`, which runs the page on the planner alone with the laptop's
calibrated profile ([docs/ui.md](docs/ui.md#looking-at-the-page-without-a-gpu)).

### Command line

```sh
uv run python -m zimage_consumer generate "a red fox in fresh snow at dawn"
uv run python -m zimage_consumer generate "a red fox in fresh snow at dawn" --size 1344x768 --seed 1 2 3 --vram 4 --ram 8
uv run python -m zimage_consumer generate --prompt-file prompt.txt --mode performance
uv run python -m zimage_consumer generate "a fox in fresh snow at night" --image photo.jpg --strength 0.75
uv run python -m zimage_consumer generate "a red fox in fresh snow at dawn" --size 2048x2048 --plan-only
```

| Option | Meaning |
|---|---|
| `--size WxH` | Multiples of 16, from 256 to 2048 (default 1024x1024) |
| `--seed N ...` | One image per seed (default 42) |
| `--vram`, `--ram` | Budgets in GiB for the whole process. Without them: what is free now, less a margin |
| `--mode` | `exact` (default) or `performance` |
| `--plan-only` | Print the plan (configuration, memory, time) and stop |
| `--prompt-file` | Read the prompt from a UTF-8 file. Use it for prompts in non-Latin scripts on Windows |
| `--image`, `--strength` | Image to image: start from this image; the strength, above 0 and at most 1, is how much may change (0.75 if not given) |

The PNGs go to `outputs/`. Each PNG records its request, the profile that ran and the SHA-256 of its pixels. If a request does not fit the budgets, the program says what it needs. More in [docs/ui.md](docs/ui.md).

## How "exact" is verified

`tools/capture.py` records, with shape, dtype and SHA-256, 109 tensors at fixed points of each run, for a 1024² image:

- the prompt tokens and the 36 hidden states of the text encoder, and the prompt embeddings;
- the initial latents;
- at every one of the 8 steps: the timestep, the transformer's input and output, and the latents after the scheduler;
- at the first step, the output of every transformer block (2 noise refiners, 2 context refiners, 30 layers);
- the VAE decode's input and output, and the 8-bit RGB image.

Tensors inside a block, and the blocks of steps 2 to 8, are not recorded: a difference there shows up in the step's output. `tools/compare_runs.py` compares a run with a reference run of the original pipeline on the same GPU. It passes only if every expected image is there with every recorded tensor equal (the last text encoder state, which the pipeline does not use, is the one the consumer runtime does not compute), the same RGB pixels and the same PNG file, every expected refusal is a refusal, and nothing else is in the run.

Results on the RTX 3060 12 GB (Linux):

- 40 of 40 reference images are identical under a 5.5 GiB VRAM budget.
- 27 of 27 images are identical with the planner in charge, across six VRAM/RAM budgets.
- The decoder alone, from latents saved from the original: 84 of 84 planned decodes are identical, from 512² to 2048² with 0.3–6 GiB of VRAM for the decode, and so are the 13 control decodes, the original's decoder run on the same latents. When a cuDNN workspace does not fit the budget, the planned decode puts it in mapped host RAM (`cudaHostAlloc`): still exact, slower ([docs/decode.md](docs/decode.md)).

On the target laptop (RTX 3060 Laptop 6 GB, Windows 11):

- 4 of 4 images are identical to the original, run on the same laptop with diffusers' offload to disk (`tools/oracle.py`), in all 109 recorded tensors, the pixels and the PNG.
- At 2048², a decoder check: from fixed latents, the planned decode gives the original decoder's output bit for bit. The whole 2048² pipeline was not compared with the original on the laptop.

The pictures, for two of the four laptop images. Left, the original diffusers pipeline (it
runs on 6 GB only with its weights offloaded to disk); centre, z-image-consumer; right, the
difference of the two PNGs' pixels:

<table>
<tr><th>Original diffusers pipeline</th><th>z-image-consumer, exact</th><th>Difference</th></tr>
<tr><td><img src="docs/images/eq-hanfu-1024-s42-original.jpg" width="260" alt=""></td><td><img src="docs/images/eq-hanfu-1024-s42-ours.jpg" width="260" alt=""></td><td><img src="docs/images/eq-hanfu-1024-s42-difference.jpg" width="260" alt=""></td></tr>
<tr><td><img src="docs/images/eq-neon_sign-wide-s42-original.jpg" width="260" alt=""></td><td><img src="docs/images/eq-neon_sign-wide-s42-ours.jpg" width="260" alt=""></td><td><img src="docs/images/eq-neon_sign-wide-s42-difference.jpg" width="260" alt=""></td></tr>
</table>

| Image | Original, offload to disk | z-image-consumer | RGB values that differ |
|---|---:|---:|---:|
| hanfu, 1024² | 213 s | 37 s (VRAM budget 5.8 GiB) | 0 |
| neon sign, 1344×768 | 183 s | 32 s (VRAM budget 5.8 GiB) | 0 |
| cat, 1024² | 185 s | 32 s (VRAM budget 5.8 GiB) | 0 |
| chinese poster, 512² | 169 s | 23 s (VRAM budget 5.8 GiB) | 0 |

Times are generation times on the laptop, the load excluded. The same bits, five to seven
times faster.

Different GPUs give different bits even with the original code: the CUDA random generator already produces different initial latents. Bit-identity therefore means the same GPU. The evidence is in `docs/evidence/`. Version 0.1.0 was accepted on both GPUs from clean clones ([docs/evidence/acceptance/](docs/evidence/acceptance/README.md)). Version 0.2.0 was accepted on the laptop from a clean clone, with `install.bat`, `start.bat` and the models downloaded from the page ([r4-laptop](docs/evidence/acceptance/r4-laptop/README.md)), and its exact mode was checked again on the VAST from a fresh clone that used the main clone's venv and models ([r3](docs/evidence/acceptance/r3/README.md)).

## Measured times

RTX 3060 Laptop 6 GB, 24 GB of RAM, NVMe at about 2 GB/s, exact mode, VRAM / RAM budget 5.8 / 9 GiB. *Load* is building the runtime (weights indexed, buffers pinned, CUDA ready), once per process. *Generation* is one image from its prompt to its pixels, the load excluded; it depends on the image's position in the process, because the RAM cache fills during the first image:

| Image | Position in the process | Load | Generation | Process RAM |
|---|---|---:|---:|---:|
| 1024² (hanfu) | first | 12.8 s | 36.1 s | 8.6 GiB |
| 1024² (cat) | second | — | 32.2 s | 8.6 GiB |
| 1536² | first | 13.8 s | 74.8 s | 8.7 GiB |
| 2048² | first | 13.5 s | 148.9 s | 8.7 GiB |

The time from the command to the first PNG also includes starting Python, importing PyTorch and planning: from a fresh clone, `generate` of the first 1024² image took 52 s, 34 s of it the generation.

The laptop mostly waits for the disk: each step reads the transformer weights that are not in the RAM cache. More RAM for the cache, or a faster SSD, is what makes it faster.

Performance mode on the same laptop, against exact mode with the same budget (generation times, the load excluded):

| Image | VRAM / RAM budget | Exact | Performance | Chosen | Quality vs exact |
|---|---|---:|---:|---|---|
| 1024² | 5.8 / 4 GiB | 41–42 s | 29–31 s | FP8 transformer and text encoder | a variant, 22–26 dB |
| 1536² | 3.5 / 9 GiB | 99 s | 76 s | tiled decode | 41 dB |
| 2048² | 5.8 / 4 GiB | refused | 145–154 s | tiled decode | 43 dB |
| 1024² | 5.8 / 6 GiB | 31–36 s | the same | exact | identical |

The natural variation, the exact computation with another attention backend, is 32 dB. Details in [docs/performance.md](docs/performance.md).

With ConvRot and the step cache (version 0.2.0), the same laptop, the performance pack only, seconds from the request to the image, warm ([docs/performance.md](docs/performance.md#profiles)):

| Image | VRAM / RAM budget | Performance | Chosen | Quality vs exact |
|---|---|---:|---|---|
| 512² | 5.5 / 8 GiB | 6.4 s | ConvRot | 26.7 dB on average (8 images) |
| 1024² | 5.5 / 8 GiB | 12.8 s | ConvRot, step 7 reused | 25.5 dB on average (8 images) |
| 1024² | 4.0 / 6 GiB | 12.7–12.9 s | ConvRot, step 7 reused | the same |
| 1344×768 | 5.5 / 4 GiB | 13.2–13.4 s | ConvRot, step 7 reused | the same |

ConvRot's blocks run through one compiled graph for every size and prompt. The Models panel compiles it when the performance mode is installed: 46.8 s on the laptop, once. A server started after that loads it from `models/.zic-compile`: before the warm-up at start existed, its first 1024² image at 4 / 6 GiB took 22.1 s, of which 2.9 s loaded the graph (a historical run); the server now loads the graph as it starts, and its first image takes 18.0 s against 15.1 s for the next ones ([warm-up](docs/evidence/warm-up/README.md)). No later image compiles, whatever its size or prompt length ([performance](docs/performance.md#measured-after-the-prompt-fix)). Before this fix, each new size and each new prompt length (in steps of 32 tokens) compiled for 8–10 s.

### Exact against performance

What FP8 changes, on the laptop. The hanfu image at 1024², exact (the original's bits) and
with the FP8 transformer and text encoder, and their difference amplified four times
(22.3 dB; 18% of the pixels differ by more than 16 of 255):

<table>
<tr><th>Exact</th><th>Performance (FP8)</th><th>Difference ×4</th></tr>
<tr><td><img src="docs/images/fp8-exact.jpg" width="260" alt=""></td><td><img src="docs/images/fp8-fp8.jpg" width="260" alt=""></td><td><img src="docs/images/fp8-difference.jpg" width="260" alt=""></td></tr>
</table>

The composition, the pose and the colours stay; details change. At full size, the headdress
(exact left, FP8 right):

<img src="docs/images/fp8-detail.jpg" width="540" alt="">

Two pairs from the web UI at 512², the same prompt and seed in the two modes, VRAM / RAM
budget 5.5 / 7.5 GiB. At 512² a step is short and the bf16 weights that the RAM cache cannot
hold are read from the disk at every step, so FP8, half the bytes, is about three times
faster (the exact times also include rebuilding the runtime for the other mode, about 2 s):

<table>
<tr><td><img src="docs/images/pair-20261206-065210-42-exact.jpg" width="240" alt=""><br><sub>exact: <b>33.0 s</b></sub></td><td><img src="docs/images/pair-20261206-065210-42-performance.jpg" width="240" alt=""><br><sub>performance, FP8: <b>11.4 s</b></sub></td><td><img src="docs/images/pair-20261206-065210-42-difference.jpg" width="240" alt=""><br><sub>difference ×4, 22.7 dB</sub></td></tr>
<tr><td><img src="docs/images/pair-20261206-070212-42-exact.jpg" width="240" alt=""><br><sub>exact: <b>30.1 s</b></sub></td><td><img src="docs/images/pair-20261206-070212-42-performance.jpg" width="240" alt=""><br><sub>performance, FP8: <b>11.3 s</b></sub></td><td><img src="docs/images/pair-20261206-070212-42-difference.jpg" width="240" alt=""><br><sub>difference ×4, 16.8 dB</sub></td></tr>
</table>

## Research tools

The research tools work on corpus files of prompts, sizes and seeds (`benchmarks/*.json`):

```sh
# What a budget gives, before running anything
uv run python -m zimage_consumer.budget --machine profile.json --size 1536x1536 --table
# Run corpus items under a budget, recording every tensor's SHA-256
uv run python tools/capture.py models/Z-Image-Turbo benchmarks/corpus.json runs/demo --runtime consumer --vram-budget-gib 5.5 --ram-gib 9 --machine profile.json --vae-tiling exact --items hanfu-1024-s42
# The original pipeline on a small machine, its weights offloaded to disk (stages 20 GB on first use)
uv run python tools/capture.py models/Z-Image-Turbo benchmarks/corpus.json runs/oracle --runtime disk --items hanfu-1024-s42
# Compare two runs tensor by tensor: exit status 0 only if bitwise equal
uv run python tools/compare.py runs/oracle/hanfu-1024-s42/manifest.json runs/demo/hanfu-1024-s42/manifest.json
# Gate a whole run: every expected item there and equal, nothing else
uv run python tools/compare_runs.py runs/oracle runs/demo --expect hanfu-1024-s42
# The CPU tests, and the check that each fails when the regression it guards comes back
uv run python -m unittest discover -s tests
uv run python tools/negative_controls.py
# The README's pictures, from the laptop's runs and PNGs of the web UI
uv run python tools/readme_figures.py --pair EXACT.png PERFORMANCE.png --gallery A.png B.png
# The web UI's screenshots, from the page on the planner alone (no GPU)
uv run python tools/ui_screenshots.py --outputs outputs
```

## Documentation

| Page | Topic |
|---|---|
| [docs/analysis.md](docs/analysis.md) | Memory analysis of the model and the plan |
| [docs/references.md](docs/references.md) | Reference runs of the original pipeline, on the VAST and on the laptop |
| [docs/runtime.md](docs/runtime.md) | The exact runtime with streamed weights |
| [docs/tuning.md](docs/tuning.md) | RAM weight cache and prompt cache |
| [docs/profiles.md](docs/profiles.md) | Optional non-exact profiles (FP8, high resolution) |
| [docs/exact.md](docs/exact.md) | Exact mode under every budget |
| [docs/budget.md](docs/budget.md) | VRAM/RAM budget planner and time model |
| [docs/decode.md](docs/decode.md) | The planned exact VAE decode |
| [docs/img2img.md](docs/img2img.md) | Image to image: how it works, its times and its checks against the original |
| [docs/compression.md](docs/compression.md) | Compressed weights, decoded on the GPU into the same bytes (DF11, exact) |
| [docs/performance.md](docs/performance.md) | Performance mode: ConvRot's int8 transformer run through `torch.compile`, the step cache, FP8 weights and the tiled decode, chosen by the planner |
| [docs/ui.md](docs/ui.md) | Command line and web UI |
| [docs/models.md](docs/models.md) | Models downloaded from the page per mode: registry, resumable checked downloads, the planner gated on what is installed, Triton for ConvRot |
| [docs/multi-image.md](docs/multi-image.md) | Several images at once: one read of the weights per group |
| [docs/disk-read.md](docs/disk-read.md) | Why weight files in small pieces on the disk read slowly, and the fix |
| [docs/int8.md](docs/int8.md) | INT8 compute (W8A8) on one block of the laptop: eager PyTorch, sd.cpp, and torch.compile (compiled, it halves the block) |
| [docs/compiled.md](docs/compiled.md) | Compiled transformer blocks streamed through the runtime: compiled W8A8 halves the 1024² image on the laptop but drifts further from exact than FP8 (study; the compiled blocks are wired in 0.2.0 for ConvRot) |
| [docs/w8a8-quality.md](docs/w8a8-quality.md) | W8A8 quality: per-Linear sensitivity and SmoothQuant; with w2, k, v in bf16 the compiled image is as close to exact as FP8 at 19.2 s against 29.3 s (study, not wired: superseded by ConvRot) |
| [docs/w2-outliers.md](docs/w2-outliers.md) | `w2` back to int8: the static outlier decomposition is a no-go (the error is in the per-token activation scales); per-128-channel activation scales on every Linear simulate at 0.038 against the finalist's 0.054, kernel not written (study, not wired) |
| [docs/group-scales.md](docs/group-scales.md) | W8A8 with per-token, per-128-channel activation scales (Triton kernel, the all-int8 file): 53.4 ms per block misses the 48 ms target, but the full images beat the finalist on every measure: 18.30 s against 19.18 s warm 1024², 25.4 dB / 0.914 against 23.4 / 0.879 over 8 items (FP8 23.7 / 0.870) (study, not wired: superseded by ConvRot) |
| [docs/convrot.md](docs/convrot.md) | ConvRot: W8A8 with a regular Hadamard rotation per 256 channels, all seven Linears int8 with cuBLAS `_int_mm`: warm 1024² in 15.9 s (finalist 19.2, group scales 18.3, baseline 29.3), 26.7 dB / 0.930 over 8 items against FP8's 23.7 / 0.870; wired in 0.2.0; Comfy-Org's own ConvRot file uses the same scheme and, imported with `tools/import_comfy_int8.py`, matches ours on the proxy |
| [docs/convrot-step-cache.md](docs/convrot-step-cache.md) | ConvRot with the step cache: they compose (skipped steps bypass the compiled blocks); skip 7 gives warm 1024² in 14.6 s (ConvRot alone 15.9) at 25.5 dB / 0.904 (alone 26.7 / 0.930); skip 5+7 is not worth it (14.1 s, 24.8 / 0.869); wired in 0.2.0 as skip 7, with the step cache's tensors priced in the reserve |
| [docs/step-cache.md](docs/step-cache.md) | Step cache: skip the 30 main transformer layers on chosen steps and reuse their residual. Skipping step 7 stays within the natural variation of exact (33.7 dB) and skipping steps 5 and 7 beats FP8 (28.5 against 23.4 dB); both beat the 7- and 6-step schedules on 24/24 items, for about 2.9 s and 5.7 s less per 1024² image on the laptop (planner's estimate). Wired in 0.2.0 as skip 7, one image at a time |

## Roadmap

1. Exact mode under every budget: **done**.
2. VRAM/RAM budget planner with a time estimate: **done**.
3. Performance mode: **done**.
4. User interface, local reference on the laptop, release 0.1.0: **done**.
5. Release 0.2.0: streaming slots chosen by the planner, groups of images, DF11 lossless weights, ConvRot's int8 transformer, the step cache and the model manager: **done** ([release notes](docs/release-notes-0.2.0.md)).
6. Release 0.3.0: image to image: **done** ([release notes](docs/release-notes-0.3.0.md), [docs/img2img.md](docs/img2img.md)).

On `main`, 0.2.0 is one commit. Its full history, with the reasons for its choices commit by commit, is in the branch [`archive/0.2`](https://github.com/4lbi3/z-image-consumer/tree/archive/0.2).

## License

The code in this repository is released under the [MIT License](LICENSE).

The model weights are not included. Z-Image-Turbo by Tongyi-MAI is released under the Apache License 2.0, and [diffusers](https://github.com/huggingface/diffusers), which this project runs on, is also Apache-2.0. Their licenses apply to them. The planned decode (`zimage_consumer/decode.py`) reruns the operations of diffusers' `Decoder.forward` in the same order.
