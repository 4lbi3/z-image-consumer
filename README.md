# z-image-consumer

Run [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) (6B parameters, bf16) on consumer NVIDIA GPUs with **6 GB of VRAM**, streaming the weights from the SSD, and get **the same bits as the original pipeline**.

> Status: research prototype, December 2026. The exact mode, the performance mode and the VRAM/RAM budget planner work and are verified. A command line and a local web UI drive them.

## What it does

The reference is the unmodified diffusers `ZImagePipeline` (diffusers 0.43.0, bf16, 8 steps, guidance 0). Its bf16 transformer alone is 12.3 GB, so it does not fit a 6 GB card, or even a 12 GB one. z-image-consumer runs the same pipeline with its own runtime underneath:

- **Weights streamed from the checkpoint files.** A loader thread reads each transformer block from disk into pinned RAM, then copies it to the GPU on a separate CUDA stream while the previous block computes.
- **Exact caches.** An optional pinned RAM cache keeps chosen blocks to skip the disk. A prompt cache keeps text encoder outputs.
- **A planned exact VAE decode.** The decoder runs op by op with the same kernels. Before each op the decoder places its tensors so that cuDNN's workspace always stays in VRAM. This gives bit-identical full-frame decodes at any resolution, even with a fraction of the VRAM the decoder normally needs.
- **A budget planner.** You give a VRAM budget and a RAM budget. The planner chooses the configuration and predicts memory peaks and time before anything runs, from a profile of your machine measured by `tools/calibrate.py`.
- **A command line and a local web UI.** Two sliders for the budgets, with the planner's estimate updated as they move. The runtime stays loaded between images, with its caches.

Two modes:

- **Exact**: bit-identical to the original on the same GPU, under any budget that fits. Tight budgets cost time, never bits.
- **Performance**: before each image the planner may choose FP8 weights for the transformer and the text encoder, and the tiled VAE decode of diffusers. A choice that changes the image is taken only when it saves enough time, or when the request would not fit otherwise. When nothing is worth it, the image is exact.

## How "exact" is verified

Every intermediate tensor of a run is recorded with its shape, dtype and SHA-256 (`tools/capture.py`). It is compared with a reference run of the original pipeline on the same GPU (`tools/compare_runs.py`).

Results on an RTX 3060 12 GB (Linux):

- 40 of 40 reference images are identical under a 5.5 GiB VRAM budget.
- 97 of 97 planned VAE decodes are identical, from 512² to 2048², with 0.3–6 GiB of VRAM for the decode.
- 27 of 27 images are identical with the planner in charge, across six VRAM/RAM budgets.

On the target laptop (RTX 3060 Laptop 6 GB, Windows 11):

- 4 of 4 images are identical to the original, run on the same laptop with diffusers' offload to disk (`tools/oracle.py`), in all 109 recorded tensors.
- The decode is identical to the original's from the same latents, up to 2048².

Different GPUs give different bits even with the original code: the CUDA random generator already produces different initial latents. Bit-identity therefore means the same GPU. The evidence is in `docs/evidence/`.

## Measured times

RTX 3060 Laptop 6 GB, 24 GB of RAM, NVMe at about 2 GB/s, exact mode, one image per process:

| Image | VRAM / RAM budget | Total | Process RAM |
|---|---|---:|---:|
| 1024² | 5.8 / 9 GiB | 32–36 s | 8.6 GiB |
| 1536² | 5.8 / 9 GiB | 75 s | 8.7 GiB |
| 2048² | 5.8 / 9 GiB | 149 s | 8.7 GiB |

The laptop mostly waits for the disk: each step reads the transformer weights that are not in the RAM cache. More RAM for the cache, or a faster SSD, is what makes it faster.

Performance mode on the same laptop, against exact mode with the same budget:

| Image | VRAM / RAM budget | Exact | Performance | Chosen | Quality vs exact |
|---|---|---:|---:|---|---|
| 1024² | 5.8 / 4 GiB | 41–42 s | 29–31 s | FP8 transformer and text encoder | a variant, 22–26 dB |
| 1536² | 3.5 / 9 GiB | 99 s | 76 s | tiled decode | 41 dB |
| 2048² | 5.8 / 4 GiB | refused | 145–154 s | tiled decode | 43 dB |
| 1024² | 5.8 / 6 GiB | 31–36 s | the same | exact | identical |

The natural variation, the exact computation with another attention backend, is 32 dB. Details in [docs/performance.md](docs/performance.md).

## Requirements

- An NVIDIA GPU with at least 6 GB of VRAM. Tested on an RTX 3060 12 GB (Linux) and an RTX 3060 Laptop 6 GB (Windows 11).
- Python 3.12 and [uv](https://docs.astral.sh/uv/). The environment is pinned in `uv.lock`: torch 2.15, diffusers 0.43.0, transformers 5.26.
- About 20 GB of disk for the weights, on an SSD.
- 8–12 GB of free RAM, depending on resolution and budget.

## Quick start

```sh
uv sync
# Download Z-Image-Turbo at a pinned revision, check the Hub's SHA-256 of every
# file and store the transformer in bf16 (the same cast the pipeline does on load)
uv run python tools/fetch_weights.py models/Z-Image-Turbo
# Measure this machine: disk, PCIe, compute, decode transfers (a few minutes)
uv run python tools/calibrate.py models/Z-Image-Turbo profile.json
# The web UI, at http://127.0.0.1:7860
uv run python -m zimage_consumer serve --open
# Or the command line; the PNGs go to outputs/
uv run python -m zimage_consumer generate "a red fox in fresh snow at dawn" --size 1024x1024 --vram 5.5 --ram 9
# Optional, for the performance mode: FP8 weights (about 10 GB more on disk)
uv run python tools/convert_fp8.py models/Z-Image-Turbo models/Z-Image-Turbo-fp8 --component transformer
uv run python tools/convert_fp8.py models/Z-Image-Turbo models/Z-Image-Turbo-fp8 --component text_encoder
uv run python -m zimage_consumer generate "..." --mode performance --vram 5.5 --ram 4
```

Without `--vram` and `--ram` the budgets are what is free now, less a margin. Each PNG records its request, the profile that ran and the SHA-256 of its pixels. Details in [docs/ui.md](docs/ui.md).

The research tools work on corpus files of prompts, sizes and seeds (`benchmarks/*.json`):

```sh
# What a budget gives, before running anything
uv run python -m zimage_consumer.budget --machine profile.json --size 1536x1536 --table
# Run corpus items under a budget, recording every tensor's SHA-256
uv run python tools/capture.py models/Z-Image-Turbo benchmarks/corpus.json runs/demo     --runtime consumer --vram-budget-gib 5.5 --ram-gib 9 --machine profile.json     --vae-tiling exact --items hanfu-1024-s42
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
| [docs/performance.md](docs/performance.md) | Performance mode: FP8 and tiled decode, chosen by the planner |
| [docs/ui.md](docs/ui.md) | Command line and web UI |

## Roadmap

1. Exact mode under every budget: **done**.
2. VRAM/RAM budget planner with a time estimate: **done**.
3. Performance mode: **done**.
4. User interface: **done** (command line and local web UI). Local reference on the laptop: **done**. Next: release.

## License

The code in this repository is released under the [MIT License](LICENSE).

The model weights are not included. Z-Image-Turbo by Tongyi-MAI is released under the Apache License 2.0, and [diffusers](https://github.com/huggingface/diffusers), which this project runs on, is also Apache-2.0. Their licenses apply to them. The planned decode (`zimage_consumer/decode.py`) reruns the operations of diffusers' `Decoder.forward` in the same order.
