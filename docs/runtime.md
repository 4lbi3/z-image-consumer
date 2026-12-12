# Phase 2: exact runtime with streamed weights

On December 4, 2026, on the VAST (RTX 3060 with 12 GB), the consumer runtime reproduced bit for bit all 40 images of the reference corpus of [Phase 1](references.md). The VRAM limit was the laptop's: 5.5 GiB for the whole device. Manifests, summary and comparison are in [evidence/phase2](evidence/phase2/).

## How it works

The compute code is that of diffusers and transformers, unmodified: `ZImagePipeline`, `ZImageTransformer2DModel`, `Qwen3Model`, `AutoencoderKL`. Only **where the weights live** changes. The runtime is in [`zimage_consumer/`](../zimage_consumer/).

- **Empty modules.** The models are built with their parameters on `meta`, so without taking up RAM. The weights are never loaded whole.
- **Units.** A unit is a DiT block, a Qwen3 layer or the VAE decoder. For each unit the runtime knows where its bytes are in the safetensors files ([`weights.py`](../zimage_consumer/weights.py)).
- **Path of the bytes** ([`streaming.py`](../zimage_consumer/streaming.py)): file → `O_DIRECT` read into a pinned buffer → copy on a dedicated CUDA stream → slot in VRAM.
  - The checkpoint bytes are copied as they are, without conversions.
  - A thread reads the units in the order in which they will run. CUDA events prevent overwriting a slot still in use or a pinned buffer not yet copied.
  - Every tensor starts at a 256-byte aligned address. This way the cuBLAS heuristics see the same alignment as in the original.
- **Hooks.** A pre-hook binds the module's parameters as views on the slot; the post-hook unbinds them and returns the slot.
- **Sequential phases.** There is one phase at a time in VRAM: text encoder, then DiT, then VAE decoder. At the end of each phase the memory is released.
- **DiT.**
  - The non-block weights always stay in VRAM (embedder, adaLN, final layer; about 0.1 GB).
  - As many blocks stay resident as fit in the budget, that is 9 at 1024² and 10 at 512². The budget accounts for 3 streaming slots and a reserve for the activations proportional to the tokens. With a RAM budget the planner may take 2 or 1 slot instead, for one or two more resident blocks, where that is faster ([budget.md](budget.md#streaming-slots)).
  - The resident blocks are spread along the network, so the reads of the others overlap with their compute.
  - The resident blocks arrive during the first step, in their turn among the others, each into its own buffer: their loads overlap compute too. Until 0.3 they were loaded before the first step, and a larger VRAM budget could make an image slower ([img2img.md](img2img.md#more-vram-was-slower)).
  - The other blocks pass through the slots at every step.

### Exact savings

These optimizations do not change any bit of the output:

| Optimization | Why it is exact |
|---|---|
| Qwen3 layer 35 and the final norm are not computed | The pipeline uses `hidden_states[-2]`, that is, the output of layer 34. The runtime returns the same states, with the last one missing. |
| The token embedding (778 MB) is not loaded | Only the rows of the prompt's tokens are read from the file. |
| The context refiner runs only at the first step | Its output depends only on the caption. From the second step on it is reused, but only if the inputs are bitwise equal to the saved ones (14 reuses per image). |
| The VAE encoder is not loaded for text to image | It uses only the decoder. |
| Image to image: an input image is encoded once | The encoder's output depends only on the pixels and the size. It is kept as it is, before the seeded sample ([img2img.md](img2img.md#the-encode)). |

## Equivalence

[`tools/compare_runs.py`](../tools/compare_runs.py) compares every image with the reference: 110 tensors, SHA-256 and PNG.

**Result: 40/40 identical images.** For each image 109 tensors out of 109 are equal, and the PNG is identical. The images cover the whole corpus:
- 12 prompts;
- 3 resolutions (1024², 1344×768, 512²);
- 4 additional seeds.

The only missing tensor is `text.hidden_states.36`, that is, the layer that is not computed. The 40 images were generated in a single process, so the equivalence also holds for the images after the first.

## Resource use, compared with the original

The measurements are taken on the VAST, with a VRAM budget of 5.5 GiB and `O_DIRECT` reads, so without the operating system's file cache. The table reports the corpus medians and, for memory, the maximum.

| | Original `group` | Original `sequential` | **Consumer** |
|---|---:|---:|---:|
| Peak RSS of the process | 37.7 GiB | 20.8 GiB | **2.9 GiB** |
| Peak VRAM of the device (nvidia-smi) | 4463 MiB | 1953 MiB | **5269 MiB** |
| Peak VRAM, text encoder phase | 1385 MiB | 893 MiB | 965 MiB |
| VRAM reserved by PyTorch | 4.14 GiB | 2.51 GiB | 4.98 GiB |
| Total at 1024² | 25.1 s | 43.4 s | **26.3 s** |
| Steady-state DiT step, 1024² | 2.80 s | – | **2.69 s** |
| Total at 1344×768 | 24.6 s | – | 25.8 s |
| Total at 512² | 9.4 s | – | 21.1 s |
| Text encoder | 1.28 s | – | 2.05 s |
| VAE decode, 1024² | 0.64 s | – | 0.85 s |

For `group` and `sequential` the memory values and the `sequential` total come from the `hanfu` image; the `group` times are the medians of the reference corpus.

**Limits of the laptop.**
- **VRAM:** the 5269 MiB peak is below the 6 GB. The PyTorch allocator is limited to 5135 MiB and the CUDA context takes 112 MiB.
- **RAM:** 2.9 GiB against about 11 GB free. This leaves 8 GB for a weight cache in RAM.

## Where the time goes

For each image the runtime reads about 78 GB from disk:
- the 23 non-resident DiT blocks, for 8 steps;
- the text encoder;
- the VAE decoder.

At the speed measured in Phase 0 (3.47 GB/s), the compute waits for the weights for about 15.5 s of the 22.5 s of denoise.

- **At 1024².** Reading one step takes about 2.4 s, a little less than the compute (2.66 s). Streaming costs almost nothing: the step is faster than the original with offload.
- **At 512².** The compute is 4 times shorter (0.66 s), so the step is limited by the disk: 2.17 s against 0.98 s for the original. The original kept all the weights in RAM, with 37.7 GiB of RSS.
- **Text encoder.** The same holds: 7 GB read for every prompt.

On the laptop the speed of the SSD will determine how much this limit matters.

## What is left for Phase 3

- **Weight cache in RAM** (done: measured in [tuning.md](tuning.md#weight-cache-sweep-8-prompts-all-different), and sized by the planner from the RAM budget, [budget.md](budget.md)). A cache of about 6–8 GB takes most of the blocks off the disk at every step, at zero cost to equivalence.
- **Prompt cache** (done: [tuning.md](tuning.md#prompt-cache)). The embeddings are reused when the prompt is identical.
- **Other optimizations:** number of slots (done: the planner chooses 1 to 3, [budget.md](budget.md#streaming-slots)), order of the residents, CUDA graphs.
- **Measurement campaign** with RSS as the threshold.
- **Test on the laptop.** On the laptop the GPU has 30 SMs instead of 28, so equivalence was checked again against the original run on the laptop itself: identical ([references.md](references.md#the-original-on-the-laptop)).

## Reproduce

```bash
.venv/bin/python tools/capture.py models/Z-Image-Turbo benchmarks/corpus.json runs/consumer-corpus --runtime consumer
.venv/bin/python tools/compare_runs.py runs/reference-group runs/consumer-corpus --expect $(.venv/bin/python -c \n    "import json,sys; sys.path.insert(0,'tools'); from capture import expand_corpus; \n    print(' '.join(i['id'] for i in expand_corpus(json.load(open('benchmarks/corpus.json')))))")
.venv/bin/python tools/summarize.py runs/consumer-corpus
```

The runtime options are:
- `--vram-budget-gib` (default 5.5);
- `--io direct|buffered`;
- `--ram-cache-gib`;
- `--slots` (the text encoder's, and the transformer's unless `--dit-slots` or the planner says otherwise);
- `--dit-slots`;
- `--resident`.
