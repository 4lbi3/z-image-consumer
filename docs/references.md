# Phase 1: reference runs of the original

On December 4, 2026 the original code was run on the VAST machine, an RTX 3060 12 GB with the stack pinned in `uv.lock`. Every intermediate tensor was recorded with shape, dtype and SHA-256 through [`tools/capture.py`](../tools/capture.py); comparisons are done with [`tools/compare.py`](../tools/compare.py). The manifests and the summary are in [evidence/phase1](evidence/phase1/).

## Definition of the original

- **Code.** `ZImagePipeline` from diffusers 0.43.0 is used, unmodified, with the DiT in bf16 and the generator `torch.Generator("cuda").manual_seed(seed)`.
- **Parameters.** `guidance_scale=0`, `num_inference_steps=8`, a call identical to the one in the model card.
- **Weights.** The snapshot is converted to bf16, verified in Phase 0 and identical to what diffusers obtains by converting the fp32 at loading.

**Why 8 steps and not 9 as the model card says.** The model card was written with diffusers 0.36. In that version the pipeline forced `scheduler.sigma_min = 0`, and `num_inference_steps=9` gave 8 real updates plus a ninth DiT pass at sigma 0, which changed nothing. On May 29, 2026 diffusers fixed the behavior ([huggingface/diffusers#13730](https://github.com/huggingface/diffusers/pull/13730)): now the same 8 sigmas (1, 0.875, …, 0.125, then the shift 3) are requested with `num_inference_steps=8`. It is the same scheme as the authors' native code (`Tongyi-MAI/Z-Image`, `inference.py`, 8 steps).

> **Warning:** with diffusers 0.43, the model card snippet (with 9) produces 9 real updates with different sigmas, hence images different from the reference ones.

**What is recorded, 110 tensors per image:**
- token ids and mask;
- the 37 Qwen3 hidden states;
- prompt embedding;
- fp32 initial noise;
- for each of the 8 steps: timestep, DiT input and output, latents after the scheduler step;
- the outputs of the 34 DiT blocks at step 0;
- VAE decode input and output;
- the 8-bit RGB image, plus the SHA-256 of the PNG.

## Weight placement does not change the computation

The bf16 DiT (12.3 GB) does not fit in 12 GB of VRAM, so the original runs with diffusers' own offloads. Four modes were compared on the same image (`hanfu`, 1024², seed 42):

| Mode | Weights | Equal tensors | PNG |
|---|---|---:|---|
| `group`, second run in a new process | DiT blocks, text encoder and VAE moved in groups on a dedicated stream | 110/110 | equal |
| `hybrid` | text encoder and VAE **entirely in VRAM**, like the original "as is"; DiT in blocks | 110/110 | equal |
| `sequential` | `enable_sequential_cpu_offload`, module by module with accelerate | 110/110 | equal |
| `group`, as the second image in the same process | as above | 110/110 | equal |

Three conclusions follow:
1. On the same GPU the original is repeatable bit for bit.
2. The result depends neither on where the weights are nor on the order of the images in the process.
3. Weight streaming can therefore, in principle, be exact.

`hybrid` is the most direct test for the text encoder and the VAE: run entirely in VRAM, as in the original, they give the same bits as with the offload.

## Reference corpus

The corpus is defined in [`benchmarks/corpus.json`](../benchmarks/corpus.json):
- 12 prompts: photo, illustration, text in English and in Chinese, short and long prompts;
- 3 resolutions: 1024², 512², 1344×768;
- seed 42, plus 4 additional seeds at 1024².

That makes 40 images, run in a single process with the `group` mode. All of them completed, and they are the reference signatures for Phase 2. The per-image summary is in [summary.json](evidence/phase1/summary.json).

| Resolution | Images | Total (median) | Text encoder | Steady-state DiT step | VAE decode |
|---|---:|---:|---:|---:|---:|
| 1024×1024 | 16 | 25.1 s | 1.28 s | 2.80 s | 0.64 s |
| 1344×768 | 12 | 24.6 s | 1.29 s | 2.75 s | 0.63 s |
| 512×512 | 12 | 9.4 s | 1.28 s | 0.98 s | 0.16 s |

At 512² the step of the original with offload (0.98 s) is slower than pure compute (0.66 s measured in Phase 0): the weight transfer is already the limit on the VAST, with PCIe Gen3 x16.

## Memory use of the original

The measurements come from the `hanfu` 1024² image run as the first one in the process.

| | Mode | `group` | `hybrid` | `sequential` |
|---|---|---:|---:|---:|
| RAM | Process peak RSS | 37.7 GiB | 29.7 GiB | 20.8 GiB |
| VRAM | PyTorch, reserved | 4.14 GiB | 11.1 GiB | 2.51 GiB |
| VRAM | Device peak, text encoder phase | 1385 MiB | 8311 MiB | 893 MiB |
| VRAM | Device peak, DiT phase | 2103 MiB | 10015 MiB | 751 MiB |
| VRAM | Device peak, VAE phase | 4463 MiB | 11575 MiB | 1953 MiB |
| Time | Total | 28.7 s | 25.7 s | 43.4 s |

**How to read the numbers:**
- **VRAM.** The device peak is measured with nvidia-smi every 100 ms. On the images after the first one in the same process it stays at 4687 MiB, because the PyTorch allocator holds on to the reserved memory.
- **RAM.** The RSS of `group` includes the pinned copies in RAM of all the weights, about 20 GB.
- **During the corpus.** The reference process occupied 29.3 GiB of RSS, of which 27.7 GB was pinned shared memory, and 4687 MiB of VRAM.

**The target to beat.** None of the three modes fits within the laptop's limits, that is 6 GB of VRAM and about 11 GB of free RAM.
- `sequential` fits in VRAM but uses 20.8 GiB of RAM and is slow.
- `group` is fast but uses 37.7 GiB of RAM.

## Disk space

| Item | Space |
|---|---:|
| Python environment (`.venv`) | 5.5 GB |
| of which NVIDIA libraries | 3.0 GB |
| of which torch | 1.2 GB |
| of which triton | 1.0 GB |
| Models: bf16 DiT | 12 GB |
| Models: bf16 text encoder | 7.5 GB |
| Models: VAE | 160 MB |
| Models: tokenizer | 16 MB |
| Models, total | **20 GB** (the downloaded original would be about 33 GB, with the DiT in fp32) |
| Reference runs (`runs/`) | 1.2 GB, almost all from the full tensors saved for the pilot |
| **Total installation** | **about 26.7 GB** |

27 GB out of 100 remain free on the VAST's disk.

## What Phase 2 needs

- **Comparison.** The consumer runtime must reproduce the same 110 tensors on this GPU. The comparison is `compare.py` against the reference manifest of the same image; the outputs of the 34 blocks at step 0 make it possible to locate the first divergence.
- **Laptop limits to emulate on the VAST.**
  - VRAM: a limit on the PyTorch allocator, plus the measured device peak.
  - RAM: a threshold on the RSS, like `--max-rss-gib` in trellis2-clean.
- **Comparison with the laptop.** It must be redone, because the GPUs are different: 30 SMs vs 28. None of the three modes above fits the laptop's free RAM; the original runs there with its weights offloaded to disk, as described next.

## The original on the laptop

On December 5, 2026 the original ran on the laptop itself (RTX 3060 Laptop 6 GB, 24 GB of RAM, Windows 11), so that the consumer runtime could be compared with it on the same card. The runtime is `disk` in [`tools/capture.py`](../tools/capture.py), set up by [`tools/oracle.py`](../tools/oracle.py):

- `ZImagePipeline` runs unmodified, as in `group`: block-level group offloading, one block per group, a transfer stream.
- The groups are not kept in RAM. diffusers' `offload_to_disk_path` writes each one to a safetensors file, and reads it back when the forward pass reaches it.

Three details concern only where the weights wait between two forward passes, not what is computed.

1. **One directory per component.** `ZImagePipeline.enable_group_offload(offload_to_disk_path=...)` gives every component the same directory. The file names come from the block names alone, so the text encoder's `layers.0` and the transformer's `layers.0` map to the same file. diffusers writes a file only if it does not exist yet, so one component would silently read the other's weights. Each component gets its own directory.
2. **Staging.** The first use loads each component with `from_pretrained` in bf16, as `ZImagePipeline.from_pretrained` does. diffusers then writes its groups, and the component is freed before the next one is loaded. This takes about a minute on the laptop and 20 GB of disk:

   | Component | Groups | Size |
   |---|---:|---:|
   | text encoder | 37 | 7.49 GiB |
   | transformer | 37 | 11.46 GiB |
   | VAE | 10 | 0.16 GiB |

   Later processes build the components on the meta device, with the dtype and shape each tensor had when staged. They check that every parameter and buffer belongs to a group file. `stage.json` records the library versions, the snapshot's files and the SHA-256 of every group file; a directory staged from something else, or whose group files changed (even at the same size), is refused, and every load reads the group files again to check them (about 20 GB, a minute or two). A new stage is built beside the old one and swapped in only once it checks; if the swap is interrupted between its two renames, the next run puts the previous stage back before deleting anything. A stage made before the digests were recorded (December 5, 2026) is staged again on its next use.
3. **Placeholders that take no memory.** Between two forward passes diffusers leaves `torch.empty_like(tensor, device="cpu")` in each offloaded tensor. Nothing reads it, but on Windows an untouched allocation still counts against the commit limit. With every group offloaded that is 19 GiB, close to what the laptop has free. `tools/oracle.py` puts a one-element CPU tensor, expanded to the same shape, there instead. A meta tensor would not work: PyTorch refuses to swap its data for a CUDA tensor, which is how diffusers onloads.

### Result

Four corpus items, run first with the original and then with the consumer runtime in a new process, exact mode, 5.8 GiB of VRAM and 9 GiB of RAM, planned:

| Item | Original: total | Consumer: total | Equal tensors | PNG |
|---|---:|---:|---:|---|
| `hanfu-1024-s42` | 213 s | 37 s | 109/109 | equal |
| `cat-1024-s42` | 185 s | 32 s | 109/109 | equal |
| `neon_sign-wide-s42` (1344×768) | 183 s | 32 s | 109/109 | equal |
| `chinese_poster-512-s42` | 169 s | 23 s | 109/109 | equal |

The 110th tensor of the original is the last hidden state of the text encoder. The pipeline does not use it, and the consumer runtime does not compute it.

So on the laptop the consumer runtime gives the original's bits. The pixels of `hanfu-1024-s42`, `1f2f553fe7cf6912…`, are also those of every earlier exact laptop run of that item: 11 runs at budgets from 3.5 to 5.8 GiB of VRAM, plus the engine, the web UI and the command line ([ui.md](ui.md#checked-on-the-laptop)).

**Cost of the original on the laptop:**

| Measure | Value |
|---|---|
| Process peak RSS | 3.7 GiB |
| Device peak | 4.8 GB, during the decode |
| Transformer step | 19–22 s, against 3.1 s in the consumer runtime |

The step is slow because diffusers reads each group with `safetensors.torch.load_file`, then copies it into pinned memory, then sends it to the GPU, one group at a time.

**Scope.** The original's VAE decode holds the whole frame on the GPU. At 1024² the device already peaks at 4.8 GB of 6, and a 1536² image has 2.25 times the pixels, so only sizes up to about one megapixel were run. Larger decodes on the laptop were checked against the original's decode of the same latents ([decode.md](decode.md#on-the-laptop)).

Evidence: [evidence/oracle](evidence/oracle/): the eight manifests, the comparisons and the run lines.

```sh
# Stage once (about 20 GB in models/Z-Image-Turbo-offload), then run the original
uv run python tools/oracle.py models/Z-Image-Turbo models/Z-Image-Turbo-offload
uv run python tools/capture.py models/Z-Image-Turbo benchmarks/corpus.json runs/oracle --runtime disk --items hanfu-1024-s42
uv run python tools/compare.py runs/oracle/hanfu-1024-s42/manifest.json runs/mine/hanfu-1024-s42/manifest.json
```
