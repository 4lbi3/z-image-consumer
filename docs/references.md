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
| Models, total | **20 GB** (the downloaded original would be 32.5 GB, with the DiT in fp32) |
| Reference runs (`runs/`) | 1.2 GB, almost all from the full tensors saved for the pilot |
| **Total installation** | **about 26.7 GB** |

27 GB out of 100 remain free on the VAST's disk.

## What Phase 2 needs

- **Comparison.** The consumer runtime must reproduce the same 110 tensors on this GPU. The comparison is `compare.py` against the reference manifest of the same image; the outputs of the 34 blocks at step 0 make it possible to locate the first divergence.
- **Laptop limits to emulate on the VAST.**
  - VRAM: a limit on the PyTorch allocator, plus the measured device peak.
  - RAM: a threshold on the RSS, like `--max-rss-gib` in trellis2-clean.
- **Comparison with the laptop.** It must be redone, because the GPUs are different: 30 SMs vs 28. On the laptop a local reference is obtained with the `sequential` mode, which however requires about 21 GiB of RAM and so cannot run with about 11 GB free. For the cross-device comparison the recorded noise is injected.
