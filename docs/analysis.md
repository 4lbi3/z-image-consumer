# Z-Image-Turbo on an RTX 3060 Laptop 6 GB: allocation analysis and plan

Status: initial analysis of December 4, 2026. The weights and configurations come from the safetensors headers and the config files of the Hugging Face repository `Tongyi-MAI/Z-Image-Turbo` at revision `f332072aa78be7aecdf3ee76d5c247082da564a6`. The code examined is that of diffusers `main` (`ZImagePipeline`, `ZImageTransformer2DModel`). The sections on allocations contain the initial estimates. The real measurements of Phase 0 are in the next section and take precedence over the estimates.

## Phase 0 measurements (VAST, RTX 3060 12 GB)

Phase 0 was run on December 4, 2026 on the VAST machine.

**VAST machine**
- RTX 3060 12 GB: sm_86, 28 SMs, PCIe Gen3 x16.
- Threadripper 1920X, 62 GB of RAM, Ubuntu 22.04.

**Software**
- Python 3.12, torch 2.15.0+cu132, diffusers 0.43.0, transformers 5.26.0, tokenizers 0.23.3, safetensors 0.8.0.
- The exact versions are in `uv.lock`.

The raw data are in [evidence/phase0](evidence/phase0/).

**Weights**
- All files were verified against the SHA-256 published by the Hub.
- The DiT was converted to bf16 one shard at a time, with `Tensor.to(torch.bfloat16)` on the CPU.
- There are 521 tensors. For each one, `CONVERSION.json` records the hash of the fp32 and bf16 bytes.
- The converted shards take 12.31 GB and the full snapshot 20 GB.

**Checks on the code of the pinned versions**

| Item | Outcome |
|---|---|
| Weight conversion | Diffusers loading converts with `param.to(dtype)`. `ZImageTransformer2DModel` has no `_keep_in_fp32_modules`, so the whole DiT is bf16. |
| Qwen3 text encoder | In transformers 5.26, `hidden_states[-2]` is the output of the layer with index 34. Layer 35 and the final norm are computed but not used. |

**Hardware**

| Measurement | Value |
|---|---:|
| bf16 GEMM, DiT shapes at 4224 tokens (1024²) | 26.3–26.5 TFLOPS |
| bf16 GEMM, DiT shapes at 1088 tokens (512²) | 24.1–24.8 TFLOPS |
| SDPA at 4224 tokens: flash / cuDNN / mem-efficient / math | 10.9 / 11.0 / 16.6 / 85.8 ms |
| H2D from pinned memory / from pageable memory | 13.2 / 8.6 GB/s |
| Pinned H2D on a separate stream while the GPU runs GEMMs | 12.9 GB/s, with compute slowed by 3% |
| Read from the SSD with `O_DIRECT` | 3.47 GB/s |

**Real model**

| Measurement | 1024² (4224 tokens) | 512² (1152 tokens) |
|---|---:|---:|
| Original diffusers DiT block | 83.2 ms | 20.7 ms |
| Estimated step (32 blocks) | **2.66 s** | **0.66 s** |
| Activation peak per block | 423 MiB | 115 MiB |
| bf16 VAE decode | 0.62 s | 0.15 s |
| VAE decode activation peak | **2434 MiB** | 610 MiB |

- A DiT block takes 348 MiB of weights.
- The VAE decoder has 49.6 M parameters; the full VAE has 83.8 M.
- At 1536² the VAE decode reaches a 5474 MiB peak: **the laptop needs a solution for resolutions above 1024²**.

**Consequences for the planner**

Moving the non-resident blocks at every step costs:

| Resolution and source | Required bandwidth |
|---|---:|
| 1024², from the SSD (8.3 GB in 2.66 s) | 3.1 GB/s, at the SSD's limit |
| 512², from pinned RAM (7.6 GB in 0.66 s) | 11.5 GB/s |

- **1024²:** full streaming from the SSD is at the limit. A RAM cache of a few GB removes the problem.
- **512²:** the limit is PCIe even on the VAST. On the laptop (Gen4 x4, to be measured) the step will be transfer-bound, about 1.2 s.

The laptop's PCIe bandwidth, SSD and TFLOPS remain to be measured with `tools/bench_hw.py`.

## Target machine

| Resource | Value | Note |
|---|---|---|
| GPU | RTX 3060 Laptop, 6144 MiB, sm_86, driver 595.79 | about 200 MiB already in use at idle |
| PCIe link | the GPU supports Gen4 x16, at idle it reports Gen1 x4 | the i7-11370H (Tiger Lake H35) has 4 PCIe 4.0 lanes from the CPU: probably **Gen4 x4, about 6.5 GB/s real**. To be measured under load |
| RAM | 23.7 GiB total, about 10.7 GiB free | WSL2 sees only about 9 GiB |
| SSD | C: Crucial P5 1 TB (107 GB free), D: SK hynix PC711 512 GB | estimated sequential read about 3 GB/s |
| CPU | i7-11370H, 4 cores and 8 threads | |

## Model components

| Component | Class | Parameters | On disk | In memory (bf16 reference) |
|---|---|---:|---|---:|
| Text encoder | Qwen3-4B (`Qwen3Model`), 36 layers, hidden 2560 | 4.023 B | **BF16**, 7.67 GiB | 8.05 GB |
| Transformer (DiT) | single-stream S3-DiT, dim 3840, 30 layers + 2 noise refiners + 2 context refiners | 6.154 B | **FP32**, 22.9 GiB | 12.31 GB |
| VAE | FLUX AutoencoderKL, 16 latent channels | 84 M (decoder about 50 M) | BF16, 160 MiB | 0.17 GB (decoder about 0.1 GB) |

The DiT is published in FP32. The official README loads it with `torch_dtype=torch.bfloat16`, that is with an fp32→bf16 cast at loading. A one-time conversion with the same `.to(torch.bfloat16)` operation produces the same bits, and this is verified by comparing the hashes.

### Useful granularity for streaming

| Unit | Parameters | bf16 |
|---|---:|---:|
| DiT block with modulation (30 `layers` + 2 `noise_refiner`) | 180.9 M | 361.8 MB |
| `context_refiner` block (without adaLN) | 176.9 M | 353.9 MB |
| Qwen3 layer | 100.9 M | 201.8 MB |
| Qwen3 embedding (151936 × 2560) | 389 M | 778 MB |

## What the original does, step by step

1. **Prompt.** The Qwen3 chat template is applied with `enable_thinking=True`, **fixed padding to 512 tokens** and the attention mask. The encoder returns `hidden_states[-2]`, that is the output of the second-to-last layer. Only the valid tokens are kept.
2. **Initial noise.** fp32 `randn` with shape `[1, 16, H/8, W/8]` on a CUDA generator.
3. **Scheduler.** `FlowMatchEulerDiscreteScheduler` with shift 3.0. `num_inference_steps=9` produces 8 DiT passes. Turbo uses `guidance_scale=0`, so no CFG and batch 1.
4. **DiT at every step.** Embedding of the 2×2 patches, then 2 `noise_refiner` on the image tokens (modulated by the timestep). Next come 2 `context_refiner` on the text tokens, **which do not depend on the timestep**. Finally 30 layers on the unified sequence, text plus image, and the final layer. With batch 1 the mask is `None`, so SDPA can use the flash kernel.
5. **VAE.** `latents / 0.3611 + 0.1159`, then the decode in bf16. `force_upcast` is not used by this pipeline.

## What the original needs "as is"

- `pipe.to("cuda")` requires about 20.5 GB of resident weights plus the activations, so in practice a 24 GB GPU.
- With `low_cpu_mem_usage=False`, as in the README, the DiT is materialized in FP32 in RAM (24.6 GB) before the cast. The RAM peak at loading is therefore above 25 GB: the reference VAST machine needs at least 48 GB of RAM.
- `enable_model_cpu_offload()` still brings the whole DiT into VRAM, about 12.3 GB plus the activations.

## Estimated allocations per phase on the 3060 Laptop

### DiT activations

At 1024² there are 4096 image tokens plus the caption rounded up to multiples of 32: about 4200 tokens in total.

| Tensor | Size at 1024² |
|---|---:|
| Hidden state (4200 × 3840, bf16) | 32 MB |
| FFN intermediate outputs, w1 and w3 (4200 × 10240) | 86 MB each |
| fp32 copies for the RoPE of q and k | about 65 MB each, transient |
| **Transient peak per block** | **about 0.5–0.6 GB** |

At 512² (about 1100 tokens) the peak drops to about 0.15 GB.

### VRAM budget in the DiT phase

| Item | 1024² | 512² |
|---|---:|---:|
| Usable by PyTorch (6144 minus 200 for other processes minus about 350 for the CUDA context) | about 5.4 GB | about 5.4 GB |
| Activations | 0.6 GB | 0.15 GB |
| Prefetch slots (3 × 362 MB) | 1.1 GB | 1.1 GB |
| Margin | 0.3 GB | 0.3 GB |
| **Resident blocks** | **about 9 (3.3 GB)** | **about 11 (4.0 GB)** |
| To move at every step | 23 blocks, 8.3 GB | 21 blocks, 7.6 GB |

### Time per step

The time per step is roughly the maximum of compute, the PCIe transfer of the non-resident blocks and the SSD read of the part not kept in RAM. The three activities overlap if the prefetch is asynchronous.

| Assumption (to be measured) | 1024² | 512² |
|---|---:|---:|
| Compute (about 59 TFLOP vs about 13 TFLOP, at about 13–14 effective bf16 TFLOPS) | **about 4.3 s** | about 1.0 s |
| PCIe Gen4 x4 at 6.5 GB/s | 1.3 s | 1.2 s |
| Everything from the SSD at 3 GB/s, no RAM cache | 2.8 s | 2.5 s |
| With 5 GB of pinned cache in RAM | 1.1 s from the SSD | 0.9 s from the SSD |

Main consequence: **at 1024² the limit is GPU compute, even when every step is read from the SSD with a process RAM of about 2–3 GB.** At 512² the limit is I/O. There a configurable RAM cache makes the difference, or else the Windows standby cache with buffered reads, which does not count against the process RSS.

Estimate for a 1024² image: about 35 s for the 8 steps, plus 2–3 s of cold text encoder, plus 2–3 s of VAE.

### Text encoder

- Every new prompt requires reading 35 layers, about 7.06 GB. Compute is minimal: 512 tokens, about 4 TFLOP. The bottleneck is I/O: about 2.4 s from the SSD.
- The VRAM needed is 2–3 slots of 202 MB plus negligible activations.

### VAE

Only the decoder is needed, about 0.1 GB. The activation peak at 1024² is to be measured: estimated between 1.5 and 2.5 GB, with the state at 1024² × 128 channels in bf16 equal to 256 MB per tensor. At 1024² it should fit in VRAM without tiling, once the DiT is freed.

## Optimizations

### Exact profile (bitwise-safe)

1. **Three-level weight streaming**: resident VRAM, pinned RAM and SSD, with a planner that chooses the split based on resolution and budget. Copies happen on a separate CUDA stream, compute stays on the default stream as in the original.
2. **One-time conversion** of the DiT from fp32 to bf16 with the same operation as the original. The file is organized per block and aligned to 4 KiB for unbuffered reads. The fp32 DiT is never materialized in RAM.
3. **What the original computes but does not use is skipped:**
   - the last Qwen3 layer and the final norm, because `hidden_states[-2]` is used;
   - the VAE encoder;
   - keeping the 37 hidden states.
4. **Embedding lookup on the CPU**: only the 512 rows needed are copied instead of 778 MB. It is a gather, so it is exact.
5. **Context refiner, caption embedding and RoPE computed once per image** instead of 8 times. They have the same inputs and a deterministic execution.
6. **Strictly sequential phases** (TE, then DiT, then VAE) and immediate release of the memory of each one.
7. **On-disk cache of prompt embeddings**: a new seed with the same prompt skips the text encoder.
8. **Per-block CUDA graphs on static slots**, to be evaluated: they reduce Python overhead without changing kernels.

### Optional non-exact profiles, measured with quality metrics against the reference

- Removing the text encoder padding (512 → L tokens): it changes the choice of GEMM and SDPA kernels.
- DiT weights stored in FP8 and dequantized to bf16 on the GPU. Halves I/O and RAM. The 3060 has no FP8 tensor cores.
- Tiled VAE decode for resolutions above 1024².
- Fused QKV, `torch.compile`, SageAttention.

## Risks for bitwise equivalence

They are the same ones already met with TRELLIS.2.

| Risk | Mitigation |
|---|---|
| **Different kernels on different GPUs.** cuBLAS chooses algorithm and split-K based on architecture and SM count. The laptop vs VAST comparison will almost certainly differ, as in TRELLIS ("diverged at conditioning"). | A **local oracle**: original diffusers on the same 3060 Laptop, with diffusers' own group offload to disk, which is upstream code. The VAST serves as the "as is" reference and to measure the distance between devices. |
| **RNG.** `randn` on CUDA depends on the launch configuration, which in turn depends on the SM count: 30 on the laptop, different values on other GPUs. | In cross-device comparisons the noise recorded in the manifest is injected through `latents=`. |
| **SDPA backend.** On Windows the flash kernel might be missing and fall back to mem-efficient. | The backend must be checked and recorded in the manifest, and must be identical in both branches. |
| **Pointer alignment and cuBLAS workspace.** | Slots aligned like PyTorch's allocations. GEMMs always on the default stream. |
| **Precision flags.** | Leave TF32 and `allow_bf16_reduced_precision_reduction` at their defaults, identical in both branches. |
| **Versions.** The pipeline on diffusers `main` has already changed: there are `get_default_z_image_sigmas` and the omni mode. | Pinned versions of torch, diffusers, transformers and tokenizers, recorded in the manifest. |
| **Behavior of `hidden_states[-2]`.** It might change with transformers v5. | Empirical check on the pinned version. |

Checkpoints to compare by shape, dtype and SHA-256, as in `tools/verify_equivalence.py` of trellis2-clean:

- token ids;
- prompt embedding;
- initial noise;
- model output and latents at every step;
- final latents;
- decoded tensor;
- PNG.

## Plan

| Phase | Content | Output |
|---|---|---|
| 0. Environment and measurements | `uv` venv with Python 3.12 and pinned versions. Download of the original weights, about 32.5 GB on C:. Microbenchmarks: pinned H2D bandwidth under load, buffered and unbuffered SSD, bf16 TFLOPS on the real shapes, available SDPA backends, time of a DiT block, VAE decode peak. | The estimates of this document replaced by measurements |
| 1. References | Capture harness on the checkpoints. "As is" run on the VAST. Local oracle with original diffusers and offload to disk. Fixed corpus of prompts, seeds and resolutions. | Reference manifests |
| 2. Exact runtime | Converter. Three-level streaming engine. Text encoder that stops at layer 35. DiT with cached context refiner. VAE decoder only. | Bitwise equivalence with the local oracle, plus RSS, device VRAM and times |
| 3. Tuning | Automatic planner, RAM cache, CUDA graphs, prompt cache. Campaign on the whole corpus. | Measured baseline profile |
| 4. Optional profiles | FP8, TE without padding, tiled VAE. | Quality metrics against the reference |
| 5. CLI and UI | | |

The differences from TRELLIS.2 simplify the work: no compiled extensions (CuMesh, FlexGEMM, o-voxel), a linear three-phase pipeline and fewer sources of nondeterminism. The proposed main platform is therefore **native Windows**, which gives all the RAM and direct NVMe I/O. Linux on the VAST remains for the reference.
