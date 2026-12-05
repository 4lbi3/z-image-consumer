# Phase 3: caches and tuning

On December 4, 2026 the runtime of [Phase 2](runtime.md) was extended with two exact caches and measured on the VAST. The limits of the laptop were emulated:
- 5.5 GiB of VRAM for the whole device;
- disk reads without the operating system's file cache;
- a threshold on the RSS.

With the proposed configuration (6 GiB of weight cache in RAM plus the prompt cache), the **40 images of the corpus stay identical bit for bit** to the reference. A 512² drops from 21.1 s to 7.5 s, faster than the original (9.4 s), with a peak RSS of 8.5 GiB. The evidence is in [evidence/phase3](evidence/phase3/).

## The ceiling: everything in RAM

Before designing the cache I measured the limit case. On the VAST, with 62 GB of RAM, I kept all the weights in RAM (`--ram-cache-gib 22`). This shows what remains when the disk disappears, that is computation plus copies to the GPU.

| | Phase 2, everything from disk | Everything in RAM |
|---|---:|---:|
| Total 512² | 21.1 s | 6.7 s |
| DiT step 512² | 2.17 s | 0.66 s |
| Total 1024² | 26.3 s | 23.8 s |
| DiT step 1024² | 2.69 s | 2.67 s |
| Text encoder | 2.05 s | 0.62 s |

The conclusions:
- **At 512².** The disk accounts for more than two thirds of the time.
- **At 1024².** The step is already limited by computation even when reading everything from disk. There the cache only helps the text encoder.

## Pinned memory of the right size

For asynchronous copies to the GPU the RAM must be "pinned", that is locked in physical memory. The first attempt used `torch.empty(..., pin_memory=True)`. The PyTorch pinned allocator, however, rounds every request up to the next power of two: a 362 MiB block took 513 MiB of RSS, and the 18 GiB cache of the ceiling brought the RSS to 28.7 GiB.

Now the memory is allocated differently ([`streaming.py`](../zimage_consumer/streaming.py), `PinnedBuffer`):
- an anonymous mapping of the exact size (`mmap`), page-aligned as unbuffered reads require;
- registered with `cudaHostRegister`.

PyTorch recognizes it as pinned (`is_pinned()`) and the copy runs at 13.1 GB/s, as before. The same holds for the two staging buffers, so even without cache the RSS drops from 2.9 to 2.45 GiB.

Registering costs about 0.8 s per GiB. The kernel's large pages (transparent huge pages) change nothing: the cost is in the driver. It is paid once per process, the first time each block is read. This is why the first image of a process with 6 GiB of cache takes about 31 s instead of 26.

## Weight cache in RAM, with an adaptive planner

The cache keeps in pinned RAM the exact bytes of some units: DiT blocks, text encoder layers, refiners, VAE decoder. Each chosen unit is read from disk directly into its buffer the first time it is needed; after that, the copy to the GPU starts from RAM. The bytes are the same as in the file, so the cache does not affect the equivalence.

Which units to keep depends on the resolution:
- a cached DiT block avoids 8 reads per image, but saves time only if the step is limited by the disk, that is at 512² and not at 1024²;
- a text encoder layer avoids one read for every new prompt, and the text encoder is always limited by the disk.

The planner ([`runtime.py`](../zimage_consumer/runtime.py), `_plan_cache`) works like this.
1. **Measurements.** At step 1 of each image it times a block resident in VRAM with CUDA events: this is pure computation, without transfers. It also measures the real disk bandwidth.
2. **DiT blocks needed.** From these measurements it computes how many blocks are needed in RAM so that reading the others stays below the computation of one step:
   - about 17 blocks (6 GiB) at 512²;
   - 1 block at 1024².

   The number never goes down during the process, so the cache does not oscillate between resolutions.
3. **Filling.** First the needed blocks, then the units read once per image, then the text encoder layers, finally the other DiT blocks.
4. **Which blocks.** The blocks resident in VRAM and the cached ones follow a fixed "bit-reversal" order. The resident ones are the first in the order, the cached ones the last, and the few read from disk stay spread across the network: their reads overlap with the computation of the others.

The fixed "DiT first" policy remains available as `--cache-policy dit-first`.

## Prompt cache

The text encoder depends only on the prompt tokens. The runtime therefore keeps the output of layer 34 for each pair (token ids, mask): 2.6 MB per prompt. It keeps it in memory and, if desired, on disk in safetensors format (`prompt_cache_dir`). The key is a SHA-256 of the tokens and of the identity of the text encoder weights.

A prompt already seen, with another seed or another resolution, skips the text encoder: 0.002 s instead of 2 s. The returned tensor is the computed one, byte for byte. In this case the runtime returns only the state that the pipeline uses, so the comparison allows the other hidden states to be missing (`--allow-missing 'text.hidden_states.*'`).

## What was not done, and why

- **CUDA graphs.** With all the weights in RAM and a synchronization after each block ([`tools/profile_steps.py`](../tools/profile_steps.py)), a block at 1024² takes 82 ms. In Phase 0 the pure computation was 83 ms. There is no Python overhead to remove, so CUDA graphs would give nothing.
- **Slower step 0.** The first step of each image takes about 0.8 s longer (3.5 s vs 2.68 s at 1024²). This also happens in the original: 3.57 s vs 2.81 s on an image after the first in the process. With one synchronization per block step 0 is the same as the others. It is not a cost of the runtime: it is most likely the GPU ramping its clocks back up after the pause between phases.
- **`empty_cache` between phases.** Without it (`--keep-gpu-memory`), the times are the same within 1%. It stays on because it keeps the VRAM peak between phases lower.
- **Overlapping the loading of the resident blocks with the text encoder.** The two phases read from the same disk, so overlapping them does not shorten the total.

## Campaign

All runs use the VRAM budget of 5.5 GiB and `O_DIRECT` reads. Each configuration runs in a new process.

### Full corpus with the proposed profile

Configuration: 6 GiB weight cache (adaptive), prompt cache with 16 entries, RSS threshold of 9 GiB.

**40/40 images identical to the reference.**

| Resolution | Original `group` | Phase 2 | **Phase 3** | Steady-state step (Phase 3) |
|---|---:|---:|---:|---:|
| 1024² (16) | 25.1 s | 26.3 s | **25.9 s** | 2.68 s |
| 1344×768 (12) | 24.6 s | 25.8 s | **23.4 s** | 2.62 s |
| 512² (12) | 9.4 s | 21.1 s | **7.5 s** | 0.72 s |
| Peak RSS | 37.7 GiB | 2.9 GiB | **8.5 GiB** | |
| Device VRAM peak | 4463 MiB | 5269 MiB | **5307 MiB** | |

**Caution:** in the corpus each prompt appears at several resolutions and with several seeds, so the prompt cache hits often. The medians of 1344×768 and 512² include the skipped text encoder. The sweep below instead uses only different prompts.

### Weight cache sweep: 8 prompts, all different

The mixed load consists of 4 images at 1024² followed by 4 at 512². The medians exclude the first image of the process.

| Cache | Peak RSS | Total 8 images | 1024²: total (text encoder) | 512²: total (step) |
|---|---:|---:|---:|---:|
| 0 | 2.45 GiB | 189.0 s | 26.1 s (2.05 s) | 21.0 s (2.17 s) |
| 3 GiB | 5.6 GiB | 167.5 s | 25.7 s (1.50 s) | 14.8 s (1.39 s) |
| 6 GiB adaptive | 8.5 GiB | 149.8 s | 25.2 s (0.71 s) | 9.6 s (0.72 s) |
| 6 GiB "DiT first" | 8.4 GiB | 146.5 s | 25.9 s (2.05 s) | 9.6 s (0.72 s) |

All configurations give 8/8 images identical to the reference.

**How to read the sweep:**
- **The value of the cache depends on the resolution.** At 512² 6 GiB of cache are worth 11 s per image. At 1024² they are worth 1.3 s, that is the text encoder.
- **Adaptive vs "DiT first".**
  - On a 1024²-only load the adaptive one saves 1.3 s per new prompt.
  - At the first switch to 512² it pays about 5 s once, because it reloads and registers the DiT blocks in place of the text encoder layers.
  - From then on the two policies coincide.
  - In this mixed load "DiT first" finishes 3 s earlier.
- **The choice.** The adaptive one stays the default, because 1024² is the native resolution of the model.

### Portable reader

File reading was moved to [`fileio.py`](../zimage_consumer/fileio.py), with two implementations:
- Linux: `pread` with `O_DIRECT`;
- Windows: `ReadFile` with `FILE_FLAG_NO_BUFFERING`.

Both are tested on a test file, both on the VAST and on the laptop. On the VAST the runtime with the new reader gives the same bits and the same times on three images.

The measurement harness now records the peak working set on Windows.

## What it means for the laptop

| Resource | Laptop | Proposed profile |
|---|---|---|
| VRAM | 6 GB | peak 5.3 GB (budget 5.5 GiB) |
| RAM | about 10.7 GiB free | RSS 8.5 GiB with 6 GiB of cache; 5.6 GiB with 3 GiB; 2.45 GiB without cache |

If the free RAM is less than about 10.5 GiB, a smaller cache is better.

On the laptop the ratios change, according to the estimates of Phase 0:
- the computation is about half;
- the PCIe is Gen4 x4, about 6.5 GB/s.

At 1024² the step will be even more limited by computation. At 512² the cache moves the limit from the disk to the PCIe. The planner measures computation and disk on the spot, so it adapts by itself.

## Reproduce

```bash
tools/phase3_campaign.sh   # full corpus + sweep, about 35 minutes on the VAST
```

The new options of `tools/capture.py` for the consumer runtime:
- `--ram-cache-gib`;
- `--cache-policy adaptive|dit-first`;
- `--prompt-cache-entries`;
- `--prompt-cache-dir`;
- `--keep-gpu-memory`;
- `--max-rss-gib`, which makes the run fail if the RSS exceeds the threshold.
