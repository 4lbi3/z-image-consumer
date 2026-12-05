# Exact mode: bit for bit under any budget

Exact mode must give the original's image bit for bit with any VRAM and RAM budget, at any resolution. When the budget is tight, a longer time is accepted.

Up to Phase 4 one gap remained: the VAE decode. With a tight VRAM budget it was not exact:
- at 1536², 65 dB instead of identity;
- at 2048², tiled.

Tests and runs are from December 4, 2026, on the VAST (RTX 3060 12 GB, budget emulated with the allocator limit). Manifests, comparison logs and the per-image table are in [evidence/exact](evidence/exact/).

**In short:**
- With `--vae-tiling exact` the decode is full-size, identical to the original with any VRAM budget. The measurements on this page are of the pool; the planned decode that replaced it is in [decode.md](decode.md).
- What does not fit in VRAM goes to *pinned* RAM mapped into the GPU's address space. The price is decode time: 15–48 s at 1536² instead of 2.3 s, 32–88 s at 2048² instead of 4.3 s.
- The full corpus (40 images) and the whole budget matrix are identical bit for bit to the original.

## Why the decode changed the bits

PyTorch's convolution on cuDNN first asks for the best algorithm according to the heuristics. If its workspace does not fit in memory, it does not fail: it moves on to the next algorithm. The result stays correct but the bits change. Below the 5 GiB limit, at 1536², this is exactly what happens. With an 11 GiB budget the same decode is identical (Phase 4).

The diffusers tiles are not a way out: they are a different computation, with per-tile normalizations and blending of the edges.

## The solution: memory that never runs out

[`zimage_consumer/overflow.py`](../zimage_consumer/overflow.py) is a CUDA allocator written for the decode only. It is plugged into PyTorch as a private pool (`torch.cuda.MemPool` with a custom allocator):
- as long as the budget allows, it allocates in VRAM (`cudaMalloc`);
- beyond that, it allocates mapped pinned RAM (`cudaHostAlloc` with `cudaHostAllocMapped`). With unified addressing that pointer is valid on the GPU too, so the same kernels read and write it over PCIe.

No allocation fails, so cuDNN always keeps its first algorithm, the same one the original picks with plenty of memory.

### Two measures against fragmentation

The first version was exact but used too much memory: at 1536² it held 9.6 GiB for a decode that uses 5.5. The normal allocator too, on a free card, reserves 9.7 GiB: the large blocks freed at the start are split for smaller requests and can no longer be released. If memory never runs out, PyTorch has no reason to free them.

1. **`max_split_size_mb:64` during the decode.** Large blocks are not split, so they stay releasable. The option is global: it is active only during the decode and is then restored.
2. **A refusal at the first request that does not fit in VRAM.** PyTorch then releases the unused segments of the pool and requests again: only what still does not fit goes to RAM.

At 1536² with 2 GiB of VRAM the total memory drops from 9.6 to 5.8 GiB and the RAM used from 7.8 to 4.6 GiB. The output stays identical.

### The result leaves the pool

The decoded image is copied out of the pool with the normal allocator, then the pool and all its memory are released. During the decode the runtime temporarily raises the limit of the PyTorch allocator: it is the pool itself that respects the budget, with the VRAM limit equal to what the budget leaves free.

## DiT with tight budgets

The DiT does not have this problem: cuBLAS and attention do not change algorithm with less memory; at worst, memory runs out. At 2048² with 3.5 GiB it did run out: the activations (about 1.8 GiB) plus the 3 streaming slots did not fit.

Now the runtime reduces the streaming slots (from 3 down to 1) when the budget is not enough. It is slower, because loading and computation overlap less, but the results do not change.

## Results

### Full corpus

With the current code and `--vae-tiling exact`, 5.5 GiB of VRAM and 6 GiB of cache: **40/40 images identical bit for bit** to the reference. This also closes the check left open after Phase 4.

### High resolution at 5.5 GiB

**8/8 identical** (109/109 tensors each, identical PNGs).

| 4 prompts | Original decode | Exact decode | Total | Peak VRAM |
|---|---:|---:|---:|---:|
| 1536² | 2.3 s | 21.7–22.0 s | 80–87 s | 5189 MiB |
| 2048² | 4.3 s (tiled) | 31.8–31.9 s | 153 s | 5095 MiB |

### Budget matrix

Images: `cat-512`, `hanfu-1024`, `neon_sign-wide` (1344×768), `hanfu-1536`, `hanfu-2048`. Each combination is a new process.

| VRAM | RAM cache | Identical | Decode 1536² | Decode 2048² | Peak RSS |
|---:|---:|---|---:|---:|---:|
| 3.0 GiB | 0 | 4/4 (without `neon_sign-wide`) | 48.0 s | 77.4 s | 11.5 GiB |
| 3.5 GiB | 0 | 5/5 | 17.9 s | 88.1 s | 10.9 GiB |
| 3.5 GiB | 6 GiB | 4/4 (without 2048²) | 17.8 s | — | 11.7 GiB |
| 4.5 GiB | 0 | 5/5 | 15.4 s | 85.6 s | 8.5 GiB |
| 4.5 GiB | 6 GiB | 5/5 | 15.3 s | 85.3 s | 14.2 GiB |
| 5.5 GiB | 0 | 5/5 | 22.0 s | 32.1 s | 8.5 GiB |
| 5.5 GiB | 6 GiB | 5/5 | 22.0 s | 31.7 s | 14.4 GiB |

Notes on the table:
- **The 2048² at 3.5 GiB** stopped in the DiT because memory ran out; with the adaptive slots it went down to 1 slot and is identical (218 s). With 6 GiB of cache it was not repeated.
- **At 3.0 GiB** the 2048² uses 1 slot and no resident block: the step stays compute-bound (137 s of denoise against 120 s).
- **The case that justifies the mode.** At 3.0 GiB even the 1024² does not fit in VRAM: 1 GiB of the decode goes to RAM (5.8 s instead of 0.7 s). Without the pool, cuDNN would have silently changed algorithm even at 1024².

| VRAM | 2048²: slots | Resident | Decode RAM | RSS without cache |
|---:|---:|---:|---:|---:|
| 3.0 GiB | 1 | 0 | 9.0 GiB | 11.5 GiB |
| 3.5 GiB | 1 | 0 | 8.5 GiB | 10.9 GiB |
| 4.5 GiB | 3 | 1 | 6.0 GiB | 8.5 GiB |
| 5.5 GiB | 3 | 4 | 6.0 GiB | 8.5 GiB |

At 2048², VRAM and RAM together must cover about 10 GiB for the decode alone. With 3–3.5 GiB of VRAM the process goes over 10 GiB of RAM.

Images up to 1344×768 do not change time noticeably: their decode fits in VRAM anyway (0.5–0.95 s).

### What it costs in RAM

The RAM the decode borrows adds to the weight cache. At 2048² with 4.5–5.5 GiB of VRAM about 6 GiB of pinned RAM are needed: with 6 GiB of cache the process reaches 14.4 GiB. Without cache it stops at 8.5 GiB.

The RAM budget (next step) will therefore have to take the decode into account: in exact mode, at high resolutions the weight cache must leave room for the decode.

### The time depends on where the tensors end up

More VRAM does not always mean a faster decode. At 1536² the decode is faster with 4.5 GiB (15 s) than with 5.5 GiB (22 s). What matters is which tensors end up in RAM, not how many: the tensors allocated last, at full resolution, are the most read.

A smarter choice of what to put in RAM could reduce the time. It needs to be studied together with the time model.

**Update.** The cause is explained in [budget.md](budget.md#the-exact-decode-at-high-resolution): the cuDNN workspaces that ended up in mapped RAM, which the kernels write at 2.7 GB/s. Since December 5, `--vae-tiling exact` uses the planned decode ([decode.md](decode.md)): same bits, regular and much shorter times, and no more pool except when a workspace alone does not fit in VRAM.

## Reproducing

```bash
# Full corpus and budget matrix (about an hour and a half on the VAST)
tools/exact_matrix.sh
# A single image in exact mode
.venv/bin/python tools/capture.py models/Z-Image-Turbo benchmarks/corpus-highres.json runs/ex \
    --runtime consumer --vram-budget-gib 4.5 --vae-tiling exact --items hanfu-2048-s42
.venv/bin/python tools/compare_runs.py runs/reference-highres runs/ex --expect hanfu-2048-s42
```

## First test on the laptop

On December 4, 2026, on the target laptop: RTX 3060 Laptop 6 GB, Windows 11, driver 595.79, 10.9 GiB of free RAM. Same stack as the VAST (torch 2.15.0+cu132, Python 3.12), weights copied from the VAST and verified with the SHA-256 of `CONVERSION.json` (21/21). All tests are in exact mode, with a VRAM budget of 5.5 GiB.

| Image | RAM cache | Total | Step | Decode | Decode RAM | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| 1024² (2 seeds) | 0 | 38–40 s | 4.0 s | 0.8–1.1 s | 0 | 2.3 GiB |
| 1024² (3 images) | 6 GiB | 32 s at steady state | 3.4 s | 1.0 s | 0 | 8.3 GiB |
| 1536² | 0 | 93 s | 7.8 s | 25.7 s | 2.3 GiB | 4.5 GiB |

**What works.** The runtime runs on Windows without changes: reader with `FILE_FLAG_NO_BUFFERING`, registered pinned RAM, exact decode with mapped RAM. Mapped `cudaHostAlloc` holds up to 6 GiB, at about 0.2 s per GiB. The only error was in the tools: text reads without an explicit encoding, which on Windows use cp1252 and fail on the Chinese corpus. Now all text files are read and written in UTF-8.

**The same images with and without cache.** On the laptop the PNGs with 6 GiB of cache are identical to those without cache: the cache does not change the bits here either. They differ from the PNGs of the VAST, as expected on a different GPU; on the laptop the images are identical to the original run on the same card ([references.md](references.md#the-original-on-the-laptop)).

**What is different from the VAST.**
- **Compute runs at the same speed**: 80 ms per block at 1024², as on the VAST.
- **The disk is the limit**: about 2.3 GB/s. Without cache each 1024² image reads 83 GB and the GPU waits for the weights for 26 s out of 33. With 6 GiB of cache the wait drops to 18 s and the step to 3.4 s. With more free RAM the cache could grow further.
- **The CUDA context on Windows takes 1013 MiB**, against a few hundred on Linux. With a 5.5 GiB budget, 4.1 GiB remain for the tensors, so 7 resident blocks instead of 9. Here the display uses the integrated GPU (0 MiB used on the NVIDIA at idle), so the budget could rise toward 5.8–5.9 GiB.
