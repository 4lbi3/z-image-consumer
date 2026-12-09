# The RAM peak over the budget at 5.5 / 8 GiB

0.2.0's quality run through the engine on the laptop (`tools/release_perf_check.py quality`, 5.5 / 8 GiB, the performance mode) recorded `process_rss_peak_GiB` 8.56 for cat-1024-s7: over the 8 GiB budget, and 8.70 with the code before the prompt fix. This directory finds where it came from. Short answer: the process already held it when the image started, and what held it was the quality tool's own SSIM, run between two images in the same process; inside the images the engine stayed within its plan. [performance.md](../../performance.md#host-ram-what-the-figures-measure) says what the figures measure.

`ram_trace.py` (here, not a maintained tool) runs the engine on the items given, in one process, and samples the RSS every 20 ms. For each image it writes: the plan's RAM figures; the RSS before and after the image and its peak, with the phase of the peak (load, encode, each step, decode) and each phase's maximum; the RAM cache's bytes; and the pinned buffers made and closed. On Windows it also writes the private memory (psutil's `private`, the commit charge) at the peak and at its own maximum, and the lifetime peak of the working set (`peak_wset`). With `--probe` it measures each image against references, as the quality run did. No prompt and no path is written: items are corpus ids.

## The VAST does not reproduce it

The same 8 items in the quality run's order at 5.5 / 8 GiB, 6 GiB card emulated with an 8 GiB cap:

| Run | Text encoder | Planned RAM peak | Highest RSS peak |
|---|---|---|---|
| [ram-5.5-8](vast/ram-5.5-8.jsonl) | bf16 | 7.75 | 7.72 |
| [ram-fp8-5.5-8](vast/ram-fp8-5.5-8.jsonl) | fp8 (as the laptop) | 7.61 | 7.54 |
| [ram-slow-5.5-8](vast/ram-slow-5.5-8.jsonl) | fp8, with the laptop's disk speed in the profile (1.6 GiB/s) | 7.61 | 7.54 |

## The laptop, the engine alone

[trace-5.5-8](laptop/trace-5.5-8.jsonl): the 8 items without the comparisons. Highest RSS peak 7.52 GiB (the first image's decode), against 7.71 planned. From the second image on, Windows trimmed the working set from 7.49 to 6.45 GiB while the RAM cache stayed at 5.46 GiB: the working set counts what is resident, not what is allocated.

## The laptop, as the quality run

[quality-repro-5.5-8](laptop/quality-repro-5.5-8.jsonl): the same items, each compared with its exact reference in the same process (`--probe`), as `release_perf_check.py quality` does. This reproduced it:

| Item | RSS when the image started | RSS peak (phase) | RSS after the image | RSS after the comparison | Private memory: at the peak, its maximum |
|---|---|---|---|---|---|
| cat-1024-s42 | 0.85 | 7.60 (decode) | 7.57 | 7.66 | 3.07, 6.33 |
| hanfu-1024-s42 | 7.66 | 7.66 (decode) | 7.63 | 7.65 | 3.05, 6.31 |
| hanfu-512-s42 | 7.65 | 7.65 (load) | 7.31 | 7.49 | 2.82, 6.61 |
| neon_sign-wide-s42 | 7.49 | 7.84 (decode) | 7.82 | **8.56** | 3.23, 6.66 |
| cat-1024-s7 | **8.56** | **8.56** (step 1) | 7.61 | 7.68 | 7.29, 7.37 |
| hanfu-1024-s7 | 7.68 | 7.68 (step 0) | 7.61 | 7.68 | 6.17, 6.29 |
| hanfu-1024-s1234 | 7.68 | 7.68 (step 0) | 7.61 | 7.68 | 6.17, 6.29 |
| neon_sign-wide-s7 | 7.68 | 7.68 (decode) | 7.67 | 8.56 | 3.07, 6.45 |

- **cat-1024-s7's 8.56 GiB was there before the image.** It is the RSS after the previous image's comparison (neon_sign-wide-s42, 1344×768), and the sampler's first reading (the peak's phase is that of the highest sample, here equal to the start to 0.01 GiB). It went at the image's step 1 (7.61 after it).
- **The comparison made it.** The quality tool's SSIM blurred five float64 images with a 2-D 11×11 convolution on the CPU: about 0.9 GiB of temporaries at 1024² and 1344×768. The working set's lifetime peak rose during the comparisons (8.58 after the first, 8.63 after neon_sign-wide-s42), never during an image.
- **Inside the images the engine kept to its plan:** working set at most 7.84 GiB (a decode), against 7.71 planned with a 0.25 GiB margin in the 8 GiB check; private memory at most 6.66 GiB, outside cat-1024-s7.

Why the process still held the SSIM's memory after the comparison on Windows, and not on the VAST, was not established. Alone, on the CPU, the same SSIM raised the lifetime peak by about 0.9 GiB and released it after.

## The fix

- **The quality tool:** its SSIM blurs with two 1-D passes of the same Gaussian (the 11×11 window is their outer product). The values are the same (to about 1e-16; `tests.test_gate` checks it against the 2-D window), without the 2-D convolution's temporaries.
- **The engine's report:** besides `process_rss_peak_GiB` it records `process_rss_start_GiB` (the RSS when the window started: what the process already held) and `process_private_peak_GiB` (the private memory's peak, sampled with it), and names the RSS (`rss_metric`: `working set` on Windows). A peak at the start of an image now shows as such.
- **The engine, before each image:** it releases what it can (Python's garbage, the C heap's free memory), counts what the process still holds beyond the plan's figures as part of the process (`memory.held_MiB` in the plan), and shrinks the RAM cache before the measure starts when the plan keeps a smaller one. What the images took was within the planner's figures; these make an image start within them too.

## Memory held when an image starts

[held_check.py](held_check.py) runs a sequence in one process, as the server does: `ITEM:MODE:VRAM/RAM` images (`xN` a group of N prompts), `hold:GiB` to keep that much memory in the process between images, as a tool run beside the engine would, and `free` to let it go. Each image's line has the plan's RAM peak and `held_MiB`, and the three RAM figures.

**Before the held-memory changes** (the laptop, [sequence-5.5-8](laptop/sequence-5.5-8.jsonl), [sequence-4-6](laptop/sequence-4-6.jsonl)): a 2048² exact image at 14 GiB, then 1024² and 1344×768 performance images, a group of four, 2048² performance and 1024² exact at the smaller budget. Every image stayed within its budget; the working set peaked at 7.82 GiB at 5.5 / 8 and 4.61 at 4 / 6, the private memory at 6.90 and 5.43. After the 2048² image (peak 9.68 and 11.56 GiB) the next started at 4.73 and 0.51 GiB. A 2048² exact image needs 11.6 GiB and is refused at 8.

**The same on the VAST**, first run, with `held_MiB` counted but no early shrink: a 1024² image at 5.5 / 8 after a 2048² exact one at 5.5 / 14 started at 9.87 GiB, over its budget: the cache the larger budget had filled was evicted only inside the image's load. Hence the early shrink.

**With the changes** ([laptop/held-5.5-8](laptop/held-5.5-8.jsonl), [laptop/held-4-6](laptop/held-4-6.jsonl), [vast/held-5.5-8](vast/held-5.5-8.jsonl), [vast/held-4-6](vast/held-4-6.jsonl)), working set peak / private peak:

| Step | Laptop 5.5 / 8 | Laptop 4 / 6 | VAST 5.5 / 8 | VAST 4 / 6 |
|---|---|---|---|---|
| 1024² performance | 7.57 / 6.41 | 5.61 / 5.35 | 7.52 / 1.49 | 5.48 / 1.44 |
| 0.9 GiB held, then 1024²: `held_MiB`, the image | 816: 7.72 / 7.24 | 816: 5.70 / 6.26 | 799: 7.68 / 2.36 | 796: 5.70 / 2.35 |
| 2048² exact at 14 GiB, then 1024² at the budget: `held_MiB`, the 1024² image | | | 204: 7.61 / 1.47 | 200: 5.37 / 1.55 |

With 0.9 GiB held the plan counted about 0.8 GiB, the RAM cache gave it up before the image (laptop 5.46 → 4.69 GiB at 5.5 / 8), and the working set stayed within the budget. The held memory is private and the cache is not (on Windows it is a pagefile-backed section), so the private figure rose by the held 0.9 GiB: 6.26 at 4 / 6, over the budget by the test's own allocation. (In these runs the step after `free` still counted the memory on the laptop: the script kept a reference to it until a fix on the VAST.)

The VAST columns are from a second run, on 2026-12-08, for external review 5. It used the planner that reserves a new runtime's staging buffers (see the VRAM section below) and the same sequences. The working-set peaks are within 0.06 GiB of the first run's. In both runs the 2048² exact image at 5.5 / 14 peaked at 13.8 GiB against 13.58 planned: within the budget, inside the 0.25 GiB margin of the planner's check.

## What the plan credits (external review 6)

`Machine.base_rss` is a peak: the calibration's fresh process, with its CUDA context, making a 512² image with no cache. The plan compares the RSS with the process's own start instead (`start_rss`, measured with the CUDA context, before any runtime and the warm-up), and credits what runtimes bring by the end of their first image, one number capped at `base_rss - start_rss`: a runtime's growth while it is there, and after its close what it left of what it had brought. Everything else above the start is held and goes into the plan (`held_MiB`, `held_from`).

Measured on the VAST on 2026-12-08 (RTX 3060, `base_rss` 2.448 GiB, 512² bf16 at 4 / 14 GiB, one process, each reading after `release_host_memory`):

| Point | RSS GiB |
|---|---|
| after the imports / `Engine(...)` with its CUDA context (`start_rss`) | 0.51 / 0.93 |
| first runtime: image start / peak / RAM cache / quiet after | 0.93 / 13.56 / 11.08 / 13.55 |
| after its close | 1.73 |
| second runtime: image start / peak / RAM cache / quiet after | 1.73 / 12.77 / 10.29 / 12.76 |
| after the closes of runtimes 2 to 5 | 1.73, 1.74, 1.74, 1.74 |

The peak less the cache is 2.48 GiB for every runtime: the 0.80 GiB the first runtime left (the CUDA libraries and kernels its image loaded) is reused by every later one, and does not grow. Counted as held, it took 0.79 GiB of RAM cache from every plan after a swap (11.08 → 10.29 GiB); credited, the plans after a swap are the first one's. `tests/test_held_ram.py` (`Credit`) runs this sequence.

The same five runtimes with the credit ([credit_check.py](credit_check.py), [vast/credit-5-runtimes.jsonl](vast/credit-5-runtimes.jsonl), 135 s): every runtime planned with nothing held, took the same 11.08 GiB RAM cache and peaked at 13.56 GiB against 14; the credit was 0.785 GiB after the first close and 0.791 after the fifth, under its cap of 1.524.

Not credited: what arrives between runtimes (ConvRot's graph after the warm-up, 410 MiB; a tool run in the same process), what arrives after a runtime's first image or its cancel, what a runtime whose first image did not end leaves, and ConvRot's graph when a first image loads it (512 MiB of that image's growth, `WARM_UP_RAM`). The residual risk: a leak inside a runtime's first image is credited up to what is left of the cap (here 1.52 GiB, less the 0.80 GiB left and the next runtime's staging), and so is any other memory a first image loads that a runtime of other weights does not reuse. Growth beyond the cap is counted in full.

The laptop, two runtimes at 4 / 8 GiB ([laptop/credit-2-runtimes.jsonl](laptop/credit-2-runtimes.jsonl), 55 s): the first runtime left 0.71 GiB after its close, under the cap of 1.35 GiB (`base_rss` 2.21 less a start of 0.85). The second runtime was planned with nothing held, took the same 5.42 GiB RAM cache as the first, and peaked at the same 7.51 GiB against 8, 2.09 GiB less its cache; the RSS after each close was 1.57 GiB. Windows behaves as the VAST: what the first runtime leaves is reused, not held.

## VRAM: the device against the allocator

External review 5 asked what the 2048² exact image at 4 GiB of VRAM used. Its VRAM figure, `gpu_peak_GiB`, is PyTorch's reserved peak: 4.14 GiB on the VAST and 4.16 on the laptop, above the 4 GiB budget. The exact decoder runs a convolution whose cuDNN workspace does not fit in VRAM in an overflow pool, which puts it in mapped host RAM (`cudaHostAlloc`). PyTorch counts that pool's segments as reserved device memory. The reserved peak alone therefore cannot say how much VRAM the process used.

`held_check.py` now records three figures for each image:

- `allocator_peak_gib`: the reserved peak, as before (it was `vram_peak_gib`);
- `mapped_host_peak_gib`: the most mapped host RAM the overflow pool held at once;
- `device_peak_gib`: the GPU's used memory as its driver counts it (NVML), sampled every 2 ms during the image, less what was used before the process made its CUDA context. This is VRAM only, the process's context included, as the budget counts it. `within_vram` compares it with the budget.

Its first line checks that the two are apart. On the VAST, 256 MiB allocated in the overflow pool with no VRAM allowed raised the reserved bytes by 256 MiB, the pool's mapped host RAM by 256 MiB, and the device's used memory by 16 MiB.

The VAST, both sequences ([vast/held-4-6](vast/held-4-6.jsonl), [vast/held-5.5-8](vast/held-5.5-8.jsonl)), in GiB:

| Image | VRAM budget | Allocator peak | Mapped host peak | Device peak | Planned (context + cap) |
|---|---|---|---|---|---|
| 1024² performance (each of four) | 4 | 2.96–2.98 | 0 | 3.13–3.15 | 3.62 |
| 2048² exact | 4 | 4.14 | 4.00 | **3.57** | 3.62 |
| 1024² performance (each of four) | 5.5 | 4.52–4.68 | 0 | 4.70–4.86 | 5.12 |
| 2048² exact | 5.5 | 4.91 | 0 | 5.08 | 5.12 |

- **The 4.14 GiB is mostly not VRAM.** At 4 GiB the 2048² exact decode held 4.00 GiB of cuDNN workspace in mapped host RAM. The device peaked at 3.57 GiB, within the budget and under the plan's 3.62. At 5.5 GiB the workspace fit in VRAM, and nothing went to host RAM.
- **Every image's device peak was within its budget and under the plan's figure.** The device figure is higher than the allocator's when nothing is mapped, by about 0.17 GiB. Most likely this is the CUDA context and the kernels the driver loaded, which the allocator does not count.
- **Which GPU.** Since external review 6 the tool reads the GPU the engine runs on: it reads every GPU's used memory before the process makes its CUDA context, then matches PyTorch's device to its NVML device by UUID and checks their PCI bus ids (`device_identity` on the first line). Until then it read NVML's first GPU, whatever `CUDA_VISIBLE_DEVICES` chose: on a host with two GPUs, an idle first one could have given `within_vram: true` for an image over its budget on the second. When the identity does not match, or a sample fails, the line has no device figure and no `within_vram` (null, with `device_error`). The VAST's 2048² exact image at 4 GiB again, with the GPU matched ([vast/held-2048-4-matched](vast/held-2048-4-matched.jsonl)): allocator 4.14, mapped host 4.00, device 3.57 GiB, as in the run above. The VAST has one GPU, so the earlier runs read the right one.
- **Only on a GPU the run has to itself (external review 7).** The other programs' use is read once, before the engine is built; the drift check's first reading comes after it. A program that gives memory back in between goes unseen, and every later peak would have that memory subtracted (the review's case: a 4.5 GiB peak at a 4 GiB budget reported as 3.5 GiB, within). The tool cannot see other programs while it runs, so since review 7 `device_peak_gib` and `within_vram` are given only with `--exclusive`, the operator's word that nothing else uses the GPU during the run (on the VAST: under its GPU lock, as the runs above were). Without it they are null, `device_error` says why, and `device_used_peak_gib` is the whole device's peak, other programs included.
- **What this does not show.** The device figure is sampled. A peak shorter than 2 ms could fall between two samples. This is a bound of the sampling, not a proof. It counts the whole GPU less what was used before the process started (377 MiB on the VAST at that moment). The VAST's GPU lock kept other GPU work off it during the run, but a process that started or stopped during the run would shift the figure. The laptop's 4.16 GiB was not measured again: in the laptop's slot after external review 6, 2048² exact needed at least 11.6 GiB of RAM and other programs left 9.6 GiB free, so the planner refused it. Its decode makes the same placement decisions for the same shapes and limit, but its device peak there is not established.

The server on the laptop ([warm-up/laptop/server-first](../warm-up/laptop/server-first.jsonl)), four 1024² images at 4 / 6: working set at most 5.61 GiB, private 5.39, VRAM 2.35 GiB (the allocator's peak).
