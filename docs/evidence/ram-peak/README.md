# The RAM peak over the budget at 5.5 / 8 GiB

0.2.0's quality run through the engine on the laptop (`tools/release_perf_check.py quality`, 5.5 / 8 GiB, the performance mode) recorded `process_rss_peak_GiB` 8.56 for cat-1024-s7: over the 8 GiB budget, and 8.70 with the code before the prompt fix. This directory finds where it came from. Short answer: the process already held it when the image started, and what held it was the quality tool's own SSIM, run between two images in the same process; inside the images the engine stayed within its plan. [performance.md#memory](../../performance.md#memory) says what the figures measure.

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
- **The planner** is unchanged: what the images take was within its figures.

The matrix measured after the fix is in [performance.md#memory](../../performance.md#memory).
