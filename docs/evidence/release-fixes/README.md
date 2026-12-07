# Checks of the 0.2.0 review's fixes on the laptop

These checks ran on 2026-12-07, on branch `claude/release-fixes-996696` at the commits that fix review-020 (the Version 0.2.0 commit, 582799f, and before).

**Hardware and software:** RTX 3060 Laptop 6 GB, Windows 11. The main checkout's `.venv`: torch 2.15.0+cu132, triton-windows 3.9.0.post30.

**Budgets:** 5.5 GiB of VRAM and 8 GiB of RAM.

**Prompt:** the corpus's hanfu, 1024², seed 42.

**Paths:** in the logs, `SCRATCH` stands for a temporary directory. The machine profiles are not published, because their `name` is the host name.

## Results

| Check | Result |
|---|---|
| Unit suite, `.venv/Scripts/python.exe -m unittest discover -s tests` | **383 tests, OK**, 5 skipped ([unittest.txt](unittest.txt)) |
| Exact, command line, the main checkout's `models/` and `profile.json`; the planner chose the DF11 transformer | **pixels `1f2f553f…`**, 35.8 s (38 planned) ([log](cli-exact-df11.txt)) |
| The same, `--no-lossless` (bf16 transformer) | **pixels `1f2f553f…`**, 35.0 s (40 planned) ([log](cli-exact-bf16.txt)) |
| Performance with ConvRot, empty compile cache (cold 1) | ConvRot, step 7 reused, full-frame decode: 39.0 s (42 planned); pixels `7bcd2fc2…` ([log](cli-convrot-cold-1.txt)) |
| The same, in a new process, with cold 1's compile cache | 22.3 s (27 planned, with 3.5 s for the cached compile and the process's start); pixels `7bcd2fc2…` ([log](cli-convrot-second-process.txt)) |
| The same, the code before the fixes (9667498), with cold 1's cache | pixels `7bcd2fc2…`, 22.0 s ([log](cli-convrot-before-fixes.txt); the log holds two runs, and only the second used ConvRot) |
| Performance with ConvRot, empty compile cache again (cold 2) | 38.8 s (42 planned); **pixels `be127e1e…`, the same as r4** ([log](cli-convrot-cold-2.txt)) |

Seconds, memory and pixel hashes of every image are in [images.jsonl](images.jsonl).

**Memory.** Every image stayed within its budget:

| | ConvRot images | Exact images |
|---|---|---|
| PyTorch's peak reserved VRAM | 3.49–3.57 GiB | 3.79 and 3.98 GiB |
| Peak RSS (`process_rss_peak_GiB`) | 7.55–7.64 GiB | 7.42 and 7.63 GiB |

The peak RSS is the new value: the engine samples the process's RSS every 50 ms during the image.

## How ConvRot was set up

The main checkout has its own int8 conversion, not Comfy-Org's file. The Comfy-Org file was therefore installed with this branch's model manager into a scratch models directory: `python -m zimage_consumer models install transformer-convrot --models SCRATCH/mm`. This downloaded 6.38 GB, then ran the import and recorded the files.

A second scratch directory holds two directory junctions: one to the main checkout's `Z-Image-Turbo`, one to that ConvRot. In it, the manager's Triton task (`Manager.install_triton`) did three things:

- it found Triton already at the pin, so it installed nothing;
- the GPU check passed;
- it measured ConvRot into a copy of the machine profile:
  - 8.2 s per compile cold, and 0.50 s from the cache;
  - the block time.

So the compile cache and the profile in the main checkout were not touched.

## What this shows

- **The exact mode's bits did not change.** Both exact images give `1f2f553f…`: with the DF11 transformer the planner chose, and with the bf16 one.
- **The fixes did not change ConvRot's bits.** With the same compile cache, the code before the fixes gives the same pixels as the code after them (`7bcd2fc2…`).
- **ConvRot's bits depend on its compile.**
  - Two cold compiles of the same code, weights and profile gave two images: `7bcd2fc2…` and `be127e1e…`. The second is r4's hash.
  - Within one compile cache the bits repeat, across processes too. r4 saw the same.
  - The likely cause is that inductor picks some kernel configurations by timing them when it compiles. Another choice sums in another order.
  - The performance mode never promised bits. This is now written in the release notes' known limits.
- **The process's start cost:**
  - In this run's second process, the denoise took 14.2 s. The plan gave 11.9 s for the blocks, 1.0 s for the two cached graphs and 2.5 s for the start (`compile_start_s`).
  - That puts the start at about 1.3 s here. In r4 it was about 6 s in the denoise, and 1.8–3.4 s over the plan's totals.
  - The 2.5 s default sits between them. `tools/calibrate.py` does not measure it yet.
  - This image's total was over-predicted by 4.7 s (27 against 22.3 s), within the plan's "Approximate" badge.
