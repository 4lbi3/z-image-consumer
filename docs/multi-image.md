# Several images at once: one read of the weights for a group

Branch `exp/multi-image`, December 6, 2026. When several images of the same size are asked
for together (several seeds, several prompts), each streamed weight block is read **once per
step for the whole group** instead of once per image. Every image of a group is still,
bit for bit, the image made alone.

## The idea

On the laptop the transformer mostly waits for the disk: at 512² with no RAM cache an image
reads 80.6 GB, and a step costs the time to read the blocks that are not on the GPU,
whatever the image does with them. FlexGen (Sheng et al., *FlexGen: High-Throughput
Generative Inference of Large Language Models with a Single GPU*, ICML 2023) schedules the
computation of a batch in a *zig-zag* order: a block runs for every sequence of the batch
before the next block is loaded, so each block's weights cross the slow link once for all.

Here the same order runs **images, one after the other, never batched**. Inside each
denoising step:

```
block 0: image 1, image 2, ..., image N
block 1: image 1, image 2, ..., image N
...
block 33: image 1, ..., image N
```

PyTorch does not promise that a batched computation gives the bits of the single ones
([numerical accuracy notes](https://pytorch.org/docs/stable/notes/numerical_accuracy.html#batched-computations-or-slice-computations)),
and cuBLAS and the attention kernels choose other algorithms for other shapes. So nothing
is batched: every image runs the same kernels, on the same shapes and inputs, as alone.

## How it runs

The pipeline and the models stay diffusers' and transformers', unmodified
([`zimage_consumer/group.py`](../zimage_consumer/group.py),
`ConsumerRuntime.generate_group` in [`runtime.py`](../zimage_consumer/runtime.py)):

- **One thread per image, one baton.** Each image runs the whole `ZImagePipeline` call in
  its own thread, with its own pipeline object (the same modules, its own scheduler) and its
  own CUDA generator seeded with its seed. The threads hand a baton to each other: exactly
  one runs at any time, and its kernels go to the same default CUDA stream, in the order it
  issues them. A thread is a coroutine here, not parallelism.
- **The turn passes before every block.** The runtime's forward pre-hook of every
  transformer block and text encoder layer hands the turn to the next image. Image 1 runs
  block k, hands over at block k+1; image 2 runs block k; ...; image N hands back to image 1,
  which runs block k+1. So a block runs for all the images before the next runs for any.
- **One load per block and step.** The first image that runs a streamed block acquires it
  from the streaming engine (its slot is filled once, from the RAM cache or the disk); the
  slot is released after the last image ran it. The loader thread, the slots, the events
  and the order of the loads are the single image's; a slot is only held longer.
- **Per-image state.** What lives between two blocks stays in each image's thread, as local
  variables of diffusers' `forward`: the image tokens after the noise refiners, the caption
  after the context refiners, the unified sequence, their RoPE tables, the timestep
  embedding, the latents and the scheduler. The context refiner's reuse (its output is
  reused from step 2 when its inputs are bitwise equal) is kept per image.
- **The text encoder in one pass.** Before the images, the distinct prompts of the group
  that are not in the prompt cache are encoded in one pass over the 35 Qwen3 layers: each
  layer runs every prompt in turn, one prompt at a time. The outputs (exact bytes, the
  layer-34 states the pipeline uses) are kept for the group; each image's own call then
  reads its prompt's output, as from the prompt cache.
- **Barriers.** The transformer phase ends when every image has finished its eighth step;
  then the images decode one after the other, each with the planned exact decode and the
  VRAM left at that moment. The text pass waits until every prompt that needs it is there.
- **Failure and cancel.** An exception in one image (out of memory, a cancel between two
  steps) stops the group: the others raise at their next turn, the runtime closes the open
  phase, and the first error is raised.

What a group changes is only *when* each kernel is issued, and where weights wait: the
same property the exact mode already relies on for the RAM cache, the slots and the
resident blocks.

## What each image keeps between blocks

Measured from diffusers' `ZImageTransformer2DModel.forward` (the variables alive at a
block boundary) and the pipeline:

| State | Size per image |
|---|---|
| Image tokens after the noise refiners `x`, bf16 | 7680 B per image token |
| Caption after the context refiners, bf16 | 7680 B per caption token |
| Unified sequence `[x, caption]`, bf16 | 7680 B per token |
| RoPE tables of the three, complex64, 64 entries | 512 B per token each |
| Timestep embedding, caption mask, positions | under 1 MiB |
| Latents (float32), prompt embeddings, scheduler | 1–4 MiB |
| The thread's cuBLAS workspace | 8.1 MiB (counted 16) |

That is about `2 × 8192 B` per token of the sequence (`budget.IMAGE_STATE_BYTES_PER_TOKEN`),
plus 16 MiB per thread (`IMAGE_THREAD_BYTES`):

| Size | Tokens (caption 128) | State per image | Group of 2 | Group of 4 | Group of 8 |
|---|---:|---:|---:|---:|---:|
| 512² | 1,152 | 18 MiB | 50 MiB | 118 MiB | 254 MiB |
| 1024² | 4,224 | 66 MiB | 98 MiB | 262 MiB | 590 MiB |
| 2048² | 16,512 | 258 MiB | 290 MiB | 838 MiB | 1,934 MiB |

The last three columns are `budget.group_reserve`: the other images' state plus every
thread's workspace, on top of the activations of the image that runs a block (which the
single image already reserves). In the text encoder a prompt is padded to 512 tokens and
keeps its 36 hidden states until its last layer: 96 MiB per extra prompt
(`TEXT_STATE_BYTES`).

## The planner

`budget.plan(..., images=N)` plans a group, with the single image's rules:

- **VRAM.** The layout (slots, resident blocks) is computed with the activation reserve plus
  `group_reserve(tokens, N)`: a larger group keeps fewer blocks resident. The smallest VRAM
  budget grows by the same amount (`minimum_vram_gib`); the text encoder's slots by
  `text_group_reserve`.
- **The decode.** When the first image is decoded, the latents and the prompts of all the others
  are in VRAM: 6 MiB each at 1024² with 512 tokens. `vae_live` leaves room for them, in the plan
  and in the run, so both place the same tensors in host RAM
  ([measured](evidence/img2img/vast-review/groups.json)).
- **Time.** The same event simulation (`simulate`), with each unit's compute multiplied by N
  and its bytes read once: the disk time is the single image's, the compute N times. The
  text pass reads the layers once and computes every prompt; the fixed costs per step, the
  decode and the post-processing count once per image; loading the resident blocks and the
  first step's clock ramp, once per group.
- **Slots.** The planner chooses the transformer's streaming slots (1 to 3, see
  [budget.md](budget.md#streaming-slots)) for the group, not for one image: every count is
  planned with the group's reserve and its compute, and fewer slots win only by
  `SLOT_MARGIN`. A group holds a slot for N images' compute, so its best count can differ
  from one image's. The waits of the slots' time model hold per image: a streamed block's
  slot is released after the last image's launch (`launch_s` × N), and from the second step
  every image's context refiner check waits for the GPU (counted once, after the group's
  compute of that block: the waits of the earlier images overlap it).
- **RAM.** The finished images wait in RAM until the group ends (3 bytes per pixel each).
  Nothing else grows: the RAM cache serves every image.
- **The group size.** `budget.plan_group` plans every size from 1 to 8 for the images asked
  for (`group_sizes`: as even as possible, 7 by 4 is 4 + 3) and takes the smallest size
  whose total time is within 3% of the fastest. A group gives its images only at its end,
  so a larger group must be worth its wait; when the step is already compute-bound, groups
  stop helping and the planner stays at smaller sizes. A size that does not fit the budgets
  ends the search.
- **Performance mode: no ConvRot, no step cache.** A group runs its images on worker
  threads, where neither ConvRot's compiled blocks nor the step cache has been run on a GPU,
  so `budget.plan` offers both for one image only. A group in the performance mode uses the
  FP8 weights, the exact ones and the tiled decode. When ConvRot is the only transformer
  installed (the performance pack alone), a group is refused ("ConvRot runs one image at a
  time") and `plan_group` makes the images one at a time.

### Estimates on the laptop

The laptop's profile (`tests/data/laptop-machine.json`, from `logs/laptop-calibrated3.json`),
exact mode, VRAM 5.5 GiB, first image of a process excluded. `python -m zimage_consumer.budget
--machine profile.json --size 512x512 --vram 5.5 --ram 4 --images 4`. Times in seconds for
the whole group, with the time per image:

| Size, RAM | 1 image | Group of 2 | Group of 4 | Group of 8 | Planner, 8 images |
|---|---:|---:|---:|---:|---|
| 512², 4 GiB | 36.1 | 37.2 (18.6) | 40.6 (10.2) | 59.6 (7.5) | groups of 8: 60 s instead of 289 |
| 512², 6 GiB | 27.5 | 28.6 (14.3) | 33.2 (8.3) | 58.6 (7.3) | groups of 8: 59 s instead of 220 |
| 512², 8 GiB | 20.1 | 21.2 (10.6) | 32.3 (8.1) | 57.7 (7.2) | groups of 8: 58 s instead of 161 |
| 1024², 4 GiB | 37.9 | 54.2 (27.1) | 103.2 (25.8) | 201.0 (25.1) | groups of 4: 206 s instead of 303 |
| 1024², 8 GiB | 29.6 | 52.3 (26.2) | 101.2 (25.3) | 199.1 (24.9) | groups of 4: 202 s instead of 237 |
| 2048², 5.8 / 12 GiB | 135.3 | 268.2 (134.1) | 533.7 (133.4) | 1082 (135.3) | one at a time |

- **512² is where groups pay:** a step reads the same bytes for 1 or 8 images, so up to 4–5
  times more images per hour. From 4 images on, the step becomes compute-bound (8 × 32 blocks
  of 0.1 s).
- **1024²** is compute-bound already with a few GiB of RAM cache: a group saves the text
  pass, the resident loads and the step's disk stalls, 15–30%.
- **2048²** is compute-bound and its state is large: no gain, the planner stays at one.

### Measured on the laptop

December 6, 2026, with the compressed weights' test ([compression.md](compression.md#on-the-laptop)). Exact mode, 5.5 GiB of VRAM, the acceptance profile. Warm seconds per image, measured (predicted):

| Size, RAM | 1 at a time, bf16 | Group, bf16 | Group, compressed |
|---|---:|---:|---:|
| 512², 6 GiB, groups of 4 | 31.8 (22.7) | 9.68 (8.38) | **7.86** (8.13) |
| 1024², 8 GiB, groups of 2 | 33.1 (30.3) | 28.0 (27.2) | 31.5 (27.3); repeat 28.4 |

- **At 512² a group of 4 gives 3.3 times more images per hour** with bf16 weights, and 4 times more with the compressed weights, which the planner chooses there.
- **A group of 4 still reads 16 GB per image** from the SSD with bf16 weights, against 50 GB for one image at a time.
- **Every image has the same PNG in a group as alone**, with each of the three weights: 18/18 ([identity.txt](evidence/compression/laptop/identity.txt)).

## Using it

```sh
# Four seeds of one prompt, grouped as the planner chooses (up to 8)
uv run python -m zimage_consumer generate "a red fox in fresh snow at dawn" --size 512x512 --seed 1 2 3 4
# Several prompts: one image per prompt and seed
uv run python -m zimage_consumer generate "a red fox" "a grey wolf" --seed 1 2 --size 512x512
# At most two at a time, or one at a time as before
uv run python -m zimage_consumer generate "a red fox" --seed 1 2 3 4 --group 2
uv run python -m zimage_consumer generate "a red fox" --seed 1 2 3 4 --group 1
```

`Engine.generate_group(requests)` runs requests of the same size, mode and budgets as one
group and returns one `Result` per image; `Engine.group_size(requests)` asks the planner.
A PNG of a group records the group's times (`seconds.images`, `per_image`, and `ready`, when
that image was done). The performance mode works the same way: the planner chooses the
profile for the group, FP8 units are dequantized per image as alone.

For research, `tools/capture.py --group N` runs the corpus items N at a time and records each
image as when it runs alone; `tools/group_matrix.sh` and `tools/group_report.py` make the
matrix below.

## Evidence on the VAST

December 6, 2026, on the VAST machine (RTX 3060 12 GB held to the laptop's budgets, with its
own calibrated profile `logs/vast-calibrated5.json`), exact mode, VRAM budget 5.5 GiB. The
references (`runs/reference-group`) are the original diffusers pipeline's images and
tensors on the same GPU, one image per process; every comparison is VAST against VAST.
The logs and the reports are in [evidence/multi-image](evidence/multi-image/README.md).

```sh
# On Vast, one configuration per process; RAM and the prefix of the runs from the environment
tools/group_matrix.sh logs/vast-calibrated5.json                  # RAM 8 GiB (runs/gm-*)
SIZES=512 RAM=4 PREFIX=gl tools/group_matrix.sh logs/vast-calibrated5.json
SIZES=1024 RAM=4 PREFIX=gl tools/group_matrix.sh logs/vast-calibrated5.json
python tools/group_report.py runs/gm-512-g1 runs/gm-512-g2 runs/gm-512-g4
```

### Bit identity

`tools/compare_runs.py` checks every recorded tensor of an image (109 per image: the prompt
embeddings, the initial latents, every step's transformer output and latents, the decoded
image), its pixels and its PNG bytes against the reference.

| Run | Images | Identical to the reference |
|---|---:|---|
| 512², RAM 8 GiB, groups of 1, 2, 4 (`gm-512-g*`) | 3 × 8 | 24 / 24 |
| 1024², RAM 8 GiB, groups of 1, 2, 4 (`gm-1024-g*`) | 3 × 8 | 24 / 24 |
| 512², RAM 4 GiB, groups of 1, 2, 4 (`gl-512-g*`) | 3 × 8 | 24 / 24 |
| 1024², RAM 4 GiB, groups of 1, 2, 4 (`gl-1024-g*`) | 3 × 8 | 24 / 24 |
| 1024², RAM 8 GiB, groups of 1 and 2 again (`gr-1024-g1`, `gr2-1024-g2`) | 2 × 8 | 16 / 16 |
| CLI `generate "a cat" "<hanfu>" --seed 42 7 --size 512x512` (a group of 4) | 4 | the two seed-42 images: pixels equal to the references (`31a4c834…`, `c6bfd417…`) |

The 1024² items include two groups of four that share prompts (hanfu with three seeds, cat
and neon_sign with two): the text pass encodes each distinct prompt once, and each image
still gets its prompt's exact bytes.

**Performance mode.** With the FP8 weights (`--ram-cache-gib 4`), cat and hanfu at 512² in a
group of 2 are identical, tensors and PNG, to the same two images made one at a time
(`runs/fp8-g2` against `runs/fp8-g1`). The performance mode has no reference of the
original; a group only promises the images that mode makes alone.

### Time

Eight images per configuration, each configuration in a fresh process; "warm" excludes the
first group of the process (the clock ramp and the first loads). Times in seconds.

| Size, RAM | Group | All 8 | Predicted | Per image | Warm, per image | Step | VRAM peak (alloc) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 512², 8 GiB | 1 | 85.3 | 92.0 | 10.66 | 10.00 | 0.73 | 4.53 GiB |
| | 2 | 65.5 | 71.0 | 8.19 | 7.51 | 1.36 | 4.55 GiB |
| | 4 | 57.8 | 62.6 | 7.23 | 6.57 | 2.66 | 4.59 GiB |
| 1024², 8 GiB | 1 | 210.1 | 210.8 | 26.27 | 25.60 | 2.71 | 4.55 GiB |
| | 2 | 197.6 | 200.0 | 24.70 | 24.06 | 5.33 | 4.62 GiB |
| | 4 | 193.3 | 194.3 | 24.16 | 23.49 | 10.70 | 4.42 GiB |
| 512², 4 GiB | 1 | 153.0 | 163.2 | 19.12 | 18.93 | 1.88 | 4.53 GiB |
| | 2 | 79.7 | 87.5 | 9.96 | 9.77 | 1.89 | 4.55 GiB |
| | 4 | 55.9 | 60.5 | 6.99 | 6.80 | 2.67 | 4.59 GiB |
| 1024², 4 GiB | 1 | 213.2 | 214.0 | 26.65 | 26.47 | 2.71 | 4.55 GiB |
| | 2 | 197.7 | 199.6 | 24.71 | 24.54 | 5.35 | 4.62 GiB |
| | 4 | 191.2 | 192.2 | 23.90 | 23.69 | 10.70 | 4.42 GiB |

The two 1024², RAM 8 GiB rows of groups of 1 and 2 are second runs (`gr-1024-g1`,
`gr2-1024-g2`). During the first group-of-1 run (`gm-1024-g1`, 259.8 s, all eight images
still identical) another job used the GPU from 10:08:03 to 10:10:33 UTC, despite the GPU
lock; the steps of its last three images slowed from 2.7 s to 3.7–5.0 s. The first
group-of-2 run (`gm-1024-g2`, 199.2 s) started at the end of that window; its second run
gave 197.6 s. Every other run had the GPU to itself.

- **512²: the time per image falls 2.7 times at RAM 4 GiB** (19.1 → 10.0 → 7.0 s) and
  1.5 times at RAM 8 GiB (10.7 → 8.2 → 7.2 s). Alone, a step waits for the disk (1.88 s at
  RAM 4 GiB, 0.73 s at 8); a group of two runs its two images in the same 1.89 s, and a
  group of four becomes compute-bound (2.67 s for four).
- **1024²: 9–10% less** (26.3 → 24.7 → 24.2 s at RAM 8 GiB, 26.7 → 24.7 → 23.9 s at 4).
  The step is already compute-bound alone (2.7 s); a group saves the text pass, the
  resident loads and the stalls of each step, as the planner predicted.
- **The planner's predictions** are within 0.3–10% of the measured totals, on the safe side
  where they differ (at 512² the model puts a group's step 7–12% above the measured one:
  2.03 s against 1.89 for two images at RAM 4 GiB, 2.99 s against 2.67 for four).

The text pass reads the layers once for the whole group: at 512², RAM 4 GiB, four prompts
take 2.05 s, the same as one prompt alone (warm groups); at RAM 8 GiB, 2.06 s alone, 1.67 s for
a group of two and 1.20 s for a group of four, whose plans keep more text layers in RAM.
The resident memory of the process does not grow with the group: 3.5–3.9 GiB at RAM 4 GiB,
7.5–7.9 GiB at RAM 8 GiB, whatever the group.

### After the merge with the planner's slots

`experimental` brought the planner's choice of the transformer's streaming slots
(docs/budget.md, *Streaming slots*). After the merge (commit `1247e41`), the planner plans the
slot count for the group: 2 slots for one image at 512², RAM 4 GiB, 3 for the groups of 2 and 4
there and at 1024². The same check, under the GPU flock, December 6, 2026:

```sh
SIZES=512 RAM=4 GROUPS_="1 2 4" PREFIX=mg tools/group_matrix.sh logs/vast-calibrated5.json
SIZES=1024 RAM=8 GROUPS_="2 4" PREFIX=mg8 tools/group_matrix.sh logs/vast-calibrated5.json
SIZES=512 RAM=4 GROUPS_=4 NO_STEP_HASHES=1 PREFIX=mp tools/group_matrix.sh logs/vast-calibrated5.json
```

| Size, RAM | Group | Slots | Identical | All 8 | Predicted | Per image | Warm, per image |
|---|---:|---:|---|---:|---:|---:|---:|
| 512², 4 GiB | 1 | 2 | 8 / 8 | 149.6 | 158.1 | 18.71 | 18.53 |
| | 2 | 3 | 8 / 8 | 79.6 | 87.5 | 9.96 | 9.76 |
| | 4 | 3 | 8 / 8 | 55.8 | 60.5 | 6.97 | 6.80 |
| 1024², 8 GiB | 2 | 3 | 8 / 8 | 198.1 | 200.0 | 24.77 | 24.11 |
| | 4 | 3 | 8 / 8 | 193.2 | 194.3 | 24.14 | 23.47 |
| 512², 4 GiB, no step hashes | 4 | 3 | 8 / 8 (42 tensors, pixels, PNG) | 52.7 | 60.5 | 6.59 | 6.45 |

- One image at 512², RAM 4 GiB, is 2% faster with the 2 slots the planner now chooses (18.71 s
  per image against 19.12 with 3); the groups keep 3 slots and their times are those of the
  runs before the merge, within 0.2%.
- Without `capture.py`'s hashes during the denoise (as in `Engine.generate`), a group of four
  at 512² takes 6.59 s per image: 5% less than with them, 2.8 times less than one image alone
  with them.
- Logs and the report: [merge-512-ram4.log](evidence/multi-image/merge-512-ram4.log),
  [merge-1024-ram8.log](evidence/multi-image/merge-1024-ram8.log),
  [merge-512-ram4-nohashes.log](evidence/multi-image/merge-512-ram4-nohashes.log),
  [merge-report.txt](evidence/multi-image/merge-report.txt).

## The web UI's queue, later

Not built yet. The server runs one job at a time from a queue. The plan:

1. **When to group.** The worker takes the job at the head of the queue and the waiting jobs
   *compatible* with it: the same size, mode and budgets. It asks `Engine.group_size` for
   them and runs that many (the head first, the others in queue order) with
   `generate_group`. It never waits for jobs to arrive: a lone request runs alone at once,
   as today. A request for several seeds (a "count" field in the form) enters the queue as
   that many jobs, which then group naturally.
2. **Progress.** Each job of the group shows the group's step and its position ("step 5/8,
   image 2 of 4"); the estimate is the group's time, with the time per image beside it.
   Every image appears when the group ends (the decodes run one after the other at the
   end; publishing each PNG as its decode finishes is a small change).
3. **Cancel.** Cancelling one job of a running group stops the group at the next step
   (`Cancelled`); the worker puts the other jobs back at the head of the queue, and they run
   again without the cancelled one. Cancelling a job that waits only removes it.
4. **Budgets.** The sliders' estimate stays the one-image plan; the queue shows the group's
   plan when it forms. A group whose plan does not fit falls back to smaller groups, down
   to one image, which is the planner's own refusal.
5. **History and metadata.** Unchanged: one PNG per image, with its request and the
   group's times.
