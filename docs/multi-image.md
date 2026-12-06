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
- **Time.** The same event simulation (`simulate`), with each unit's compute multiplied by N
  and its bytes read once: the disk time is the single image's, the compute N times. The
  text pass reads the layers once and computes every prompt; the fixed costs per step, the
  decode and the post-processing count once per image; loading the resident blocks and the
  first step's clock ramp, once per group.
- **RAM.** The finished images wait in RAM until the group ends (3 bytes per pixel each).
  Nothing else grows: the RAM cache serves every image.
- **The group size.** `budget.plan_group` plans every size from 1 to 8 for the images asked
  for (`group_sizes`: as even as possible, 7 by 4 is 4 + 3) and takes the smallest size
  whose total time is within 3% of the fastest. A group gives its images only at its end,
  so a larger group must be worth its wait; when the step is already compute-bound, groups
  stop helping and the planner stays at smaller sizes. A size that does not fit the budgets
  ends the search.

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

(filled in below)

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
