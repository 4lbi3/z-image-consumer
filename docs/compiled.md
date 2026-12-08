# Compiled transformer blocks for the performance mode (prototype)

> Wired in 0.2.0 for ConvRot's transformer: see [performance.md](performance.md#profiles). The compiled bf16 and the W8A8 variants measured here are not. The study below is kept as it was written. It compiled with `dynamic=False`, one graph per token count; 0.2.0 marks the token dimension dynamic instead, one graph for every size and prompt ([performance.md](performance.md#before-the-prompt-fix-one-graph-per-token-count)).

December 7, 2026, the laptop (RTX 3060 Laptop 6 GB, Ampere sm_86, torch 2.15.0+cu132). A prototype on the branch `exp/compiled`, not wired into the engine, the planner or the UI. Evidence in [evidence/compiled](evidence/compiled/).

**The question.** [int8.md](int8.md) measured one 1024² block in isolation: compiled, a W8A8 block takes 43 ms against 94.9 ms for the eager bf16 block the engine runs today. Does that survive the runtime: weights streamed through slots, 30 layers sharing one compiled function, whole 8-step images, the 5.5 GiB budget? And are the images good enough?

**The answer.** Compiled W8A8 halves the warm 1024² image (29.7 → 14.6 s), fits 5.5 GiB, never recompiles after warm-up and is no longer disk-bound; but its images drift further from the exact ones than today's FP8, so it is not ready for the performance mode. Compiled bf16 keeps the quality but gains only 8%. See the [verdict](#verdict).

## Method

### The wrapper

[zimage_consumer/compiled.py](../zimage_consumer/compiled.py) holds a `CompiledBlocks` object that the runtime takes as an option (`ConsumerRuntime(compiled=...)`). Without it, the default, nothing changes.

- **One function for every block.** The block's computation (diffusers 0.43's `ZImageTransformerBlock`, global modulation) is written as one function of the block's inputs and of its 16 weight tensors, passed as arguments. It is compiled once with `torch.compile` (inductor, `dynamic=False`, default mode: no CUDA graphs, since every slot gives the weights other addresses). Every modulated block, the 30 layers and the 2 noise refiners, calls it with its own tensors. The graph depends only on shapes and dtypes, never on which block runs. A module-level compile would have guarded on the parameters that `Unit.bind` creates anew before every run.
- **The streaming stays eager and unchanged.** The forward pre-hook acquires the block (waits for its slot's copy, binds the views), the compiled kernels run on the compute stream, the forward hook releases the slot (records when the compute is done with it). The loader thread, the copy stream and the slot events are the runtime's own.
- **Uncompiled, the function is diffusers' block bit for bit** on the CPU ([tests/test_compiled.py](../tests/test_compiled.py)).
- **The rotary embedding** is computed with real numbers in place of diffusers' complex multiplication. Inductor cannot generate code for complex numbers and runs that part eagerly ("does not support code generation for complex operators"); the real form is the same rotation, within bf16 rounding.
- **Compiles are counted** by the backend (each graph inductor compiles), and dynamo's recompile limit is raised from 8 to 64, so a limit reached never sends a block silently back to eager ([int8.md](int8.md) lost a run to that).

### W8A8

- **The weights are converted once, before any image** ([tools/convert_int8.py](../tools/convert_int8.py)), into `models/Z-Image-Turbo-int8/transformer`. The seven large Linears of every block (q, k, v, out, w1, w3, w2, and in the context refiners too) become int8 with one float32 scale per output row (amax / 127). The adaLN Linear, the norms, the embedders and the final layer stay bf16.
- **Why convert and not quantize at load time.** Streamed from RAM, a compiled W8A8 block computes in 42 ms; its 8-bit weights copy in about 35 ms, bf16 weights in 68 ms. Quantizing at load time would keep the bf16 transfer and make the step transfer-bound. The cost: 6.3 GB on disk, about 6 minutes on the CPU, once.
- **The context refiners are quantized too,** though they run once per image (eagerly: their token count follows the caption length). Otherwise the runtime sizes every slot for the largest streamed unit, a bf16 refiner, and only 7 blocks fit resident at 1024² instead of 16.
- **The arithmetic:** per-token int8 activations (amax / 127), `torch._int_mm` (int8 × int8 → int32), rescaled by both scales in float32, then bf16. Inductor fuses the quantization and the rescale into the neighbouring kernels. No torchao: the manual path was as fast in [int8.md](int8.md), and it pads the one-row adaLN input itself.

### The runs

- **The environment.** The compiled runs need Triton: they ran in `C:\dev\tools\ao-venv`, a separate venv with the project's torch 2.15.0+cu132 and diffusers 0.43.0, triton-windows 3.9.0.post30, and transformers 5.26.0, accelerate 1.16.0 and their dependencies pinned to the project's `uv.lock` versions. The baseline and the FP8 images ran in the project's own `.venv`. Neither `pyproject.toml` nor `uv.lock` was changed.
- **The tools.** [tools/compiled_probe.py](../tools/compiled_probe.py) `stream` (gate 1) and `images` (gate 2); [tools/compiled_report.py](../tools/compiled_report.py) for the tables, PSNR, SSIM and the comparison sheets (the measures of [tools/quality.py](../tools/quality.py)).
- **The budget:** 5.5 GiB of VRAM, 8 GiB of RAM for the whole process, the laptop's profile (`logs/df11-laptop/profile.json`).
- **Each configuration is planned by `budget.plan`.** The baseline is what the engine's planner picks in performance mode for a fresh runtime (`engine._plan_options`): at 1024² with these budgets, the compressed transformer, the bf16 text encoder and the exact decode. That is the exact profile: its images have the reference's bits. A compiled configuration is planned as the planner would price it: the profile's block time scaled to the compiled block measured in gate 1 (81.3 ms bf16, 42.0 ms W8A8 at 4224 tokens), no dequantization, and for bf16 the choice between the bf16 and the compressed weights (both give the same bytes to the compiled block). The plan of the first item (1024², 128 caption tokens) is kept for all the items of a run.
- **The timer** runs from the pipeline call to the decoded image: text encoder, transformer, decode. The runtime is built before it (1–2 s) and not counted, for every configuration. The first image of a process includes the compiles; then three more images of the same item give the warm median.
- **Cold and cached compiles.** Each compiled configuration runs in a process with an empty inductor cache (`TORCHINDUCTOR_CACHE_DIR`, a new directory), then in a second process with the same cache.
- **The items:** `hanfu-1024-s42`, `cat-1024-s42`, `neon_sign-wide-s42` (1344×768) and `hanfu-512-s42` from the corpus. The laptop's exact references (`runs/laptop-ref`) have the same bits as the baseline's images for the three items they hold.

## Gate 1: the streamed path

Four real layers (`layers.12` to `.15`), each with its own weights, the same real input (`layers.15`'s input at step 3 of hanfu, 1024², 4224 tokens). Resident: each layer in its own GPU buffer. Streamed: through 2 slots by the runtime's `StreamPhase`, 8 timed rounds of the four layers after one untimed round, the weights from the pinned RAM cache, then from the disk ([stream-bf16.json](evidence/compiled/stream-bf16.json), [stream-w8a8-complex-rope.json](evidence/compiled/stream-w8a8-complex-rope.json)).

| | bf16 compiled | W8A8 compiled |
|---|---:|---:|
| Bytes per block | 362 MB | 185 MB |
| Graphs compiled for the 4 layers | 1 | 1 |
| Compiles while streaming | 0 | 0 |
| Streamed outputs equal to the resident ones, bit for bit | 4 of 4 | 4 of 4 |
| Resident block | 80.6 ms | 42.0 ms |
| Streamed from RAM, per block | 81.2 ms | 42.2 ms |
| Transfer exposed, from RAM | 0.0% | 0.0% |
| Streamed from disk, per block | 160 ms | 122 ms |
| Transfer exposed, from disk | 51% | 71% |
| `layers.15` against the runtime's exact output: error of the update | 1.5% | 3.3% |

- **The trace** records, on the compute stream, when each layer's weights were ready (after the wait for its slot's copy) and when its compute ended. The gap between a layer's ready and the previous layer's end is the transfer left exposed. From RAM there is none: 0.1 ms over 32 blocks, and the loader thread's wait is 0–3 ms in total.
- **From the disk, both are disk-bound,** as expected: a whole step's blocks cannot come from the disk under the compute. The planner avoids that with resident and cached blocks. The int8 files read at 1.5 GB/s here, against 2.3 GB/s for the bf16 files: they are newly written and were not checked for fragmentation ([disk-read.md](disk-read.md)).
- **The W8A8 row was measured with diffusers' complex rotation** and the first INT8 file (context refiners in bf16; the layers were the same). With the real rotation the bf16 block went from 81.3 to 80.6 ms.

## Gate 2, step A: compiled bf16

([images/compiled-bf16/run.json](evidence/compiled/images/compiled-bf16/run.json), [images/performance/run.json](evidence/compiled/images/performance/run.json), [images-cached/compiled-bf16/run.json](evidence/compiled/images-cached/compiled-bf16/run.json))

| 1024² hanfu | Baseline (performance pick: exact) | Compiled bf16 |
|---|---:|---:|
| Weights | compressed | compressed |
| Resident blocks, slots, blocks cached in RAM | 6, 3, 2 | 6, 3, 2 |
| First image of the process | 33.7 s | 51.1 s (2 graphs compiled) |
| First image, inductor cache filled | – | 39.1 s (2 graphs from the cache) |
| Warm images | 29.39, 29.67, 30.40 s | 27.02, 27.19, 27.17 s |
| **Warm median** | **29.67 s** | **27.17 s** (−8.4%) |
| Step, warm | 3.27–3.48 s | 2.94–3.01 s |
| Recompiles after warm-up | – | 0 |
| Peak VRAM (whole device, at step ends) | 4,937 MiB | 4,795 MiB |
| Disk read per image | 51.2 GB | 51.0 GB |

- **The first image of each new token count compiles.** A size compiles two graphs (the layers, and the noise refiners that see only the image tokens), and a new caption length one more (the layers). Cold, the run compiled 6 graphs in 43 s for 4 items; from a filled inductor cache, 2 graphs in 3.1 s.
- **Both sides are disk-bound at these budgets.** With 8 GiB of RAM the planner caches the text encoder and 2 transformer blocks; the 24 streamed blocks come from the disk at every step, 51 GB per image. The compiled block's 13% does not show in full: the step goes from 3.3 to 3.0 s. At 512² the compiled step stays at 2.8 s, the disk's pace.
- **The GPU was hot,** 72–87 °C, its clock 1.39–1.94 GHz; the baseline's last warm image ran at 1.39 GHz and 87 °C, the compiled ones at 1.45–1.79 GHz and 79–81 °C.

Quality against the baseline's exact images ([summary.json](evidence/compiled/summary.json)); today's FP8 transformer (FP8 weights, bf16 text encoder, exact decode) for comparison:

| Item | Compiled bf16: PSNR, SSIM | FP8 transformer: PSNR, SSIM |
|---|---:|---:|
| cat-1024-s42 | 43.0 dB, 0.996 | 31.1 dB, 0.966 |
| hanfu-1024-s42 | 31.4 dB, 0.974 | 25.2 dB, 0.922 |
| hanfu-512-s42 | 29.3 dB, 0.967 | 24.7 dB, 0.914 |
| neon_sign-wide-s42 | 28.0 dB, 0.937 | 21.8 dB, 0.769 |

The comparison sheets ([grid-compiled-bf16.png](evidence/compiled/grid-compiled-bf16.png), [grid-fp8-dit.png](evidence/compiled/grid-fp8-dit.png): exact, candidate, difference ×4) show the same images; the compiled bf16 ones differ in fine detail (the fan's pattern, the neon sign's edges), less than the FP8 ones.

**Step A fails its gate on time.** No recompiles after warm-up, 4.7 GiB of VRAM, and quality well above FP8's; but warm images must beat the performance pick by 10% + 2 s, 25.0 s or less, and the compiled bf16 block is only 0.87 of today's: 27.2 s.

## Gate 2, step B: compiled W8A8

The same runs on the same wrapper, with the INT8 file ([images/compiled-w8a8/run.json](evidence/compiled/images/compiled-w8a8/run.json), [images-cached/compiled-w8a8/run.json](evidence/compiled/images-cached/compiled-w8a8/run.json), [images-ram10/compiled-w8a8/run.json](evidence/compiled/images-ram10/compiled-w8a8/run.json)).

| 1024² hanfu | Baseline (performance pick: exact) | Compiled W8A8, 8 GiB RAM | Compiled W8A8, 10 GiB RAM |
|---|---:|---:|---:|
| Weights | compressed | INT8 (6.3 GB) | INT8 |
| Resident blocks, slots, transformer blocks cached in RAM | 6, 3, 2 | 16, 3, 0 | 16, 3, 16 (the whole transformer) |
| First image of the process | 33.7 s | 41.1 s (2 graphs compiled) | – |
| First image, inductor cache filled | – | 25.3 s (2 graphs from the cache, 3.8 s) | 26.0 s |
| Warm images | 29.39, 29.67, 30.40 s | 14.50, 14.59, 14.73 s | 14.66, 14.73, 14.84 s |
| **Warm median** | **29.67 s** | **14.59 s** (−51%, −15.1 s) | **14.73 s** |
| Step, warm | 3.27–3.48 s | 1.35–1.42 s | 1.37–1.40 s |
| Recompiles after warm-up | – | 0 | 0 |
| Peak VRAM (whole device) | 4,937 MiB | 5,075 MiB warm, 5,235 MiB on the first image | 5,075 MiB warm, 5,235 MiB first |
| Disk read per image (warm) | 51.2 GB | 29.0 GB | 5.6 GB |

- **The planner's estimate** for this plan was 15.8 s per image and a 1.42 s step; it measured 14.6 s and 1.35–1.42 s.
- **New sizes and captions:** the cold process compiled 6 graphs in 42.9 s over its 4 items (as for bf16: 2 per size, 1 per caption length). `cat-1024` and `neon_sign-wide`, one new graph each, took 20.6 and 20.8 s; `hanfu-512`, two new graphs, 23.9 s. From a filled inductor cache a graph loads in about 1.9 s.
- **The VRAM** stays within 5.5 GiB (5,632 MiB): 5,235 MiB at most, on the first image of a process, 5,155 MiB at 512² (19 resident blocks).
- **The context refiners** run eagerly, 2 calls per image, once before the steps.

### Is INT8 still disk-bound?

No. With 8 GiB of RAM the planner caches the text encoder (26 of 36 layers) and no transformer block; 16 blocks stay resident, and the other 14 layers and the 2 refiners come from the disk at every step: 29.0 GB per image, 2.1 GB/s over the 1.37 s step. The step is nonetheless the compute's: 32 blocks × 42 ms = 1.34 s, and the runtime's own block timer reads 38–39 ms. The resident half of the step gives the disk the time to fetch the streamed half.

The run with 10 GiB confirms it: the planner then caches the 16 streamed transformer blocks (the whole INT8 transformer is in VRAM or RAM) and 22 text layers, the disk reads (the other 14 text layers) drop to 5.6 GB per image, and the image takes the same time (14.73 s median, 1.37–1.40 s a step). With less RAM more blocks would come from the disk; the planner prices that from the block time and the disk's speed.

### Quality

Against the baseline's exact images ([summary.json](evidence/compiled/summary.json)):

| Item | Compiled W8A8: PSNR, SSIM | FP8 transformer: PSNR, SSIM | Compiled bf16: PSNR, SSIM |
|---|---:|---:|---:|
| cat-1024-s42 | 23.2 dB, 0.877 | 31.1 dB, 0.966 | 43.0 dB, 0.996 |
| hanfu-1024-s42 | 21.2 dB, 0.863 | 25.2 dB, 0.922 | 31.4 dB, 0.974 |
| hanfu-512-s42 | 22.4 dB, 0.884 | 24.7 dB, 0.914 | 29.3 dB, 0.967 |
| neon_sign-wide-s42 | 21.1 dB, 0.778 | 21.8 dB, 0.769 | 28.0 dB, 0.937 |

W8A8 is further from the exact images than today's FP8 on every item: 1–8 dB less PSNR, and a lower SSIM except on the neon sign, where both are low.

By eye ([grid-compiled-w8a8.png](evidence/compiled/grid-compiled-w8a8.png); [crops-exact-fp8-w8a8.png](evidence/compiled/crops-exact-fp8-w8a8.png), full-resolution crops of exact, FP8 and W8A8):

- **The images are clean.** No noise, banding, blur, colour shift or broken text; the composition, the pose, the light and the neon sign's letters are those of the exact image.
- **The details are redrawn more than FP8 redraws them.** The hanfu fan's painting is another motif (a flowering branch and two birds in place of a pine and two cranes); the clerk behind the shop window is gone; the cat's fur pattern and whiskers move. FP8 keeps the fan's pine and the clerk. W8A8 behaves like a nearby seed rather than a degraded copy.

The 3.3% error on one layer's update in gate 1 (bf16: 1.5%) compounds over 30 layers and 8 steps into these changes.

## The dependency

Only `triton-windows` is needed beyond the project's environment: torch.compile's inductor generates Triton kernels, and the W8A8 matrix product is torch's own `torch._int_mm`. torchao is not needed (installed in the prototype's venv, 0.18.0, unused). Pinned for these runs:

| Package | Version |
|---|---|
| torch | 2.15.0+cu132 (the project's) |
| triton-windows | 3.9.0.post30 |
| diffusers | 0.43.0 (the project's) |
| transformers, accelerate | 5.26.0, 1.16.0 (the project's) |

Sage (sageattention 1.0.6, a Triton kernel) is installed in the venv but was not run in the images: see the verdict.

## How the planner would price it (sketch, not wired)

- **The inventory** gains a `w8a8` transformer kind: the INT8 folder, recognised by its `CONVERSION_INT8.json`, its bytes per block read from the headers (185 MB a layer against 362 MB in bf16, about as FP8). Slot sizes, resident blocks and the RAM cache follow from those bytes as for FP8.
- **The machine profile** gains a block time per compiled kind, measured like today's (a and b of the token fit): 42.0 ms W8A8 and 81.3 ms bf16 at 4224 tokens on this laptop, no dequantization. With them the existing event simulation predicted 15.8 s for 14.6 s measured, and 29.1 s for compiled bf16's 27.2 s.
- **A compile price per new shape**, charged once per process like `cache_fill_pin`: a new size is 2 graphs, a new caption length 1. Cold, about 7 s a graph (43 s for 6, the first of a process dearer); from a filled inductor cache, about 2 s a graph. The engine would record the token counts already compiled. One image of a new size then costs 41 s cold against the baseline's 34 s: the planner would choose W8A8 only when the session's images repay the compile, from the second image on (14.6 s each), or when the inductor cache already holds the shapes.
- **The VRAM** needs no new term: the warm peak is the plan's; the first image adds 160 MiB, inside the budget's margin here; a term for it would be safer on smaller cards.
- **The loss price:** W8A8 is further from exact than FP8, so its `LOSS_PRICE` must be at least FP8's. That does not decide it: at −51% it clears 10% + 2 s by far. Whether its images are acceptable is a quality policy for the product, not a price.
- **Without Triton** the kind is not offered: eager W8A8 is slower than bf16 ([int8.md](int8.md)).

## Verdict

| Gate 3 condition | Compiled bf16 | Compiled W8A8 |
|---|---|---|
| No recompiles after warm-up | yes | yes |
| Fits 5.5 GiB | yes, 4.8 GiB | yes, 5.1 GiB |
| Warm image ≤ 25.0 s (10% + 2 s under 29.67 s) | **no**, 27.2 s | **yes**, 14.6 s |
| Quality: PSNR/SSIM vs exact and by eye vs FP8 | yes, better than FP8 | **no**, below FP8 |

- **Compiled bf16: no-go.** Disk-bound at 8 GiB, it gains 8%.
- **Compiled W8A8: go on speed, no-go on quality as it stands.** It halves the image (29.7 → 14.6 s), it is no longer disk-bound, and it fits; but its images drift further from the exact ones than FP8's. It should not enter the performance mode until the quantization is better or the user, who looked at the sheets, accepts this drift for a 2× speed.
- **What would improve it, cheapest first:** keep the most sensitive Linears in bf16 (after measuring each Linear's error, which this prototype did not), smooth the activations (SmoothQuant: per-channel scales moved from the activations to the weights, free at run time), per-group weight scales. Each costs some of the 2×; the room is large (25.0 s is the bar).
- **Follow-up, [w8a8-quality.md](w8a8-quality.md):** with `w2`, `k` and `v` kept in bf16, the compiled image is as close to exact as FP8's at 19.2 s; SmoothQuant made it worse.
- **Sage stays out.** INT8 passes the time threshold by a wide margin but not the quality one, and Sage adds its own error for about 0.1 s a step ([int8.md](int8.md): 1.34 against 1.46 s for the W8A8 step).

## Limits

- One laptop, one GPU in a hot state (72–87 °C, clocks 1.39–1.94 GHz across the runs); the baseline's last warm image ran at the lowest clock.
- The plan of the first item (1024², 128 caption tokens) served every item of a run; the engine would plan each.
- Four corpus items, one seed: the quality numbers are a sample, not a corpus run.
- The INT8 file was read at 1.5 GB/s in gate 1 against 2.3 GB/s for bf16; with 8 GiB of RAM the images still kept pace (2.1 GB/s needed), but fragmentation was not checked.
