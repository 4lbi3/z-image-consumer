# Performance mode

Exact mode ([exact.md](exact.md), [budget.md](budget.md)) never changes a bit: a tight budget costs time. Performance mode gives up bit-identity where it buys something, under the same two budgets, VRAM and RAM. Before each image the planner chooses a **profile**:

| Choice | Options | What changes in the image |
|---|---|---|
| Transformer (DiT) weights | bf16, FP8, or ConvRot int8 (compiled, needs Triton; one image at a time) | the details: a variant of the same image, about 24 dB from the original in FP8 ([profiles.md](profiles.md#fp8)), 26.7 dB with ConvRot ([convrot.md](convrot.md)) |
| Text encoder weights | bf16 or FP8 | the same as the transformer: a variant, about 24 dB |
| Step cache | off, or step 7 reused (one image at a time) | the 30 main layers skip step 7 and reuse step 6's residual: 33.7 dB alone, 25.5 dB with ConvRot ([step-cache.md](step-cache.md), [convrot-step-cache.md](convrot-step-cache.md)) |
| VAE decode | full frame or in 1024-pixel tiles | only above 1024², at the borders between tiles, about 42 dB |

For scale, the natural variation (the same exact computation with another attention backend) is 32 dB ([profiles.md](profiles.md#how-quality-is-measured)).

The rule agreed for this mode: **a lossy option is taken only when it saves measurable time, or when it makes a request fit that would otherwise be refused.**

## How the planner chooses

For each request the planner evaluates every combination (DiT × text encoder × step cache × decode; the tiled decode only when the image is larger than one tile, ConvRot and the step cache only for one image) with the same time and memory model as exact mode, the FP8 weights read from their own safetensors headers. Then:

1. Every profile that fits the budgets gets a loss (`LOSS`): tiled decode 1; step cache 1; ConvRot 3; FP8, of the transformer or of the text encoder, 4; the exact profile 0. The losses add up: ConvRot with the step cache is 4, and the FP8 text encoder beside it makes 8. Only FP8 in both counts 5, not 8: the second one changes little more ([below](#fp8-quality-text-encoder-included)). FP8 in both is not considered where ConvRot under the FP8 text encoder is as fast, because that one is closer to the original. ([Profiles](#profiles) explains ConvRot's and the step cache's.)
2. Its score is its predicted time made dearer by the loss (`LOSS_PRICE`): time × (1 + 2.5% × loss) + 0.5 s × loss. A compile ConvRot still needs counts there for a quarter of its seconds (`COMPILE_SHARE`, [below](#the-first-image-pays-the-compile)), and fully in the predicted time. The lowest score wins. Against the exact profile, the tiled decode must save 2.5% + 0.5 s; FP8 must save 10% + 2 s, because it makes a variant of the image, about three times farther from the original than the natural variation.
3. If no profile fits, the request is refused with the reason of the profile that needs least.

Changing weights means building the runtime again: the RAM cache and the prompt cache start empty, and the plan adds the rebuild (`rebuild_s` in the machine profile, 3 s by default; 2.4 s measured on the laptop). A profile with other weights must therefore save more than that to be chosen. ConvRot is the exception: the images after the change find its weights loaded, so the choice counts a quarter of the change (`SWITCH_SHARE`), as it does for the compile, and the predicted time all of it. Counted in full, an image of few steps never paid for the change, and the mode stayed on the exact weights image after image ([img2img.md](img2img.md#checked)). The way back counts in full.

The time model gains one term: converting FP8 back to bf16 before each use (`dequant_Bps`, measured by `tools/calibrate.py`: 68 GB/s of bf16 on the laptop). On the laptop that is about 6 ms per transformer block, against 88 ms of compute at 1024².

## FP8 at run time

The FP8 weights ([`tools/convert_fp8.py`](../tools/convert_fp8.py)) are float8 e4m3 with a bf16 scale per output row. The runtime streams them as they are, half the bytes of bf16, and converts each matrix into a shared bf16 work buffer just before its block runs (`torch.mul(q.to(bf16), scale, out=work)`). Blocks resident in VRAM also stay in FP8, so about twice as many fit in the same budget.

FP8 helps where the bytes are the limit: little RAM for the cache (more reads from disk), little VRAM (fewer resident blocks), small images (the GPU waits for PCIe). It does not help where the GPU computes: at 1024² with enough RAM, and above.

## The tiled decode is exact too

The tiled decode is diffusers' own (`AutoencoderKL.tiled_decode`: tiles of 128 latents, 1024 pixels, with 25% overlap, blended linearly), so the tiled image is the one the original pipeline makes with `vae.enable_tiling()`. In performance mode every tile goes through the planned decode ([decode.md](decode.md)), so even under a small VRAM limit each tile keeps its bits, and the host RAM needed is that of one 1024² decode.

Checked with `tools/decode_check.py --method tiles`, which compares it with diffusers' tiled decode of the same latents, run without a limit:

| Machine | Images | VRAM for the decode | Identical |
|---|---|---|---:|
| VAST, RTX 3060 12 GB | 8 at 1536² and 2048² | 0.5, 1, 2.5, 5 GiB | 32/32 |
| Laptop, RTX 3060 Laptop 6 GB | 1024² (forced into 4 tiles), 1536², 2048² | 0.4, 1, 2, 4 GiB | 12/12 |

So the only loss of the tiled profile is tiling itself, the same at any budget.

## Profiles

Version 0.2.0 adds two choices to the performance mode: ConvRot's int8 transformer and the step cache. With them the performance pack needs no original weights (14.4 GB, [models.md](models.md#packs-today-and-what-our-repository-changes)).

### What they are

- **ConvRot** ([convrot.md](convrot.md)): Comfy-Org's W8A8 int8 transformer with Hadamard rotations of 256 channels, imported into our layout. Its blocks run through `compiled.CompiledBlocks("w8a8", rotate=256)`: one `torch.compile` function for all the blocks, one graph for every token count (its token dimension is dynamic, since 0.2.0's prompt fix). Against exact, 26.7 dB / SSIM 0.930 on 8 items, where FP8 gives 23.7 dB / 0.870. It needs Triton ([models.md](models.md#triton)).
- **The step cache, skip 7** ([step-cache.md](step-cache.md), [convrot-step-cache.md](convrot-step-cache.md)): at step 7 the 30 main layers do not run; their input plus step 6's float32 residual stands for their output. Alone, in bf16, 33.7 dB against exact. With ConvRot, 25.5 dB / 0.904 (1.2 dB under ConvRot alone). One image at a time only: its residual is one per stack, so a group never uses it (`plan` plans it only when `images == 1`, and the runtime refuses it in a group).

### How the planner prices them

- **Loss** (`LOSS`). ConvRot 3, under FP8's 4: it is 3 dB closer to the original. The step cache 1, like the tiled decode: alone it is near the natural variation (33.7 against 32 dB). They add up (ConvRot with skip 7 is 4), the FP8 text encoder beside ConvRot too ([why](#beside-convrot)). So the step cache is taken only when it saves 2.5% + 0.5 s.
- **Block time.** `Machine.convrot_block_a/b`, measured by `tools/calibrate.py` when Triton and the ConvRot weights are there (the Triton task runs `--convrot-only` after its check). Without a measure, `CONVROT_BLOCK_RATIO` = 0.48 of the bf16 block (45 ms against 94.5 ms at 4224 tokens, convrot.md). Laptop, measured: 8 ms at 1056 tokens, 17 ms at 2080, 43 ms at 4128.
- **The step cache's time.** A skipped step runs only the noise refiners and the final layer; the prefetch leaves out the 30 layers, and the step after it starts from an empty pipeline (`_estimate`).

### The first image pays the compile

All blocks share one compiled function, and its token dimension is dynamic: `CompiledBlocks` marks the token dimension of each block's input and RoPE table dynamic (`torch._dynamo.mark_dynamic`, from `compiled.MIN_ROWS` = 32 to `compiled.MAX_TOKENS` = 32768, which covers 2048² with a 512-token prompt and keeps 32-bit indices). One graph therefore serves the noise refiners (image tokens) and the main layers (image and caption tokens) of every size and every prompt. `budget.compile_keys(width, height, caption_tokens)` is that one graph (`budget.COMPILED_GRAPH`), whatever the arguments. The first ConvRot image of a process compiles it: `compile_s` with an empty inductor cache, or `compile_cached_s` when the cache on disk has it; no later image of the process compiles, whatever its size and prompt. The model manager compiles it at install time, after Triton's check ([models.md](models.md#the-compile)), so even the first image of the first server only loads it:
- the cache is `models/.zic-compile/inductor` (`TORCHINDUCTOR_CACHE_DIR`, unless the user set it), and `models/.zic-compile/graphs.json` lists the graph compiled, with the PyTorch and Triton versions, the cache's directory, the graph's own cache keys and their FX graph and AOTAutograd entries in it (the keys the compiled blocks' compile looked it up under, never other files of the directory), and the GPU's name and compute capability. The planner counts the graph as on disk only when all of them hold here (`precompile.load`, through `precompile.cached_graphs`): another version, another GPU, another cache directory or a cache cleared since compiles again, and is priced so. The token counts that 0.2.0 listed there before this fix were static graphs, not this one: they are ignored, and the first image after the update pays one cold compile. A record without the cache's directory (written before 0.2.0's Codex review) or without the graph's keys (before its external review 6) counts as not on disk until the next image or compile writes it again;
- **what the record's check does not see.** It checks that the entries it lists are there, not their contents, nor the generated code and Triton kernels beside them: a cache cleaned in part keeps the record valid, and inductor rebuilds what is missing at the first image, slower than its plan. The GPU is CUDA's where it is initialised (the server once its engine is built, the compile's subprocess), else nvidia-smi's (the command line, the panel of a server still in setup); a process that cannot tell its GPU trusts no record, and the compile's subprocess decides. A malformed `graphs.json` (not an object, `graphs` not a list, entries not paths) is out of date, never an error;
- the engine keeps one `CompiledBlocks` for the process, so a runtime rebuilt for other weights recompiles nothing;
- the first ConvRot image of a process also pays `compile_start_s` (2.5 s by default, not measured by `tools/calibrate.py` yet): loading and starting dynamo, inductor and Triton, whether its graphs are compiled or come from the cache. In the laptop's clean-clone acceptance the first image of each server process took 1.8–3.4 s more than its plan, warm images 1.1–1.2 s less ([r4-laptop](evidence/acceptance/r4-laptop/README.md)); a process that has compiled once does not pay it again;
- the compile also fixes ConvRot's bits. Two cold compiles of the same code and weights gave two different images of hanfu-1024-s42, while one compile cache always gives the same pixels, in any process ([release-fixes](evidence/release-fixes/README.md)). Inductor likely chooses some kernel configurations by timing them;
- the compile is in the predicted time of the image that pays it (`seconds["compile"]`, a segment of its own on the page);
- Triton's floating-point fusion is pinned on: see [below](#tritons-fp-fusion).

#### The warm-up at start

A new server would still load the graph at its first ConvRot image: dynamo traces the function, inductor loads the graph from its cache, and the kernels load. That took 2.9 s on the laptop, and the first denoise step another ~2.9 s. So, once the planner has run, the server calls the graph once in the background (`Engine.warm_compiled`), when ConvRot may run here and `graphs.json` lists the graph for the PyTorch and Triton installed now:
- **Its inputs are the first image's.** The engine records what its first compiled call was given, in `graphs.json` (`call`): each input's shape, strides, dtype, device, whether it is a Parameter, needs a gradient, or is an inference tensor (`compiled.describe_input`), with the block's heads and eps. The warm-up builds zero tensors from that record (`compiled.make_input`) and marks their token dimension dynamic, as an image does. Dynamo guards every one of these properties; an input that missed one would warm a graph no image uses, and the image would load its own. The tests check that a recorded call leaves the next images 0 graphs to compile, and that a record without the Parameter type or the inference flag does not. A graph compiled before the warm-up existed gets its record at its next image.
- **An image asked for meanwhile waits.** The warm-up holds the engine's lock, as an image does; the page says "warming up ConvRot…", and a job that waits shows "Waiting for ConvRot's warm-up". No image runs beside it, and none compiles a second time.
- **So does a task that needs the GPU alone.** The warm-up also holds the server's GPU lock (`App.gpu_lock`, taken before the engine's lock, as the image worker takes them): the measure, a conversion or the compile waits for it, and a warm-up asked for while one runs waits for that task. Before 0.2.0's Codex review a calibration could start while ConvRot warmed up on the same GPU.
- **Then the planner prices no start** for the graph: it is the process's (`Engine.compiled_keys`), as after a first image.
- **A failed warm-up changes nothing:** the first image loads the graph, as before (`warm_state` says why).
- **It runs when the machine has room.** No image asked for it, so it has no budget of its own; it is checked against what the machine has free when it starts. It needs the VRAM of its inputs (one block's weights and activations, as zeros), with the activations and the compiled reserve for its tokens, and 512 MiB of RAM available beside the margin: the graph's load kept 410 MiB on the VAST, and the call took 742 MiB of VRAM. Otherwise it is skipped (`warm_state` says why), and the first image loads the graph within its own plan. What it keeps is in the RSS that the next image's plan measures.
- **What it does not take away.** The first image of a runtime still builds it (`load`, 0.75–1.2 s) and fills the RAM cache from the disk: the first image read 3.3 GB more than the next ones on the VAST. That is in its plan.

Measured on the VAST at 4 / 6 GiB, 1024², 6 prompts of 32 to 512 tokens in a new process ([evidence/warm-up](evidence/warm-up/README.md)):

| | Warm-up | First image | Graphs at the first image | Later images |
|---|---:|---:|---:|---:|
| Without the warm-up | — | 19.3 s (step 1: 5.5 s) | 1 loaded | 12.4–13.4 s |
| With it | 2.8 s | 16.5 s (step 1: 2.9 s) | 0 | 12.4–13.4 s |
| Asked for during it | 2.9 s | 19.6 s from the request, waiting included | 0 | 12.4–13.5 s |

The pixels were the same with and without the warm-up, image for image.

The install-time compile records the call (it makes its image through the engine), so the first start after installing warms up: on the VAST from an empty cache, the compile took 24.5 s, and the first server start warmed up in 3.0 s and made its first 1024² image in 17.2 s against 13.1 s for the next. After an upgrade from a build that recorded none, `models compile` runs its image again and records it; until then the first image does. On the laptop, through the real server at 4 / 6 GiB: without the warm-up the first 1024² image took 22.8 s against 15.3–15.4 s for the next ones; after `models compile`, the first start warmed up in 4.3 s and its first image took 18.0 s against 15.1 s, a restart 18.3 s against 15.3 s, with the same pixels ([evidence](evidence/warm-up/README.md#on-the-laptop-rtx-3060-laptop-6-gb-windows-11)).

After a warm-up the planner prices no graph start (`seconds.compile` is 0). Those runs planned the first image 3.1 s slower than it ran (21.1 s against 18.0 s on the laptop): the runtime's first build was priced as a rebuild with other weights (`Machine.rebuild_s`, 3 s), and it takes 0.7–0.9 s on the laptop and 1.2 s on the VAST. The first build now has its own price, `Machine.build_s` (1.2 s); `rebuild_s` stays for a rebuild after lossy weights. The rest of the first image's extra time, about 2 s, is the first fill of the RAM cache, which the plan prices as before.

#### Triton's FP fusion

Triton 3.9 fuses a multiply and an add into one FMA by default, and warns that 3.10 will not (`TRITON_DEFAULT_FP_FUSION`). The fusion changes the rounding of ConvRot's kernels, so a Triton upgrade would change its pixels, and maybe its speed, without a word. `zimage_consumer/__init__.py` sets `TRITON_DEFAULT_FP_FUSION=1` when the user has not set it, before Triton is imported: in the server, the command line, the Triton check's subprocess, `tools/calibrate.py` and the install-time compile. Every measurement of ConvRot in this documentation ran with the fusion on (Triton 3.9's default, or the variable set to 1), so nothing measured changes. A value the user set is kept; with another value, delete `models/.zic-compile` so that the kernels are compiled again with it.

Inductor also warns, at every graph, "Not enough SMs to use max_autotune_gemm mode" on a GPU with fewer than 68 SMs (the laptop's has 30). It means only that the GEMM autotuning of `max_autotune` is off: inductor keeps cuBLAS for the bf16 products, and ConvRot's int8 products are `torch._int_mm`. `compiled.quiet_inductor` drops that message from the console (start.bat's window) and logs it once at INFO to the `zimage_consumer` logger; every other warning passes.

**A design choice: `COMPILE_SHARE` = 0.25.** The ranking counts a quarter of the compile's seconds, the predicted time all of it. Counted fully, the cold compile would make FP8 or bf16 win the first ConvRot image, then lose the next one: a rebuild (3 s and empty caches) to change weights. A quarter treats the compile as shared by about four images; since the prompt fix it is shared by every later image of the process, so the share is if anything generous to the alternatives. The reviewer may prefer another share, or none.

#### Before the prompt fix: one graph per token count

0.2.0 as first reviewed compiled with `dynamic=False`: one graph per token count. Captions are padded to multiples of 32 tokens, so every prompt in a caption-length bucket not seen before compiled a new graph, 9.8–9.9 s on the laptop: 25.4–26.7 s for a 1024² image that took 15.4–15.8 s warm in the same run, and 43.6 s for a process's first image, which compiled two graphs (the user's report: 23.8 and 42.3 s). Dynamo's logs showed no other guard than the token count, and no graph break. Making the token dimension dynamic was measured against the alternatives ([evidence/prompt-graphs](evidence/prompt-graphs/README.md)):
- **Dynamic token dimension (chosen).** One graph for every size and caption length. Its kernels take the token count at run time; the block is 1.0–1.5% slower than the static graph at the same count (36.1 against 35.6 ms at 4096 tokens on the VAST's RTX 3060). Its one compile takes a little longer than one static graph (9.0 against 7.7 s on the VAST) but replaces all of them. The model's own caption padding (to 32, with its pad token, unmasked) is unchanged, so the result is the model's.
- **A fixed caption padding** (always 512, or a few buckets compiled up front) would need an attention mask for the padding beyond 32: diffusers does not mask its own pad tokens, so the extra ones would change the image unless masked, and a mask moves SDPA from flash to the memory-efficient kernel. 512 caption tokens add 384 tokens to a 1024² image's 4224 (9% more tokens, more in attention): over the 5% allowed. Buckets would still compile several graphs at the first image, each 8–10 s on the laptop.

### Memory

Three things are kept free beside the activations, in the planner and in the runtime alike:
- **The step cache's tensors** (`step_cache_reserve`): 3840 × 14 bytes per token of the main layers, about 220 MiB at 1024² (convrot-step-cache.md). On the full step before a skip: the stack's bf16 input (2 bytes), then the two float32 copies made when the residual is computed and the float32 residual itself (12). On the skipped step: the residual, the input and the output in float32, and the output in bf16 (14). The noise refiners never skip, so nothing of theirs is kept; a residual is computed only on the full step before a skip, the old one is freed before the new one is computed, and it is freed after the last skip that uses it (`runtime.StepCachedBlock`; until 0.2.0's review the noise refiners' residual was kept too, about 60 MiB at 1024², absorbed by the activation reserve).
- **Compiled blocks** (`compiled_reserve`, `COMPILED_RESERVE_MIB_PER_TOKEN` = 0.06): 253 MiB at 1024². A compiled block's own peak is close to the eager one (446 against 423 MiB at 4224 tokens, cold compile 449), but its buffers change size between graphs and images and the allocator fragments: 150–330 MiB stayed reserved and unallocated at the peak. Without it, a 1024² image after a wide one ran out of memory once in a few tries; with it, 13–15 blocks stay resident at 5.5 GiB instead of 15–16.
- **Garbage between images.** A new prompt left about 250 MiB of CUDA tensors at 1024² in reference cycles until Python's collector ran, so the next image could start with them. After each ConvRot image the engine now collects (`gc.collect()`): the memory allocated between images is back to 0.

#### Host RAM: what the figures measure

The RAM budget covers the whole process. The planner's `memory.ram_peak_MiB` is the process without caches (`Machine.base_rss`, measured by `tools/calibrate.py`), the RAM cache, the prompt cache, the decode's host memory and, in a group, the images held; the feasibility check adds a 256 MiB margin. An image's result records three figures (`memory` in its PNG and in the command line's JSON):

| Figure | What it is | On Windows | On Linux |
|---|---|---|---|
| `process_rss_peak_GiB` | the highest RSS sampled every 50 ms, from before the runtime is built to the end of the image | the **working set**: the process's pages resident in RAM, private and shared, the RAM cache included | the RSS |
| `process_rss_start_GiB` | the first of those samples: what the process held when the image started | working set | RSS |
| `process_private_peak_GiB` | the highest private memory sampled with it | the private **commit charge** (psutil's `private`) | the RSS less its shared pages |

`rss_metric` names the first (`working set` or `rss`). **The budget is kept on `process_rss_peak_GiB`**: it is what the planner counts, and the RAM the process takes from the machine while it runs. The private figure is recorded beside it and is not the same quantity on Windows:
- it leaves out the RAM cache, which is a pagefile-backed section (`mmap`), shared and not private;
- it includes memory committed but not resident, which the working set does not.

So at 4 / 6 GiB on the laptop the working set peaked at 3.0–5.7 GiB and the private memory at 5.2–5.4 GiB (without the test's held memory below); only the working set holds the cache. Both stayed within the budget in every run below.

**Memory held when an image starts.** A server's process runs one image after another, with other work between them. Since this release:
- **Released first.** Before each image (and group) the engine collects Python's garbage and gives the C heap's free memory back to the system (`_heapmin` on Windows, `malloc_trim` on Linux).
- **Counted.** `base_rss` is the calibration's peak: a fresh process with its CUDA context, plus all that its runtime and its first image bring (its staging buffers, the CUDA libraries and kernels the image loads). The engine measures its own start the same way (`start_rss`: the RSS once the CUDA context exists, before any runtime and before the warm-up). It credits what runtimes bring by the end of their first image, as one number capped at `base_rss - start_rss`: while a runtime is there, its growth; after its close, what it left of what it had brought, which the next runtime reuses (on the VAST the first runtime left 0.80 GiB, and every later runtime's peak less its cache was the same 2.48 GiB). What the plan counts as held is the start, the credit, the RAM cache and the prompt cache. The RSS above them, when above 128 MiB, is memory that earlier work left: ConvRot's graph after the warm-up, a tool run in the same process, what arrived after a runtime's first image. It is added to `base_rss` in the plan (`memory.held_MiB`, and `memory.held_from` says what it is): the RAM cache gets smaller, or the request is refused with what it needs and the same sentence. One rule with a runtime and without one. Until 0.2.0's Codex review nothing was counted without a runtime, and a process holding 7 GiB could have started a 6 GiB image. Until external review 5 a process at 5.6 GiB could start a 512² exact image at 6 GiB that its staging alone took to 6.27 GiB. Until external review 6 the RSS was compared with `base_rss` itself, a peak: up to its distance from the quiet process less the staging (about 0.67 GiB on the laptop) was not seen.
- **The cache shrinks before the measure.** When the plan keeps a smaller RAM cache than the runtime holds (a smaller budget after a larger one), the cache gives the difference back before the image's measure starts, not during its load. Before this, a 1024² image at 5.5 / 8 GiB after a 2048² exact one at 5.5 / 14 GiB started at 9.87 GiB on the VAST. When the plan switches weights (an exact image, then ConvRot), the outgoing runtime, its RAM cache with it, is closed before the measure starts, where it used to be closed at the start of the load, inside the measure.

0.2.0's first quality run through the engine recorded 8.56 GiB at 5.5 / 8 GiB for one image: the process held it when the image started, left by the quality tool's 2-D SSIM between images, now separable ([evidence/ram-peak](evidence/ram-peak/README.md)).

Measured, highest figures per budget (working set / private, GiB). The first row ran the code before the release, the count and the early shrink, which change nothing for an image that starts within its plan; the others ran the code with them:

| Where | Sequence | 5.5 / 8 GiB | 4 / 6 GiB |
|---|---|---|---|
| Laptop | 1024² and 1344×768 performance, a group of 4, 1024² exact, 2048² performance (tiled decode), after a 2048² exact image at 14 GiB | 7.82 / 6.90 | 4.61 / 5.43 |
| Laptop | the server, four 1024² images | | 5.61 / 5.39 |
| Laptop | 0.9 GiB held by the process between two images (the test's own) | 7.73 / 7.33 | 5.70 / 6.26 |
| VAST (Linux) | the same, and a 1024² image after a 2048² exact one at 14 GiB | 7.66 / 2.34 | 5.67 / 2.33 |

The private figure over the budget (6.26 at 4 / 6) is the test's own 0.9 GiB: it is private and resident, so the plan counted it and gave up 0.8 GiB of the RAM cache, which brought the working set back within the budget; the cache is not private, so the private figure did not fall. A 2048² exact image needs 11.6 GiB of RAM, so it is refused at 8 GiB and below; at 14 GiB it peaked at 9.7–11.6 GiB working set on the laptop, and the next image at the smaller budget started within it.

### Triton, and without it

ConvRot is planned only when the manager's Triton check passed with the PyTorch and Triton installed now, and when this process can use it ([models.md](models.md#the-planner-and-the-engine-see-only-installed-components)). Without it the performance mode plans what else is installed: the FP8 transformer if present (an extra of the pack), otherwise the exact weights (bf16 or DF11), still with the step cache and the tiled decode. A ConvRot image that fails in its compiled blocks (the compile, or a Triton kernel when it first runs or autotunes; out of memory excepted) takes ConvRot out of the plans until the server restarts. When another transformer is installed (bf16, DF11 or FP8), the image is planned and made again once without ConvRot (progress phase `retry`; the result's plan says `convrot_fallback`). With the performance pack alone there is none: the image is refused with ConvRot's error, and the page and the command line say to install another transformer in Models or to restart the server to try ConvRot again. PyTorch decides once per process whether Triton is there, so a Triton installed from the page is used after a restart; the page says so.

**A retry's figures cover the whole request.** When the image is made again without ConvRot, its result (the PNG's metadata, the page's job) reports the request, both attempts included:

| Field | What it is |
|---|---|
| `seconds.total` | from the first attempt's start to the image: the failed attempt, the retry's plan and runtime, and the image |
| `seconds.load`, `encode`, `denoise`, `decode` | the phases of the attempt that made the image |
| `seconds.attempts` | 2 |
| `seconds.failed_attempt.total` | the failed attempt alone, from its start to its error |
| `seconds.last_attempt` | the attempt that made the image, with its own `total` |
| `memory.gpu_peak_GiB`, `torch_max_reserved_GiB`, `torch_max_allocated_GiB`, `process_rss_peak_GiB` | the largest of both attempts; `memory.measured_from` says "before the first attempt's runtime: the whole request" |
| `memory.process_rss_start_GiB` | the first attempt's start, where the window begins (the retry's own is in `memory.last_attempt`) |
| `memory.failed_attempt` | the failed attempt's peaks, read when it failed, before the retry resets PyTorch's peak counters and starts a new RSS sampler |
| `memory.last_attempt` | the attempt that made the image, as an image made at once reports it |

An image made at once reports as before. (Found in 0.2.0's external re-review: the timer, the RSS sampler and PyTorch's peaks started again at the retry, so the figures were the second attempt's alone, without saying so.)

**Where each figure is.** Every field of the table is in the PNG, in its `z-image-consumer` text chunk (with Pillow: `Image.open(path).text["z-image-consumer"]`, JSON). The page and its API show fewer: `server.public_metadata` passes a fixed schema, so a job's result (the jobs of `GET /api/events`) and the gallery (`GET /api/history`) carry `seconds.total`, the whole request with both attempts, and `predicted_seconds`, the plan of the attempt that made the image. While the job runs, the page shows the phase `retry` and the job's `elapsed`, also counted from the first attempt's start. The phases of each attempt (`seconds.failed_attempt`, `seconds.last_attempt`) and every memory peak (`memory.*`) are in the PNG only. (The third external re-review asked for this to be said.)

### Measured on the laptop

RTX 3060 Laptop 6 GB, Windows 11, NVMe at about 2 GB/s, the performance pack downloaded from the page into an empty models directory, then Triton installed, checked and measured from the page. `tools/release_perf_check.py matrix`: three sizes (the corpus's hanfu-512-s42, hanfu-1024-s42, neon_sign-wide-s42 at 1344×768) under three budgets, each request twice in one process, with an empty inductor cache at the start. Seconds from the request to the image, measured (predicted); the first image of each size includes its compiles. Evidence in [evidence/release-perf](evidence/release-perf/) (`matrix.jsonl`). Its `vram_peak_gib` and `within_vram` are the allocator's (PyTorch's reserved peak plus the context), not the device's: the tool now names them `vram_allocator_peak_gib` and `within_vram_allocator`, and the physical verdict is [held_check.py](evidence/ram-peak/README.md) `--exclusive`'s. This matrix predates the prompt fix, when each size compiled its own graphs: since then the first ConvRot image of a process compiles once, or only loads the graph compiled at install time ([below](#measured-after-the-prompt-fix)).

| Size | VRAM / RAM | Chosen | First image | Second image | Resident blocks | Peak VRAM | RSS after the image |
|---|---|---|---:|---:|---:|---:|---:|
| 512² | 5.5 / 8 GiB | ConvRot | **32.1** (34.9), 2 compiles | 6.4 (7.2) | 18 | 4.81 GiB | 7.58 GiB |
| 512² | 4.0 / 6 GiB | ConvRot + skip 7 | 8.3 (8.7) | 7.2 (8.2) | 9 | 3.35 GiB | 5.61 GiB |
| 512² | 5.5 / 4 GiB | ConvRot | 7.1 (7.4) | 6.7 (7.4) | 18 | 4.81 GiB | 3.71 GiB |
| 1024² | 5.5 / 8 GiB | ConvRot + skip 7 | **28.8** (34.1), 2 compiles | 12.8 (13.9) | 13 | 4.70 GiB | 5.47 GiB |
| 1024² | 4.0 / 6 GiB | ConvRot + skip 7 | 12.7 (12.8) | 12.9 (12.8) | 5 | 3.35 GiB | 5.47 GiB |
| 1024² | 5.5 / 4 GiB | ConvRot + skip 7 | 13.7 (13.5) | 13.4 (13.5) | 13 | 4.70 GiB | 3.75 GiB |
| 1344×768 | 5.5 / 8 GiB | ConvRot + skip 7 | **24.4** (27.0), 1 compile | 12.7 (13.0) | 14 | 4.83 GiB | 7.74 GiB |
| 1344×768 | 4.0 / 6 GiB | ConvRot + skip 7 | 12.8 (12.3) | 12.4 (12.3) | 5 | 3.32 GiB | 5.67 GiB |
| 1344×768 | 5.5 / 4 GiB | ConvRot + skip 7 | 13.4 (13.2) | 13.2 (13.2) | 14 | 4.83 GiB | 3.78 GiB |

- **Time:** in the 15 images without a compile, the median error against the plan is 2.5%. That is this matrix's, with its static graphs and three prompts; the runs after the prompt fix are [below](#how-close-the-planned-time-comes). 512² is overestimated by 10–14%, 1024² and wide are within 9%. The three cold first images are overestimated by 9–18%: the real model's compiles took about 8 s each at 1024², the calibrated block 9.8 s.
- **Compiles:** 0 once a size is compiled, in all 15 later images (`torch._dynamo` counters). The wide size compiled one graph only (above).
- **Memory:** within the budgets: peak VRAM, as the allocator counts it (reserved plus the context), at most 4.83 of 5.5 GiB and 3.35 of 4.0; the process's RSS, read after each image (`process_rss_GiB`), at most 7.74 of 8. That is not a peak: a transient freed before the end of the image is not seen. From 0.2.0 the engine also samples the RSS every 50 ms during the image and records its highest value (`process_rss_peak_GiB`); the laptop's clean-clone acceptance sampled it every 0.5 s from outside, at most 7.68 GiB at 5.5 / 8 GiB ([r4-laptop](evidence/acceptance/r4-laptop/README.md#images)). The GPU figure that the engine reports (`gpu_peak_GiB`, also `torch_max_reserved_GiB`) is the PyTorch allocator's reserved peak, `torch.cuda.max_memory_reserved`: without the CUDA context and other processes, which `nvidia-smi` counts. Before the external review of 0.2.0, the engine reset that peak and started the RSS sampler after building the runtime, so a cold request's loads were outside the window. Since then both start before the runtime is built, for one image and for a group (`measured_from` in the result's memory).
- **Choices:** ConvRot everywhere; the step cache except at 512² with 5.5 GiB, where the time skipping step 7 saves does not pay its loss.
- **Against 0.1.0:** at 1024², exact mode takes 31–42 s on this laptop and FP8 29–31 s (above); ConvRot with skip 7 takes 13 s.

### Measured after the prompt fix

The laptop and the VAST, the same day as the fix ([evidence/prompt-graphs](evidence/prompt-graphs/README.md)):

| | Laptop | VAST (6 GiB cap) |
|---|---|---|
| Install-time compile, empty cache | 46.8 s | 28.2 s |
| A new server's first 1024² image after it, 4 / 6 GiB, before the warm-up at start ([with it](#the-warm-up-at-start)) | 22.1 s, of which 2.9 s loads the graph | 19.2 s, of which 1.6 s |
| Later images, 1024², prompts of 17 to 499 tokens | 15.1–19.3 s, 0 compiles | 12.3–13.4 s, 0 compiles |
| Other sizes after them | 768², 720×1280, 1184×896, 1536²: 0 compiles | 768², 720×1280, 1184×896: 0 compiles |
| Warm 1024², old against new code, same prompts | 18.4–18.5 s against 18.6 s (+0.6–1.1%) | block 35.6 against 36.1 ms (+1.4%) |
| 8-item quality against exact, old against new | 23.79 / 0.876 against 24.21 / 0.879 | |

The laptop's warm times are above this section's 12.7–12.9 s for both codes. The laptop has had the FP8 text encoder installed since, and earlier the same day it gave 14.6–15.3 s with the same packs; in these runs the early images matched that and the later ones slowed down, in old and new code alike, with slower disk reads for the streamed blocks ([where the time goes](evidence/prompt-graphs/README.md#where-the-time-goes)). The fix does not change that. The same cache gave the same pixels in two processes (6 of 6 images); every peak of the timing runs stayed within its budget, and every image compiled exactly when its plan said so. The quality run did not: one of its images started at 8.56 GiB with an 8 GiB budget, memory the quality tool's own comparison held between images ([below](#host-ram-what-the-figures-measure)).

### How close the planned time comes

Images without a compile or a graph to load, the time from the request to the image against the plan's (positive: slower than planned):

| Runs | Prompts | Images | Taken against planned: median (range) |
|---|---|---:|---|
| The release's matrix on the laptop, static graphs, before the prompt fix ([above](#measured-on-the-laptop)) | 2 corpus prompts at 3 sizes | 15 | median error 2.5% |
| The prompt fix, laptop: after-precompile, restart-4-6, restart-5.5-8, ab-new, quality ([evidence](evidence/prompt-graphs/README.md)) | 17 to 499 tokens, and the 8 quality items | 41 | median +18% (−12% to +53%) |
| The prompt fix, VAST: after-precompile, dynamic-cold, dynamic-restart | 15 to 500 tokens | 58 | median −4% (−10% to +1%) |
| The server with the warm-up, laptop and VAST, 1024² at 4 / 6 ([evidence](evidence/warm-up/README.md)) | 3 corpus prompts | 7 | −2% to +1% |

- **The laptop's runs of the prompt fix** slowed down as they went, in old and new code alike: steps 2–6 from ~1.6 s to ~2.0 s, with the disk's time per image unchanged ([where the time goes](evidence/prompt-graphs/README.md#where-the-time-goes)). The largest gap, +53%, is a 1536² image that waited 37 s for the disk. The profile does not see this slowdown: the plan is then optimistic.
- **The first image of a server** was planned 8–15% slower than it ran after the warm-up (laptop 18.0 and 18.3 s against 21.1; VAST 17.2 against 18.6), 11% without it (22.8 against 25.6).

### The inductor's cache on disk

Measured before the prompt fix, with one graph per size and token count. A second process (`release_perf_check.py quality`, the cache left by the matrix) loaded the graphs it had: the wide image's new graph cost 2.6 s over a warm image (15.2 s against 12.7; predicted 15.7), where the first process paid 11.7 s for it (24.4 s). A graph from the disk saves about 9 s; a cold first 1024² image costs about 16 s more than a warm one, a first image whose graphs are on disk 1–3 s. The calibration's single block: 9.8 s cold, 0.6 s cached.

### Quality, checked again through the engine

The probe's numbers (convrot-step-cache.md) came from `tools/compiled_probe.py`. The same four items made by the engine in the performance mode at 5.5 / 8 GiB (ConvRot + skip 7 chosen for each), against the exact references, and against the probe's own images (`quality-second-process.jsonl`):

| Item | Engine vs exact | Probe vs exact (documented) | Difference | Engine vs probe |
|---|---:|---:|---:|---:|
| cat-1024-s42 | 31.50 dB / 0.973 | 32.78 dB / 0.972 | −1.3 dB | 32.9 dB |
| hanfu-1024-s42 | 25.07 dB / 0.910 | 24.87 dB / 0.910 | +0.2 dB | 26.7 dB |
| neon_sign-wide-s42 | 25.35 dB / 0.864 | 23.58 dB / 0.834 | +1.8 dB | 24.6 dB |
| hanfu-1024-s7 | 23.60 dB / 0.903 | 24.21 dB / 0.912 | −0.6 dB | 27.7 dB |

All four within ±2 dB of the probe, the noise between two compiles (convrot.md). Recomputed here, the probe's images give exactly the documented numbers, so the references are the same.

### Limits

- One laptop. The VAST was not rerun with these profiles.
- The FP8 fallback without Triton is tested on the CPU (the planner and the engine's gate), not run on the GPU in this matrix.
- Groups never use ConvRot or the step cache: `budget.plan` offers both for one image only. A group with ConvRot has not been run on a GPU, so it is not planned.
- A Triton installed from the page needs a server restart (above).

## What the planner chooses

The tables of this section and of "Measured" are 0.1.0's profiles: FP8 weights and the tiled decode, without ConvRot and the step cache. An install without Triton gets less than [Profiles](#profiles) and more than these tables: no ConvRot, but the step cache is still planned (above).

Predicted seconds per image (`python -m zimage_consumer.budget --machine profile.json --size 1024x1024 --table --mode performance`). The letters say what the profile gives up: d = FP8 transformer, x = FP8 text encoder, t = tiled decode; no letter = exact. Exact mode in parentheses, "–" = refused.

The budget command line plans what it is given. Since 0.2.0 it plans the step cache in the performance mode, and ConvRot when given `--convrot-dir` (it then assumes that Triton works; the engine checks it). Its legend: d = FP8 transformer, r = ConvRot transformer, x = FP8 text encoder, s = step cache, t = tiled decode; c = DF11 transformer, k = DF11 text encoder (both exact). The tables below were made by 0.1.0's command line, without r and s.

### Laptop

**512²**

| VRAM \ RAM | 4 GiB | 6 GiB | 8 GiB | 12 GiB |
|---:|---:|---:|---:|---:|
| 3.0 GiB | 19 dx (46) | 12 dx (38) | 11 dx (29) | 11 dx (22) |
| 4.0 GiB | 15 dx (42) | 11 dx (34) | 10 dx (25) | 10 dx (21) |
| 5.5 GiB | 12 dx (36) | 11 dx (27) | 11 dx (20) | 10 dx (18) |

**1024²**

| VRAM \ RAM | 4 GiB | 6 GiB | 8 GiB | 12 GiB |
|---:|---:|---:|---:|---:|
| 3.0 GiB | 30 dx (53) | 29 dx (44) | 30 d (35) | 30 (30) |
| 4.0 GiB | 28 dx (44) | 28 dx (36) | 30 (30) | 28 (28) |
| 5.5 GiB | 29 dx (38) | 31 (31) | 30 (30) | 28 (28) |

**1536²**

| VRAM \ RAM | 4 GiB | 6 GiB | 8 GiB | 12 GiB |
|---:|---:|---:|---:|---:|
| 3.0 GiB | 86 t (–) | 85 t (–) | 84 t (138) | 84 t (136) |
| 3.5 GiB | 66 t (–) | 65 t (–) | 64 t (92) | 64 t (90) |
| 4.0 GiB | 65 t (–) | 64 t (70) | 63 t (69) | 63 t (68) |
| 5.5 GiB | 68 (68) | 67 (67) | 66 (66) | 65 (65) |

**2048²**

| VRAM \ RAM | 4 GiB | 6 GiB | 8 GiB | 12 GiB |
|---:|---:|---:|---:|---:|
| 3.8 GiB | 147 t (–) | 146 t (–) | 145 t (–) | 145 t (246) |
| 4.0 GiB | 147 t (–) | 146 t (–) | 145 t (–) | 145 t (246) |
| 5.0 GiB | 130 t (–) | 129 t (–) | 128 t (–) | 128 t (176) |
| 6.0 GiB | 130 t (–) | 129 t (–) | 128 t (137) | 128 t (136) |

### VAST

**512²**

| VRAM \ RAM | 4 GiB | 6 GiB | 8 GiB | 12 GiB |
|---:|---:|---:|---:|---:|
| 3.0 GiB | 11 dx (25) | 10 dx (20) | 9 dx (16) | 10 (10) |
| 4.0 GiB | 10 dx (23) | 10 dx (18) | 10 d (14) | 10 (10) |
| 5.5 GiB | 11 dx (20) | 10 dx (16) | 11 (11) | 10 (10) |

**1024²**

| VRAM \ RAM | 4 GiB | 6 GiB | 8 GiB | 12 GiB |
|---:|---:|---:|---:|---:|
| 3.0 GiB | 27 (27) | 26 (26) | 25 (25) | 25 (25) |
| 4.0 GiB | 26 (26) | 26 (26) | 25 (25) | 25 (25) |
| 5.5 GiB | 27 (27) | 26 (26) | 26 (26) | 25 (25) |

**1536²**

| VRAM \ RAM | 4 GiB | 6 GiB | 8 GiB | 12 GiB |
|---:|---:|---:|---:|---:|
| 3.0 GiB | 60 t (–) | 60 t (64) | 59 t (64) | 59 t (63) |
| 3.5 GiB | 60 t (–) | 60 t (63) | 59 t (63) | 59 t (62) |
| 4.0 GiB | 60 t (–) | 60 t (63) | 59 t (63) | 59 t (62) |
| 5.5 GiB | 60 (60) | 60 (60) | 59 (59) | 59 (59) |

**2048²**

| VRAM \ RAM | 4 GiB | 6 GiB | 8 GiB | 12 GiB |
|---:|---:|---:|---:|---:|
| 3.8 GiB | 121 t (–) | 120 t (–) | 120 t (–) | 120 t (146) |
| 4.0 GiB | 121 t (–) | 120 t (–) | 120 t (–) | 120 t (146) |
| 5.0 GiB | 121 t (–) | 120 t (–) | 120 t (127) | 120 t (126) |
| 6.0 GiB | 121 t (–) | 121 t (–) | 120 t (127) | 120 t (125) |

On the VAST, with a fast disk and PCIe Gen3 x16, FP8 pays only at 512² with little RAM; on the laptop, at every size up to 1024² when the RAM cannot hold the weights. The tiled decode pays above 1024² wherever the exact decode would need RAM for its workspace or would not fit.

## Measured

`tools/perf_matrix.sh` runs, for each budget, three images in one process (so the planner may switch weights between them) and the 1536² and 2048² in another, then compares them with the original. The budgets are those of exact mode's matrix ([budget.md](budget.md#with-the-planned-decode-on-the-vast)), so every cell has its exact-mode time beside it. Logs in [evidence/performance](evidence/performance/).

### On the VAST

RTX 3060 12 GB, Linux, NVMe at 3.7 GB/s. Seconds measured, exact mode in parentheses (from the exact matrix), and the profile chosen (no letter: exact).

| VRAM | RAM | 512² | 1024² | 1344×768 | 1536² | 2048² | Peak RSS (predicted) |
|---:|---:|---|---|---|---|---|---:|
| 5.5 GiB | 4 GiB | **11.0 dx** (20.5) | 29.4\* (26.6) | 26.0 (26.0) | 63.8 (63.8) | **127.2 t** (refused) | 3.78 (3.7) |
| 5.5 GiB | 8 GiB | 15.4 (15.3) | 26.7 (26.7) | 26.1 (26.1) | 66.7 (66.7) | **126.2 t** (134.3) | 7.79 (7.6) |
| 5.5 GiB | 12 GiB | 18.4 (18.3) | 25.5 (25.4) | 24.9 (24.8) | 69.4 (69.3) | **125.6 t** (133.0) | 11.70 (11.6) |
| 4.0 GiB | 6 GiB | **12.3 dx** (20.5) | 31.0\* (26.3) | 24.9 (25.7) | 67.4 (67.5) | **128.9 t** (refused) | 5.80 (5.7) |
| 3.5 GiB | 10 GiB | 17.6 (17.6) | 25.8 (25.6) | 25.1 (25.0) | 70.1 (70.0) | **134.1 t** (refused) | 9.78 (9.6) |
| 3.0 GiB | 12 GiB | 19.1 (18.9) | 25.4 (25.3) | 24.7 (24.7) | **69.7 t** (73.2) | **140.7 t** (186.1) | 11.70 (11.6) |

\* After the 512² in FP8, the runtime goes back to bf16: a rebuild (about 3 s) and an empty cache. The planner counts it, and the exact profile is still the better choice.

- **Where it pays:** 512² with little RAM (FP8, −40%), and 2048² in every budget: it now fits in 4 GiB of RAM, where exact mode asks for 6.7–11.7 GiB, and it is 6–25% faster.
- **Where it does not:** at 1024² and 1344×768 the VAST is limited by compute, and FP8 would not save the 10% its loss costs. These images stay exact.
- **Bits:** all 21 images whose profile is exact are identical to the original.
- **Quality:** 512² in FP8 23.0 dB; tiled decode 41.9 dB at 2048², 44.0 dB at 1536².
- **RAM:** always below the budget, at most 0.18 GiB above the prediction.
- **Time:** within 7% of the prediction, except 2048² with a single streaming slot (3.0/12: +11%).

### On the laptop

RTX 3060 Laptop 6 GB, Windows 11, NVMe at about 2 GB/s. The original does not run here, so the images are compared with earlier exact-mode runs on the laptop, which are identical to what the original would give on this GPU. Exact-mode times in parentheses where they were measured with the same budget.

| VRAM | RAM | 1024² (2 images) | 1344×768 | 1536² | 2048² | Peak RSS (predicted) |
|---:|---:|---|---|---|---|---:|
| 5.8 GiB | 4 GiB | **30.5, 29.8 dx** (42.3) | **29.0 dx** (40.6) | 73.3 | **144.5 t** (refused) | 3.82 (3.7) |
| 5.8 GiB | 6 GiB | 35.8, 33.9 | 33.0 | 73.5 | **148.3 t** (refused) | 5.75 (5.7) |
| 4.0 GiB | 6 GiB | **30.7, 29.0 dx** (40.8) | **28.4 dx** (38.3) | **74.2 t** | **177.1 t** (refused) | 5.75 (5.7) |
| 3.5 GiB | 9 GiB | 40.5, 36.3 | 35.8 | **75.8 t** (99.3) | refused: needs 3.8 GiB of VRAM | 8.75 (8.7) |
| 3.8 GiB | 9 GiB | | | | **187.6 t** (refused) | 8.74 (8.6) |

- **Where it pays:** with 4–6 GiB of RAM, FP8 makes 1024² 27–30% faster: the laptop's disk is the limit there. 1536² with 3.5 GiB of VRAM is 24% faster tiled, and 2048² runs with 4 GiB of RAM.
- **Bits:** all 11 images whose profile is exact (in this matrix and in the first one, below) are identical to the earlier exact runs.
- **Quality:** FP8 22–26 dB at 1024², 21.6 dB at 1344×768; tiled decode 40.8 dB at 1536², 42.7 dB at 2048².
- **RAM:** always below the budget, at most 0.14 GiB above the prediction.
- **Time:** the FP8 images are within 7% of the prediction; the others are underestimated by 6–23%, and 2048² with a single streaming slot by 21–25%. The laptop under a long load is slower than in the short calibration: the same 2048² took 131 s of denoising as the first image of a process and 146 s after a 1536².

### Every profile gives one image

The bits of performance mode depend on the profile, not on the budget: across all the runs, the same image with the same profile always has the same PNG (laptop: 16 image-profile pairs over 47 runs; VAST: 14 pairs over 60 runs). The tiled 2048², for example, is the same with 3.0 or 5.5 GiB of VRAM and 4 or 12 GiB of RAM.

### FP8 quality, text encoder included

The first matrix used a looser rule: the most lossless profile within 5% + 0.5 s of the fastest, with the text encoder in FP8 ranked as a smaller loss than the transformer. It chose an FP8 text encoder to save 1–2 s at 1024², and an FP8 transformer that saved nothing, only to avoid a rebuild ([first VAST matrix](evidence/performance/vast-matrix-first-rule.log), [first laptop matrix](evidence/performance/laptop-matrix-first-rule.log)). Measured on the 24 images of [profiles.md](profiles.md), the FP8 text encoder alone changes the image as much as the FP8 transformer:

| 24 images, 512² and 1024², VAST | Median PSNR (min) | Median SSIM (min) | Pixels > 16, median |
|---|---:|---:|---:|
| Natural variation (other attention backend) | 33.1 dB (22.6) | 0.979 (0.840) | 3% |
| FP8 text encoder only | 24.9 dB (17.7) | 0.928 (0.702) | 8% |
| FP8 transformer only | 24.2 dB (16.8) | 0.909 (0.649) | 12% |
| Both FP8 | 23.8 dB (17.4) | 0.902 (0.674) | 13% |

(Medians over the 24 images; [profiles.md](profiles.md) gives the medians of the two sizes.) Hence the current rule: any FP8 has the same loss, and must buy 10% + 2 s ([comparison sheet](evidence/performance/grid-fp8-text-encoder.jpg)).

#### Beside ConvRot

Until 0.3 the FP8 text encoder beside ConvRot counted as 1 unit more than FP8 alone, so 2 more than ConvRot, and on the laptop, where it was installed, the planner chose it to save a predicted 2 s. Measured on December 12, 2026, with the same ConvRot transformer, step 7 reused and exact decode, 1024², 4 GiB of VRAM and 6 of RAM, against the exact images (14 images, 12 prompts; [data](evidence/performance/convrot-text-encoder.json), [comparison sheet](evidence/performance/convrot-text-encoder.jpg)):

| Text encoder | Mean PSNR (min) | Mean SSIM (min) | Time, median of 5 |
|---|---:|---:|---:|
| The original's, bf16 | 27.0 dB (21.4) | 0.923 (0.822) | 15.5 s |
| FP8 | 24.4 dB (17.7) | 0.888 (0.735) | 14.5 s |

(Each timed image, with a new prompt, started with the GPU at 60 °C. Later that day, after images at another budget in the same process, two more took 17.2 and 16.5 s with the bf16 one: [data](evidence/img2img/laptop-before/laptop-switch.json).) FP8 saved 1 s and moved the image farther from the exact one in 11 of 14 cases; in one a car is gone. Its loss now counts in full beside ConvRot. With the laptop's two profiles, at 512², 1024² and 1344×768 in 15 budgets each, the planner then keeps the bf16 text encoder in every budget that fits, where ConvRot's graph is loaded; before, it took FP8 in half of them. Without ConvRot the choices are the same as before.

### A fix to the VRAM minimum

The first laptop matrix stopped with an out-of-memory error at 2048² with 3.5 GiB of VRAM: the planner had predicted that one streamed block and the activations fitted, with 2 MiB to spare. The activations of one block are 0.108 MiB per token on both machines; in the whole transformer the peak is 0.117 MiB per token, and on the laptop the allocator adds about 100 MiB of fragmentation ([log](evidence/performance/laptop-2048-oom.txt)). The planner now counts 0.125 MiB per token: 2048² needs 3.8 GiB of VRAM on the laptop (it ran, peak 2.24 GiB allocated of 2.44) and 2.9 GiB on the VAST. The same rule applies to exact mode.

## Use

```sh
# What performance mode would choose, and the time, for every budget
uv run python -m zimage_consumer.budget --machine profile.json --size 1536x1536 --table --mode performance
# Generate under a budget; the FP8 weights are expected in SNAPSHOT-fp8 (or --fp8-dir)
uv run python tools/capture.py models/Z-Image-Turbo benchmarks/corpus.json runs/perf \
    --runtime consumer --mode performance --vram-budget-gib 5.8 --ram-gib 6 --machine profile.json
# The matrix of this page
tools/perf_matrix.sh profile.json
```
