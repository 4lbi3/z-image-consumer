# Release notes: 0.2.0

December 2026. What changed since [0.1.0](../README.md#roadmap). The exact mode gives the same bits as before: hanfu-1024-s42 is still `1f2f553f…` on the laptop, through the command line and through the page.

## What is new

- **The planner chooses the streaming slots.** The transformer used to stream through 3 slots. The planner now tries 3, 2 and 1 under the same VRAM budget and takes fewer only when they are predicted faster by more than 2% + 0.2 s. On the laptop's profile that is up to 7.1% faster, where the disk is the limit ([budget.md](budget.md#streaming-slots)).
- **Groups of images.** Several images of one request run together, and each streamed block is read once per step for the whole group. Every image keeps its exact bits. On the laptop, eight 512² images with 4 GiB of RAM are estimated at 60 s instead of 289 s. `--group` sets the size, or the planner chooses it, up to 8 ([multi-image.md](multi-image.md)).
- **DF11 lossless weights.** This is an optional copy of the transformer, 12.31 GB → 8.27 GB, that the GPU decodes into the same bytes. The planner plans each image with both copies and takes the faster. Both are exact. It is up to 32% faster at 512² on the VAST, and level at 1024² ([compression.md](compression.md)). The model manager makes the copy locally (`--lossless-dir`, `--no-lossless`).
- **ConvRot's int8 transformer** in the performance mode. This is Comfy-Org's W8A8 file with 256-channel Hadamard rotations, imported into our layout. All of its blocks run through one `torch.compile` function, and it needs Triton. It gives 26.7 dB / SSIM 0.930 against exact on 8 items, where FP8 gives 23.7 / 0.870 ([convrot.md](convrot.md), [performance.md](performance.md#profiles)). One compiled graph serves every size and prompt, and the Models panel compiles it at install time, so no image waits for a compile ([a new prompt never compiles](#a-new-prompt-never-compiles)). The inductor's cache on disk serves every later process.
- **The step cache** in the performance mode. Step 7 skips the 30 main layers and reuses step 6's residual: 33.7 dB alone, 25.5 dB with ConvRot. The planner takes it only when the time it saves pays its loss ([step-cache.md](step-cache.md), [convrot-step-cache.md](convrot-step-cache.md)).
- **The model manager.** The page's Models panel downloads, checks and converts the models per mode:
  - the exact pack is 32.8 GB to download;
  - the performance pack is 14.4 GB;
  - FP8 and DF11 are local conversions;
  - Triton for ConvRot is an install and a GPU check;
  - the panel measures the computer.

  Downloads resume and are checked against pinned digests. Verify hashes the files, and a damaged component is set aside until Repair. The planner sees only what is installed ([models.md](models.md)).
- **The install flow.** `install.bat` installs the program and its page only: uv, the environment, the GPU check. `start.bat` opens the page on the Models panel when no model is there. The command line has the same actions: `python -m zimage_consumer models list|install|verify`.

## Measured

| What | Where | Result |
|---|---|---|
| Exact mode, regression | the VAST (RTX 3060 12 GB, Linux), fresh clone, r3 | 75 images compared tensor by tensor, all identical to their references. They covered six VRAM/RAM budgets, the lossless transformer, groups of 2 and 4, and 1 to 3 slots. 109/109 negative controls caught ([r3](evidence/acceptance/r3/README.md)) |
| Clean-clone acceptance | the laptop (RTX 3060 Laptop 6 GB, Windows 11), r4 | The repository was cloned from GitHub, then `install.bat`, `start.bat` and both packs downloaded from the page. Exact: `1f2f553f…` through the page and the CLI. Performance: ConvRot with step 7 reused, 13.0 s for a warm 1024², within 5.5 / 8 GiB ([r4-laptop](evidence/acceptance/r4-laptop/README.md)) |
| This release's fixes | the laptop | Exact `1f2f553f…` with DF11 and with bf16; ConvRot within the budget, its pixels `be127e1e…` as in r4 after one of two cold compiles ([release-fixes](evidence/release-fixes/README.md)) |
| Performance profiles | the laptop, r4, `tools/release_perf_check.py` | Warm 1024² in 12.7–13.4 s against 31–42 s exact and 29–31 s FP8 in 0.1.0. The first image of a size took 24–32 s with its compiles. Median time error 2.5% against the plan, in this matrix of static graphs (after the prompt fix: [how close the planned time comes](performance.md#how-close-the-planned-time-comes)). Every VRAM peak within its budget ([performance.md](performance.md#profiles), [evidence/release-perf](evidence/release-perf/)) |

## Fixed after the review

The internal review of the 0.2.0 candidate found 7 important and 19 minor issues. All are fixed on this branch, with tests that fail on the code before each fix:

- **Damaged components.** A failed Verify now sets the component aside: the planner no longer uses it, and Install repairs it.
- **The bf16 cast.** It runs in a subprocess and streams one tensor at a time, so its RAM is one tensor rather than a 10 GB shard. The cast and the other RAM-heavy steps drop the runtime first.
- **Groups.** ConvRot is planned for one image at a time only, like the step cache.
- **The first ConvRot image.** The first ConvRot image of a process pays a start cost of 2.5 s in the plan.
- **ConvRot failures.** A ConvRot failure in a Triton kernel turns ConvRot off for the process. The image is made again without ConvRot only when another transformer is installed (bf16, DF11 or FP8, for example with the exact pack). With the performance pack alone there is no other transformer: the image is refused with ConvRot's error, and the message says to install another transformer in Models or to restart the server to try ConvRot again.
- **Other fixes:**
  - a lock per component between processes;
  - the staging an import leaves when the server closes before its clean-up is removed;
  - the server starts in setup mode when the engine cannot be built;
  - the machine profile is written atomically;
  - the page keeps its state when it loses the server.

## Fixed after the external review: the runtime, DF11 and the planner

The external review of the 0.2.0 candidate asked for changes before the merge. These are fixed, each with a test that fails on the candidate (e59ed15):

- **A failed DF11 start.** A read error while the transformer phase loaded its base or resident blocks left its weight-loader thread and its GPU slots behind. The phase now closes itself on any error before it starts.
- **The DF11 decoder's check.** The decoder is compiled and checked once per GPU, one caller at a time, and no caller gets it before its check passed.
- **DF11 and a quarantined bf16 shard.** A bf16 shard set aside by Verify no longer hides a healthy DF11 copy: the copy is judged by its own conversion record, and compared with the bf16 original only when that is complete and not damaged.
- **The budget command line** plans from the installed weights, as the engine does: with the performance pack alone it no longer fails.
- **A ConvRot failure with the performance pack alone** says what helps instead of retrying (see the ConvRot line above).
- **The Least preset** of the page probes with the same weights as the real plan, so it works with ConvRot alone, and its RAM fits with the VRAM it set.
- **The memory window.** An image's GPU peak and RSS peak are measured from before its runtime is built. The GPU figure is the PyTorch allocator's reserved peak ([performance.md](performance.md#measured-on-the-laptop)).

## Fixed after the external review: the model manager

These fixes in the model manager have tests that fail on the candidate (`e59ed15`):

- **A file damaged in place.** Resume and Repair hash a file already in place before keeping it. A shard whose header changed, its length kept, is downloaded again alone; it used to block the repair from the page.
- **Records shared by processes.** `.zic-models.json` and `CONVERSION.json` are read again and replaced under a lock at each update. The page and the command line installing different components used to lose one of the two records.
- **A cancelled cast.** Cancel removes the cast subprocess's temporary output (`*.zic-new.tmp`, up to 5 GB) once it has exited, and keeps the float32 download for Resume.
- **The disk a resume needs.** The disk check counts only the files still to make. Resuming the bf16 transformer after two of its three shards asked for 22.3 GB, and was refused with 10 GB free; it needs 7.0 GB and the reserve.
- **Measure with DF11 only.** With DF11 as the only transformer, Measure runs the quick measure (no real image, whose runtime needs the bf16 weights). It used to fail, so a new computer could not finish its setup.
- **ConvRot's config and index.** The registry now records, verifies and repairs the `config.json` and the index the import writes. Without its config, ConvRot used to stay available and pass Verify, and the engine could not start with the performance pack alone. Repair writes those two files again without downloading 6.2 GB.

## Fixed after the external re-review: the measure, the Least preset and a retry's figures

The external re-review of the candidate (`85d144a`) asked for more changes. These have tests that fail on `85d144a` ([evidence](evidence/rereview-fixes/README.md)):

- **A failed ConvRot probe.** When Triton imports but ConvRot's block fails to compile, Measure now writes the profile anyway: the other measures are kept, ConvRot keeps its defaults, and the error is printed and kept in the profile. It used to stop before writing `profile.json`, and the server stayed in setup mode even with healthy bf16 weights.
- **`tools/calibrate.py` by hand with DF11 only.** Without `--disk-dir` it now reads the disk on the installed transformer (bf16, else FP8, ConvRot or DF11), as [models.md](models.md#calibration) says. It used to read the empty bf16 directory and stop on `max() iterable argument is empty`.
- **The Least preset at any size.** The planner's minimum VRAM and RAM are no longer rounded to two decimals, so the page's rounding up to the slider's step always fits. At 1008², 1312² and 1648² with ConvRot alone the preset used to set 0.1 GiB of VRAM too little.
- **A ConvRot retry's figures.** When an image is made again without ConvRot, its time runs from the first start, and its peaks are the largest of both attempts. The attempt that made the image keeps its own figures, labelled `last_attempt` ([performance.md](performance.md#triton-and-without-it)). They used to be the second attempt's alone, without saying so.
- **Negative controls.** Three of `tools/negative_controls.py`'s fragments (M2, C6, C12) no longer matched the source. They match again, and each is caught.
- **ConvRot's error says its cause.** A compile failure reached the page as dynamo's first line alone, `BackendCompilerFailed: backend='backend' raised:`; the refusal and the Models panel now give the error it wraps. Found in the GPU check below.
- **The first start with the performance pack alone, on the laptop.** From an empty models directory, the page's model manager installed the pack (14.43 GB in 234 s), checked Triton and measured the computer; the server then left setup mode. A 1024² performance image took 42.7 s with its first compile (49.6 s planned) and 12.9 s after it (14.1 s planned), within 5.5 GiB of VRAM and 8 GiB of RAM. With ConvRot's compile failing, the image is refused with its cause and what helps ([evidence](evidence/rereview-fixes/README.md#the-first-start-with-the-performance-pack-alone)).

## Fixed after the external re-review: the model manager

Four more problems were in the model manager. Each fix has a test that fails on 85d144a ([models.md](models.md#disk)):

- **The disk's reserve during a repair.** A shard in place and recorded as done cost nothing in the disk check; Resume then found its hash wrong and downloaded it with only the reserve free. Every kept file is now hashed first, and the disk is checked again for the files actually to make (a bf16 shard: its float32 download and its cast, 14.96 GB for the first) before anything is written.
- **Verify after a ConvRot repair.** When the local repair of the config or index fell back on the import, the record kept a damaged shard's digest, and the next Verify moved the newly imported shard aside. The import's files are now recorded as it made them.
- **A small ConvRot repair.** Rewriting the config or the index is priced at their own bytes, not at the import's 12.5 GB and the reserve: it used to need 13.57 GB free for a 473-byte file. The disk is checked again before any fallback on the import.
- **An incomplete ConvRot in the planner.** With its index and one shard removed, ConvRot was still offered. Without the index, completeness now comes from the import's marker and the manager's record. A config without the layer counts the engine reads leaves ConvRot unavailable, and Repair writes it again.

## Fixed after the third external re-review

The third external re-review of the candidate (`4d8fa60`) asked for these changes. Each fix has a test that fails on `4d8fa60`, and the reviewer's reproduction script shows none of the problems after them ([evidence](evidence/rereview3-fixes/README.md)):

- **A copy's config.** A DF11, FP8 or ConvRot copy is usable only when its `config.json` holds the base snapshot's config of the same component, transformer or text encoder, also when the bf16 shards are gone. A DF11 copy whose config said one layer instead of two used to pass Verify and be planned in the exact mode, and the runtime built a one-layer transformer; with an empty config the server stayed in setup. The registry, Verify, the planner, Repair and the runtime now share one decision. Repair writes a managed copy's config again from the base, without the conversion ([models.md](models.md#copy-configs)).
- **ConvRot's staged checkpoint.** A Resume hashes the checkpoint kept in the staging area against its pinned digest before the import, and downloads it again alone when it differs. One byte changed in it, header and length kept, used to be imported, and the digests of what it gave were recorded, so Verify passed.
- **The disk for that Resume.** The staged checkpoint counts as already on the disk. The re-review's fixture was refused with 1,600,000 bytes free for an import that needs less; on the real pack, 6.2 GB were charged again.
- **The planner's command line.** `--convrot-dir` plans ConvRot only for a directory the engine would use. With the index and one shard removed, it used to plan `dit=convrot`.
- **Next to these.** A conversion (DF11, FP8) or ConvRot's import hashes the installed files it reads against their pinned digests before it runs; a byte changed in a bf16 shard since its install used to be converted, and the copy passed Verify. An FP8 copy needs every tensor its marker records, as DF11 and ConvRot already did.
- **The retry test without a driver.** `RetryMetrics.test_the_failed_attempt_measures_itself` made a CUDA generator and failed on a machine with no CUDA driver. It simulates the missing driver and stubs the generator, and the whole suite passes with `CUDA_VISIBLE_DEVICES=""`.
- **Negative controls.** MM7's fragment, and two others the fixes moved (MR11b, RR3b), match the source again; new controls cover each fix of this round.
- **Where a retry's figures are.** Every figure is in the PNG's metadata; the page and its API show the request's total time and the retry's planned time only ([performance.md](performance.md#triton-and-without-it), [ui.md](ui.md)).

## The request panel, redesigned

The page's request panel was long: on the laptop's screen Generate was below the fold. It is now short, and the technical part is under **Advanced settings**, closed by default ([ui.md](ui.md#web-ui)):

- **The main panel** holds the prompt, the mode, the size (presets, and *Custom*), one line for the budget, the estimated time, and a full-width Generate button. The estimate and Generate are pinned at the bottom of the panel. All of it fits at 1280×600 and above (the laptop's 1920×1080 at 150%, less the browser's bars) without scrolling. On narrow windows the panel goes above the image, with the estimate and Generate pinned to the bottom of the window.
- **Budget presets.** *All free*, *Light* and *Least* are now *Fastest*, *Balanced* and *Lightest*, and a budget set by hand is *Custom*. *Balanced* is the default: up to two thirds of the GPU (at least 4 GiB) and a third of the RAM (at least 6 GiB), never more than is free now; on the laptop, 4.0 GiB of VRAM and 6.0 of RAM. Before, the page started with everything free. On the laptop's profile *Balanced* costs about 1 s at 1024² in the exact mode, but up to half more time at 2048² in the performance mode, so when *Fastest* would save at least 10% and 3 s, a button beside the budget line says how much and switches to it. *Lightest* now follows the size and the mode, with the same rounding as *Least*. The page remembers the preset by name, so *Fastest* and *Balanced* take the memory free when the page opens; the budgets the old page stored are kept, as *Custom*.
- **The estimate** says the time, its range when wide, and one tag: *Bit-exact* or *Approximate*, plus the one-time compile when the plan has one. A refusal says why, with its one-click fix. The full breakdown moved to Advanced settings, with the seed, any size, the presets and the sliders.
- **No computer name on the page.** The header used to show `profile: <name>`, and the machine profile is named after the computer. The page now shows only the GPU's model, in Advanced settings; the profile's name is in that line's tooltip.
- **Kept:** Ctrl+Enter (now from anywhere but the Models panel), the queue, Cancel and the progress, the history, *Use these settings* (which fills Advanced settings too, and names the preset the budgets match), labels and keyboard focus. Advanced settings stays open or closed across visits.
- **Without a GPU.** `tools/ui_preview.py` serves the page on the planner alone, from the tests' inventories and the laptop's profile, beside a server that is making images. `tools/ui_screenshots.py` takes the docs' two screenshots through it. `tools/negative_controls.py --only NAME` runs some of the regressions.

`/api` is unchanged. `tests/test_ui_page.py` checks that the page shows the profile's name only as a tooltip, that every element the script reads is in the page, that the details are inside Advanced settings, and that the preview plans without CUDA and refuses images; three negative controls (UI1–UI3) put each regression back.

## A new prompt never compiles

After the third re-review, the user's first test of the candidate on the laptop found 1024² images of 23.8 and 42.3 s where 15 s was expected. The cause was ConvRot's compile: one graph per token count. Captions are padded to 32 tokens, so each new caption-length bucket compiled a graph for about 10 s, and a process's first image compiled two. Dynamo's logs on the old code showed no other cause: the only guard that failed was the token count, and there was no graph break ([evidence](evidence/prompt-graphs/README.md)).

- **One graph for every size and prompt.** The compiled blocks mark their token dimension dynamic, from 32 to 32768 tokens. That range covers 2048² with a 512-token prompt and keeps 32-bit indices. The planner prices one graph (`budget.COMPILED_GRAPH`), compiled or loaded once per process.
  - On the VAST, 40 images over 3 sizes and caption buckets from 32 to 512 tokens compiled once in all.
  - Warm, the dynamic graph is 0.6–1.1% slower than the static one on the laptop (A/B/A, same prompts) and 1.4% per block on the VAST.
  - The 8-item quality is unchanged within noise: 24.21 dB / 0.879 against 23.79 / 0.876 with the old code under the same conditions.
  - Fixed caption padding was rejected: it needs an attention mask that moves attention off flash, and 9% more tokens at 1024² ([performance.md](performance.md#before-the-prompt-fix-one-graph-per-token-count)).
- **Compiled at install time.** After Triton's check, the Models panel compiles the graph in a subprocess, with progress and its own estimate: 46.8 s on the laptop, 28.2 s on the VAST. The subprocess makes one 512² image, then calls the graph at the token counts of all 11 preset sizes and of the custom extremes; none may compile another graph.
  - "Compiled for this GPU" in the panel offers it again when it was cancelled, failed or is out of date after a PyTorch or Triton upgrade.
  - `python -m zimage_consumer models compile` runs it from the command line, and `models install pack:performance` runs it too once Triton is checked.
  - If it fails, ConvRot still works: its first image compiles instead.
  - After it, before the warm-up at start (below), a new server's first 1024² image at 4 / 6 GiB took 22.1 s on the laptop, of which 2.9 s loaded the graph; no later image compiled ([models.md](models.md#the-compile)).
- **Triton's FP fusion pinned.** `TRITON_DEFAULT_FP_FUSION=1` is set, unless the user set it, before Triton is imported. Triton 3.10 will change the default and with it ConvRot's pixels ([performance.md](performance.md#tritons-fp-fusion)).
- **A quieter console.** Inductor's "Not enough SMs to use max_autotune_gemm mode", harmless on the laptop's 30-SM GPU, no longer reaches start.bat's window. It is logged once at INFO.
- **Determinism as before.** One compile cache gives the same pixels in every process: 6 of 6 images in two processes on the laptop. Two cold compiles may still differ.
- **Upgrading from the candidate.** Its `graphs.json` listed token counts. They are ignored, and the panel shows the compile as out of date until it runs again.
- **Tests and controls.** CPU tests, with inductor stubbed, check that a new caption length needs no new graph and that the planner prices what the blocks compile. The manager's compile task, its record, the command line and the warning filter have tests too. Negative controls PG1–PG6 and PC1–PC9 bring each of these back.

## The first image after a start

After the prompt fix, a new server's first ConvRot image still took about 7 s more than a warm one on the laptop: 2.9 s to load the graph and about 2.9 s for its kernels' first launches in step 1.

- **Warmed up at start.** Once the planner has run, the server calls the compiled graph once in the background, when ConvRot may run and its graph is compiled for the PyTorch and Triton installed now ([performance.md](performance.md#the-warm-up-at-start)).
  - Its inputs are zeros laid out as the first image's call, which the engine records in `graphs.json`: shapes, strides, dtypes, the Parameter type and the inference flag that dynamo guards.
  - An image asked for meanwhile waits for it: the page says "warming up ConvRot…".
  - The planner then prices no start for the graph. A failed warm-up leaves the first image to load it, as before.
  - On the VAST at 4 / 6 GiB, the first 1024² image of a new process took 16.5 s instead of 19.3 s, with 0 graphs at it and the same pixels. The warm-up took 2.8 s ([evidence](evidence/warm-up/README.md)).
  - What remains is the first image's runtime build and the first fill of its RAM cache, which its plan includes.
  - The install-time compile records the call, so the first start after installing warms up (checked on the VAST from an empty cache: first image 17.2 s against 13.1 s). After an upgrade from a build that recorded none, `models compile` runs its image again to record it (it used to answer "already"); until then the first image records it.
  - The first image's plan prices the runtime's first build at `Machine.build_s` (1.2 s) instead of a rebuild's 3 s: it was planned 3.1 s slower than it ran.
  - On the laptop at 4 / 6, through the real server: the first 1024² image took 22.8 s without the warm-up and 18.0 s with it (first start after `models compile`; a restart 18.3 s), against 15.1–15.4 s for the next ones, with the same pixels.
- **Tests and controls.** CPU tests check that a recorded call leaves the next images nothing to compile, that a record without the Parameter type or the inference flag would, and the engine's and the server's warm-up. Negative controls WU1–WU12 bring each of these back.

## RAM within the budget when an image starts

0.2.0's quality run through the engine recorded an RSS peak of 8.56 GiB at 5.5 / 8 GiB for one image. The process held it when the image started: the quality tool's SSIM, run between images in the same process, left about 0.9 GiB ([evidence](evidence/ram-peak/README.md)).

- **What the figures are.** `process_rss_peak_GiB`, on which the budget is kept, is the working set on Windows (the RSS on Linux), sampled from before the runtime is built. Each image now also records `process_rss_start_GiB`, what the process held when it started, and `process_private_peak_GiB`, the private memory (Windows' commit charge, which leaves out the RAM cache). `rss_metric` names the first ([performance.md](performance.md#host-ram-what-the-figures-measure)).
- **Released, counted, shrunk first.** Before each image the engine releases Python's garbage and the C heap's free memory, counts what the process still holds beyond the plan's figures in the plan (`memory.held_MiB`), and gives back the RAM cache a smaller plan does not keep before the image's measure starts. On the VAST a 1024² image at 5.5 / 8 after a 2048² exact one at 5.5 / 14 had started at 9.87 GiB; now 7.55, peak 7.60.
- **The quality tool's SSIM** blurs with two 1-D passes: the same values, without the 2-D convolution's temporaries.
- **Measured** at 4 / 6 and 5.5 / 8 on the laptop and the VAST, with sequences that change size, mode and budget, a group, and 0.9 GiB held between images: every working-set peak within the budget (laptop at most 7.82 of 8 and 5.70 of 6). The private figure stayed within it too, except 6.26 of 6 when the test itself held 0.9 GiB of private memory, which the cache's release cannot offset.
- **Tests and controls.** CPU tests for the three figures, the release, the count, the early shrink and the SSIM; negative controls RP1–RP9.

## Fixed after the Codex review: the engine

A review of experimental 8052d6a found these in the engine, the install-time compile and the server.

- **RAM held before the first image.** Without a runtime (at start, or after it was dropped for a task), the held memory counted 0 whatever the RSS: a process holding 7 GiB could start a 6 GiB image. It now counts all the RSS beyond `base_rss` there ([performance.md](performance.md#host-ram-what-the-figures-measure)).
- **A switch of weights within the measure.** After a large-budget exact image, a ConvRot image at a smaller budget closed the exact runtime, and its RAM cache, only at the start of its load, inside its measure. The outgoing runtime is now closed before the measure starts, as a smaller cache of the same weights was already given back.
- **A compile cancelled or failed during its check.** The install-time compile's image recorded the graph before the check of every size ran, so a run stopped by the user, out of memory or compiling another graph showed Compiled, and `models compile` then answered "already". `graphs.json` is now marked `validated` only once the check has passed, and the mark is removed when a compile starts ([models.md](models.md#the-compile)).
- **The upgrade's record.** A record with the graph and no warm-up call (the laptop's, after the upgrade) showed Compiled and hid Compile now. It is Out of date now, as are a graph an image compiled on its own and an unfinished compile; `compile.reason` says why. The panel itself is unchanged.
- **The warm-up beside the measure.** The warm-up at start held only the engine's lock, so a calibration or a conversion could run beside it on the GPU. It now holds the server's GPU lock too, taken in the same order as an image.
- **The inductor cache changed or cleared.** `graphs.json` now records the cache's directory, its FX graph and AOTAutograd entries and the GPU: another directory, a cache cleared since or another GPU is out of date and priced as a cold compile. It does not check the generated code and the Triton kernels themselves (see Known limits).
- **PyTorch's default cache taken for the user's.** The engine read `TORCHINDUCTOR_CACHE_DIR` when its module was imported; PyTorch writes its own default there when `torch._dynamo.utils` is imported, so a process that imported it first compiled into PyTorch's default directory instead of beside the models (the GPU test did; the server and the compile did not). The user's choice is now read when the package is first imported. Found because the record now checks the directory.
- **A malformed `graphs.json`** (an array, `graphs: null`, entries of the wrong type) raised in the Models panel and in the planner. It is out of date now, and the next image or compile writes it again.
- **A retried request's start.** After a ConvRot failure, `memory.process_rss_start_GiB` was the retry's own start. It is now the first attempt's, where the window begins; the retry's is in `memory.last_attempt`.
- **The compiled blocks without CUDA.** A compiling call synchronised CUDA unconditionally, so `tests/test_compiled.py` failed on a machine without a GPU. It waits for CUDA only when its output is on the GPU.
- **Tests and controls.** `tests/test_codex_engine.py`, with `tests/test_held_ram.py`, `tests/test_precompile.py` and `tests/test_warmup.py` updated; negative controls CX-E2 to CX-E16. PC5, WU7, WU11 and RP8 follow the code they guard.

## Fixed after the Codex review: the page, the preview and the controls

A review of the release candidate by Codex found these; its findings in the engine, the install-time compile and the server are in the section above.

- **Saved budgets kept.** The page before 0.2.0 stored its VRAM and RAM budgets without a preset. The new page took them for *Balanced* and recomputed them: a saved 3 / 4 GiB became 4 / 6 GiB at the first start. They are now *Custom* and keep their values. At start a *Custom* budget is only ever lowered, to the sliders' ends on a computer with less memory; it used to be replaced by *Balanced* as a whole, which could raise one of the two.
- **A preset's late answer.** *Fastest* and *Balanced* read the free memory (`/api/defaults`) before they apply. A slider moved while that answer was on its way was overwritten by it, and Generate used the preset's larger budget. A budget edit now drops the pending answer.
- **The plan after the warm-up.** A page opened while ConvRot warmed up kept the plan made then, which priced the graph's start or avoided ConvRot, until the next edit; Generate could run another profile than the one shown. The page plans again when the warm-up ends (and at its first event, in case it ended before).
- **The preview's state link.** `tools/ui_preview.py`'s `/preview/state?settings=JSON` wrote the settings into an inline script as JSON, which can hold `</script>`: a crafted link could run its own script in the preview's origin, which serves the image history. The settings are now a string literal with `<`, `>`, `&`, U+2028 and U+2029 escaped.
- **The preview's `--compiled`** still marked 0.2.0 candidate's per-token-count graphs as cached, keys the planner no longer reads, so it priced a cold compile. It now marks the dynamic graph (`blocks-dynamic`).
- **The controls' own checks.** PC6's snippet, `return self.compiles - before`, had come to occur twice in `compiled.py` (the warm-up returns the same), so the runner skipped it. Its snippet is unique again, and a CPU test now checks that every control's snippet occurs exactly once in its file, and that the README's count of controls is the list's (it said 153 of 176).
- **Claims scoped to their evidence.** The README's 2.5% median time error is the release matrix's, with static graphs, before the prompt fix. Since the fix the laptop's warm images took a median 18% longer than planned in runs that slowed down as they went, the VAST's a median 4% less (−10% to +1%) ([performance.md](performance.md#how-close-the-planned-time-comes)). The RAM claim now cites the sequences measured after the held-memory changes, and says that the earlier quality run started an image at 8.56 GiB against 8. The prompt fix's evidence says which logs keep `/workspace/` paths.
- **Tests and controls.** `tests/test_ui_page.py` checks the statements that keep each rule of the page (the tests have no JavaScript engine), the preview's escaping over HTTP and its `--compiled` price; `tests/test_negative_controls.py` checks the controls' snippets and count. Negative controls CX-U1–CX-U8 bring each back.

## Checked on the laptop after the Codex review

- The old `graphs.json` (no cache fields, no warm-up call) showed *Out of date* with Compile now. Compile now took 35.6 s and showed *Compiled*: the record the compile's subprocess wrote is read by the server on Windows. The first 1024² image after a restart and the warm-up took 18.0 s against 19.3 s planned, starting at a 1.14 GiB working set, below the laptop's `base_rss` of 2.2 GiB (so nothing counted as held), with a 5.6 GiB peak at a 6 GiB budget.
- `models compile` with nothing to do printed "done" and recorded the check's fraction of a second as the compile's time. It now says ConvRot is compiled already, and keeps the compile's time (control CX-L1).
- R2 and the four Windows controls R5 caught, and the restored suite passes on Windows.

## Fixed after external review 5: the plan

An external review of experimental 3128fe4 (Codex) found these in the planner, the command line's groups, the RAM-peak evidence and a negative control.

- **The runtime's staging before the first image.** `Machine.base_rss` includes the runtime's two pinned staging buffers. A process without a runtime (at start, or after the runtime was dropped for a task) has not allocated them yet, but the plan subtracted all of `base_rss` from its RSS. With the laptop's profile, a process at 5.60 GiB was admitted for a 512² exact image at 6 GiB (5,876 MiB planned), and the bf16 runtime's 690 MiB of staging alone would have taken it to 6.27 GiB. The planner is now given that RSS and reserves the staging of the weights each profile uses on top of it, so the peak is at least the RSS plus the staging. `memory.held_MiB` is what this adds above `base_rss`. That request is now refused, needing 6.6 GiB. A new process holding less than `base_rss` without the staging adds nothing, as before.
- **The command line's group size.** `group_size` planned without the RAM the process holds, and the group's own plan counted it. With four 1024² images, 5.70 GiB held and a 6 GiB budget, it chose a group of four that the plan then refused, and the command stopped. Both now plan with the same figures. A group refused when it starts, because the memory free changed since it was chosen, is chosen again among smaller groups. A single image refused still ends the command.
- **PG4 brings its bug back.** Its mutant made `cached_graphs` return the 0.2.0 candidate's integer keys, which the planner never looks up, so the plan stayed right and only the helper's test failed. The mutant now counts such a record as the dynamic graph in the cache, the bug a user would see. The test checks the price through the planner: a cold compile with that record (`compile_s` and the start), a cached one with this build's record.
- **The VRAM of the RAM-peak evidence.** At 4 GiB of VRAM, the 2048² exact image's VRAM figure (PyTorch's reserved peak) was 4.14 GiB on the VAST and 4.16 on the laptop. The exact decoder's overflow pool puts a cuDNN workspace that does not fit in VRAM in mapped host RAM, and PyTorch counts it as device memory. The evidence tool now records, beside that figure, the pool's mapped host peak and the device's own peak, sampled from the driver (NVML) every 2 ms, and checks the device peak against the budget. The VAST run again ([evidence](evidence/ram-peak/README.md#vram-the-device-against-the-allocator)): of the 4.14 GiB, 4.00 was host RAM, and the device peaked at 3.57 GiB, within the 4 GiB budget. Every image of both sequences stayed within its VRAM budget on the device. The laptop was not measured again, so its 4.16 GiB stays unresolved there.
- **Tests and controls.** `tests/test_held_ram.py` has the reviewer's two cases, the staging of each profile (the exact and the performance planner), every MiB of held RAM across the step from a group of four to none, with and without a runtime, and the command line's retry. `tests/test_codex_engine.py` and `tests/test_precompile.py` are updated. Negative controls X5-P1a–X5-P3 are new. PG4, S7 and CX-E2 follow the code they guard.

## Fixed after external review 5: the compile and the manager

A Codex review of experimental 3128fe4 found these in the install-time compile, its record and the model manager ([models.md](models.md#the-compile)).

- **Clearing the mark relabelled an old record.** A compile removes `validated` before its image. That write also replaced the record's GPU, cache directory and entries with the current process's, so a graph compiled for another directory passed for this cache until the new image wrote its own. A compile cancelled before its image left the planner pricing a cache hit and the warm-up using the old call. Now only the mark is removed.
- **A compile with no graph certified.** The check required no *further* graph during the token check. With `TORCH_COMPILE_DISABLE=1` the image ran eagerly, compiled nothing, and the compile was marked finished. An empty cache-entry list passed the disk check too. A finished compile now needs one graph from its image, none from its check, and the graph's files in the inductor's cache. The mark names those files, using the keys the AOTAutograd and FX graph caches log. A record with no cache entry serves no graph. Records marked by an earlier build of 0.2.0 do not name the files: they show *Out of date*, and Compile now marks them again (it loads the graph from the cache).
- **Two writers of `graphs.json`.** The server's GPU lock covers only its own process, and every writer used the same `graphs.json.tmp`. A `models compile` on the command line and an image in the server could overwrite each other's record. The compile now holds a lock file beside the record (`.graphs.lock`, the same file lock as `.zic-models.json`) from its first read to its mark. A second compile is refused (exit 4). An image's update waits up to 2 s, then leaves the record to the compile. Each writer has its own temporary file, and the mark is set only on the record that the compile's image wrote.
- **`models install pack:performance` after a GPU change.** On an installed pack the command line read the record to decide whether to compile. It has not initialised CUDA, so it could not see another GPU, and it skipped the compile. It now runs the compile's subprocess whenever ConvRot, Triton and the profile are there, and the subprocess answers "already" when there is nothing to do.
- **The server stopped, its compile still running.** Ctrl+C closed the HTTP server but not the model manager. A compile kept the GPU and wrote the shared cache after the server had exited, even while its replacement started. The manager now has a shutdown. It drops the queued tasks, cancels the running one, stops its process tree, and the server waits for the worker before it exits.
- **The compile in one install order only.** Only Triton's check ran the compile. Installing Triton before ConvRot, or measuring the computer last, left the compile to the first image, against the README's install-time promise. After an install that brings ConvRot, or a measure, the manager now queues the compile when its other needs are there and the record does not say compiled. The compile is queued once: Compile now meanwhile returns the same task.
- **A warm-up test of a state the server never reaches.** The queue test called `App._run` while the warm-up held the GPU lock. It now submits through `App.submit`, sees the job stay queued during the warm-up, and sees it run once afterwards.
- **A negative-control selector that selects nothing.** `tools/negative_controls.py --only` with an unmatched or empty selector printed "0/0 regressions caught" and exited 0. It now exits 2 before copying anything.
- **Tests and controls.** `tests/test_ext5_compile.py`, with `tests/test_precompile.py`, `tests/test_codex_engine.py` and `tests/test_warmup.py` updated: their records now name a graph file in their own inductor cache. Negative controls X5-C1 to X5-C14. CX-E4b now marks with the graph's files, so it still marks too early.

## Fixed after external review 5: the page

An external review of 3128fe4 by Codex found these in the web page; its other findings (the planner and held RAM, the compile record, the model manager, the server) are fixed apart.

- **Generate sent the previous budget after a preset.** A click on *Lightest* changed the preset's name at once, while its limits came with the next plans; Generate stayed enabled from the previous plan. Chosen at 5.5 / 14 GiB and Generate pressed at once, the request went out at 5.5 / 14. *Fastest* and *Balanced* had the same window while they read the free memory. Generate and Ctrl+Enter now send only the settings of the plan on screen (preset, size, mode and both budgets), and nothing while a preset is still setting its budget: from the click, the estimate says *Planning…* and Generate is disabled until the plan of the preset's final budget arrives (for *Lightest*, once its minimum moves neither limit). A change of size, mode or budget waits for its plan the same way; the prompt and the seed do not.
- **Setup mode lowered saved budgets for good.** Without the models or the measure, the server gives placeholder totals (6 GiB of VRAM, 16 GiB of RAM), only to draw the sliders. The page lowered a saved budget to them and saved it at once: a 0.1.0 budget of 10 / 24 GiB became 6 / 16, and stayed so after the measure. In setup mode the page now neither lowers nor saves a budget; it loads again when the engine starts, with the measured totals, and lowers and saves then, as before.
- **The VRAM refusal's fix asked for more than was free.** With 4.03 GiB free and more asked, the refusal offered "Use 4.1 GiB of VRAM", refused again. The page now tells a ceiling (what the GPU has, or has free now: below the budget asked) from a minimum (above it): a ceiling is rounded down to the slider's step, a minimum up, and no fix is offered when the ceiling is below what the size needs.
- **Two timing statements narrowed.** The README's 22.1 s first image after the install-time compile is labelled as a run from before the warm-up at start (now 18.0 s against 15.1 s). The VAST's −4% after the prompt fix is a median, with a range of −10% to +1%, not "within 4%".
- **Tests and controls.** `tests/test_ui_page.py` now also runs the page's script in Node (`tests/page_harness.js`: a small fake DOM and a fake server whose answers are held and released): *Lightest* and *Fastest* answered late, the button and Ctrl+Enter tried at every step; the fix's rounding; a saved budget in setup mode and once measured. Without Node these are skipped, and the text checks of the same rules still run. Negative controls X5-U1–X5-U6 bring each fix back.

## Checked on the laptop after external review 5

- **The record's lock.** `models compile` from a terminal while the server's Compile now ran was refused with "another z-image-consumer is compiling" after its 10 s wait for the lock.
- **Ctrl+C during Compile now.** The server said "stopping the models' task" and exited in 1.7 s, with nothing left of its process tree (the compile and its workers). The interrupted compile left the record *missing*, not *Compiled*. A full compile then took 33 s, and a second one said there was nothing to do.
- **Tests.** `StopTheManager` (`taskkill`), and the negative controls X5 and CX-E4 (30/30), pass on Windows.
- **A test that read the RSS of its own process.** Since review 5 the planner counts the process's RSS when there is no runtime yet. `LeastAtEverySize` planned with whatever the suite's earlier tests had left in the test process: on Windows, after the GPU tests, its minimum VRAM no longer fit at 8 GiB of RAM. It now plans with a 1 GiB process, as a server starts.

## Fixed after external review 6: the plan

An external review of experimental f51aaa5 (Codex) found that a runtime could still be built over the RAM budget when it replaced another one, and that the VRAM evidence tool could read another GPU than the engine's. This time the rule is enforced at one point rather than for the case found.

- **One admission gate before every runtime.** The rule: no runtime, weights or staging buffer is allocated unless a RAM and VRAM check against the state measured at that moment passes. `Engine._build` is now the only way to a runtime. The planner chooses with the runtime there. When the plan keeps it, nothing is allocated between that plan and the build. When the plan switches weights, the old runtime is closed first, and the image is planned again from the RSS and the VRAM measured without it: what the closed runtime left counts. A plan that no longer fits takes a smaller RAM cache or other weights, or the image is refused before anything is allocated. Every image passes there: one image, a group, the retry without ConvRot, the command line, the server and the install-time compile. `_runtime_for` no longer closes a runtime itself: given a plan for other weights while one is loaded, it refuses.
- **The case found.** With the laptop's profile, a ConvRot/FP8 runtime (354.77 MiB of staging) at 5.69 GiB, and 512² exact at 6 GiB: the plan made with that runtime there admitted it with 5,874 MiB, the runtime was closed after that plan, and the exact runtime was built with no check. Its 690.13 MiB of staging alone would have taken the process to 6.02 GiB. It is now refused by the first plan, before anything is closed: "needs at least 7.0 GiB", and the reason says that the process holds 4,601 MiB more than its start, its runtime and its caches.
- **What the process holds is counted from its own start.** `Machine.base_rss` is the calibration's peak: a fresh process with its CUDA context, plus all that its runtime and its image add. The RSS was compared with that peak, with a runtime and (since external review 5, staging aside) without one, so up to its distance from the quiet process less the staging, about 0.67 GiB on the laptop, was not seen: ConvRot's graph after the warm-up (410 MiB on the VAST), what a closed runtime left. The engine now measures its own start (`start_rss`, with its CUDA context, before any runtime and the warm-up) and what each runtime it builds holds besides its cache (`runtime_rss`, at most what `base_rss` gives a runtime). One rule, with a runtime and without one: what the RSS holds above the start, the runtime's own RAM, its RAM cache and its prompts is added to `base_rss`, and the plan says what it is (`memory.held_from`), a refusal too. Without a runtime the peak is still at least the RSS plus the new runtime's staging, which `base_rss` less the start includes. The planner's own `cold_rss` rule is gone.
- **The warm-up at start is checked too.** It loads ConvRot's graph and calls it once on zero inputs: on the VAST it took 742 MiB of VRAM and kept 410 MiB of RAM, with no check. No image asked for it, so it has no budget of its own: it now runs only when the VRAM free for the process holds its inputs, the activations and the compiled reserve for its tokens, and the RAM available holds 512 MiB and the margin. Otherwise it is skipped, and the first image loads the graph within its own plan. What the warm-up keeps is in the RSS that the next image's plan measures.
- **The machine's RAM too.** The VRAM budget was checked against what the GPU has free, the RAM budget only against the process. A budget above what the process can have now (its RSS and the RAM the machine has available, less the margin) is now planned at that: a smaller RAM cache. When even that does not fit, the image is refused, and the refusal gives both figures.
- **Nothing half built is kept.** A build that fails after the runtime was made closes it, rather than leaving it for the next image outside any plan. The compressed weights' decoder, which compiles and checks itself on the GPU the first time a plan offers those weights, is checked when the engine starts, not in a page's plan beside a running image.
- **A rebuild after a switch is priced as one.** The plan made after the old runtime is closed prices the new runtime as a rebuild with other weights (`Machine.rebuild_s`), as the plan before it did, not as a first build.
- **The VRAM evidence tool reads the engine's GPU.** `held_check.py` opened NVML's first GPU, whatever `CUDA_VISIBLE_DEVICES` chose. It now reads every GPU's used memory before the process makes its CUDA context, then matches PyTorch's device to its NVML device by UUID and checks their PCI bus ids. When they do not match, or a sample fails, the line has no device figure and no `within_vram` (null) instead of a verdict about another GPU. The other programs' use is read once, before the process's context; when the GPU's use outside the process's allocator falls below the run's first reading, another program gave memory back that the figure would credit to the engine, and that line has no verdict either. It also runs on Windows now. The VAST's 2048² exact image at 4 GiB, run again with the matched GPU: device peak 3.57 GiB, as before ([evidence](evidence/ram-peak/README.md#vram-the-device-against-the-allocator)).
- **Tests and controls.** `tests/test_held_ram.py` runs every path to a runtime through the gate, for one image and for a group of two: a first build, ConvRot/FP8 and ConvRot/bf16 to exact, an FP8 text encoder to bf16, DF11 refused here and replaced by bf16, the same weights kept. Each swap has a row where the closed runtime leaves 0.3 GiB: the plan made with it there admits the image, and the gate refuses it. Also the reviewer's figures, the retry without ConvRot (admitted again from the RSS after the failure, and refused when what the failed runtime left no longer fits), the start and the runtime measured, one rule with and without a runtime, the command line, the machine's RAM below the budget, VRAM taken by another program (also between the two plans), a failed build, the warm-up's VRAM and RAM checks and a recorded call without inputs, the decoder's check at start, and the evidence tool's GPU on a two-GPU host and its baseline. Negative controls X6-E1 to X6-E19 bring each back. WU12, RP7, RP8, CX-E2, CX-E3, X5-P1a and X5-P2 follow the code they guard; X5-P1b and X5-P1c went with the code they mutated.

## Known limits

- **ConvRot and the step cache: one image at a time.** A group in the performance mode uses FP8, the exact weights and the tiled decode. With only the performance pack installed, a group runs one image at a time.
- **Triton**:
  - It stays outside `pyproject.toml` and `uv.lock`: use `uv sync --inexact`, which keeps it. A plain `uv sync` removes it, and the page then offers to install it again.
  - A Triton installed from the page is used after a server restart. The page says so.
- **ConvRot's pixels depend on its compile.** Two cold compiles of the same code and weights gave two different images of hanfu-1024-s42 (`7bcd2fc2…` and `be127e1e…`). Inductor likely chooses some kernels by timing them. One compile cache always gives the same pixels, in every process. The performance mode does not promise bits ([release-fixes](evidence/release-fixes/README.md)).
- **Compile times.** The first ConvRot image of a process loads its graph from the disk, about 3 s on the laptop, once the install-time compile has run. Without it (skipped, failed, or out of date after an upgrade), that image compiles, about 10 s more. The process's start cost (2.5 s) is a default, not yet measured by `tools/calibrate.py`.
- **The compile's record checks the cache's entries, not their contents.** A cache cleaned in part (the generated code or the Triton kernels removed, the FX graph entry kept) still counts as compiled: inductor rebuilds what is missing at the first image, which then takes longer than its plan. The GPU is compared only where CUDA is initialised: in the server once its engine is built, and in the compile's subprocess ([performance.md](performance.md#the-first-image-pays-the-compile)).
- **The decode's time on a 6 GB card.** The measure fits the full-frame decode on the sizes that fit 60% of the free VRAM: on the laptop, 512² and 768² only. In the re-review's GPU check the exact decode of 1024² took 2.2 s against 0.84 s planned; the totals stayed below the plan ([evidence](evidence/rereview-fixes/README.md#two-1024-images-the-plan-against-the-measure)).
- **The planned time on the laptop.** In the long runs after the prompt fix, warm images took a median 18% longer than planned, up to 53% for a 1536² image that waited for the disk: a slowdown over each run that the profile does not see ([performance.md](performance.md#how-close-the-planned-time-comes)). Short runs and the first image after a start come within a few percent; on the VAST warm images took a median 4% less than planned (−10% to +1%). The slowdown is in the GPU's steps, not the disk, and a new process does not reset it, in old and new code alike. It fits lower GPU clocks on a hot laptop (73 °C), with a calibration measured in a short burst on a cool GPU, but the clocks were not logged. It will be investigated after 0.2.0, with the clocks, the temperature and the power logged over a long run of varied prompts.
- **Where the performance profiles were measured.** They were measured on the laptop only. The VAST was not rerun with ConvRot and the step cache. The FP8 fallback without Triton ran on the laptop in r4 (one image, 31.3 s at 4.0 / 6 GiB), not in the release-perf matrix.
- **The model manager's layout.** The manager installs into the default layout only: `models/Z-Image-Turbo` and its `-fp8`, `-lossless` and `-convrot` siblings. With other directories, `serve` turns its installs off.
- **Our own Hugging Face repository** for the converted files does not exist yet. FP8, DF11 and the bf16 cast are made locally, and ConvRot is Comfy-Org's file pinned by its SHA-256.
- **Removing components.** The manager deletes nothing installed: a component is removed by hand.

## Upgrading from 0.1.0

1. `git pull`, then `uv sync --inexact`. Running `install.bat` again does the same.
2. **Weights.** The weights that 0.1.0's `tools/fetch_weights.py` and `tools/convert_fp8.py` made are recognized as installed: nothing is downloaded again. Their files are checked against their markers and pinned digests when you click Verify.
3. **Machine profile.** 0.1.0's `profile.json` still works. Its new fields (the ConvRot block ratio and the compile times) take defaults. For ConvRot's measured times, install Triton from the Models panel: the panel measures them after its check. Or run `tools/calibrate.py ... --convrot-only`.
4. **Performance mode.** For ConvRot, download it from the Models panel (6.2 GB), install Triton there (which also compiles ConvRot for this GPU, about a minute), and restart the server. Without it, the performance mode plans FP8 (if converted) or the exact weights, with the step cache and the tiled decode.
5. **Command line.** New options:
   - `--group`;
   - `--lossless-dir` and `--no-lossless`;
   - `--convrot-dir`;
   - `models list|install|verify`;
   - `check --no-disk`.

   The defaults find the models in the manager's layout.
