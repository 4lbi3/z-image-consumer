# A new prompt never compiles: ConvRot's one graph, compiled at install time

December 8, 2026. 0.2.0's ConvRot compiled one graph per token count (`dynamic=False`), so on the laptop every new caption-length bucket (32 tokens) cost 8–10 s more. Since this fix:
- the compiled blocks' token dimension is dynamic: one graph serves every size and prompt;
- the model manager compiles that graph at install time ([docs/models.md](../../models.md#the-compile)).

The write-up is in [docs/performance.md](../../performance.md#before-the-prompt-fix-one-graph-per-token-count).

**Machines:**
- **The VAST:** RTX 3060 12 GB, Linux. The allocator was capped at 6 GiB (`VRAM_CAP_GIB=6`), with triton 3.9.0.
- **The laptop:** RTX 3060 Laptop 6 GB, Windows 11, with triton-windows 3.9.0.post30.

Both ran torch 2.15.0+cu132, with the planner's budgets (VRAM / RAM GiB) as given.

**Tools:**
- [tools/prompt_graphs_check.py](../../../tools/prompt_graphs_check.py) makes images through the engine on a worker thread (`--thread`, as the server does) and records one JSON line per image. Its prompts are made of the corpus's words, and only their token counts are written.
- `python -m zimage_consumer.precompile` is the install-time compile.
- [tools/release_perf_check.py](../../../tools/release_perf_check.py) `quality` measures the 8 items against exact.
- `TORCH_LOGS=recompiles,graph_breaks` was set for every run.

**Counting compiles.** `inductor_compiles` is the graphs inductor compiled or loaded during the image. `dynamo_graphs` is dynamo's count, and it agrees in every run. The tool's `dynamo_recompiles` stays 0: PyTorch 2.15 does not fill that counter, so it is not evidence.

## The report, diagnosed with the old code

The laptop ran the old code (`346c6a1`) on the first 16 prompts of the user's report, at 1024² and 4 / 6 GiB ([laptop/old-report.jsonl](laptop/old-report.jsonl)). Its inductor cache was empty at the start.

- **Only one guard failed: the token count.** Dynamo logged 4 recompiles, each `tensor 'x' size mismatch at index 1` ([laptop/old-report-recompiles.txt](laptop/old-report-recompiles.txt)). There was no graph break and no other guard.
- **The first image of the process compiled two graphs.** They are the noise refiners' (4096 image tokens) and the layers' (4160 tokens) graphs: 22.2 s of compile, 43.6 s for the image.
- **Each later new bucket compiled one graph, 9.8–9.9 s.** The 32-, 96- and 288-token buckets took 25.4–26.7 s per image, against 15.4–15.8 s warm.

The report's outliers are consistent with this:
- 42.3 s (denoise 38.1 s) matches a process's first ConvRot image, with two cold graphs (here 43.6 s, denoise 36.8 s);
- 23.8 s matches a new bucket's one graph.

Warm images without any compile still varied, from 15.4 to 18.1 s, and the slow ones read the disk more slowly: 13.2–13.7 s against 8.2 s for the same 18.6 GB. At 4 / 6 GiB the streamed blocks come from the disk at every step, so the operating system's file cache sets that pace. The fix does not change it.

## The VAST

| Run | Images | Compiles | First image | Warm 1024² | Other sizes |
|---|---:|---:|---|---|---|
| Static, 0.2.0 before the fix, 4 / 6 ([baseline](vast/baseline.jsonl)) | 36 | 12 | 27.6 s (2 graphs) | 10.7–12.9 s; each new bucket 16.2–17.3 s (10 of them) | — |
| Dynamic, empty cache, 4 / 6 ([dynamic-cold](vast/dynamic-cold.jsonl)) | 40 | 1 | 24.0 s (1 graph) | 12.4–13.5 s, every bucket from 32 to 512 tokens | 512²: 6.4–6.6 s; 1344×768: 12.8–14.0 s |
| Dynamic, a new process, cache on disk, 4 / 6 ([dynamic-restart](vast/dynamic-restart.jsonl)) | 5 | 1 loaded | 1344×768 with 512 tokens: 20.7 s, 1.6 s of it loading the graph | 12.4–12.5 s | 512²: 6.8 s |
| The same at 5.5 / 8 | 6 | 1 loaded | 21.3 s, 1.9 s loading | 12.0–13.0 s | 1344×768: 12.3 s; 512²: 6.1 s |
| The install-time compile, empty cache ([precompile.log](vast/precompile.log)) | 1 | 1 | 28.2 s for the whole command, peak RSS 5.85 GB | — | 28 token counts checked, 0 graphs compiled |
| A new process after it, 4 / 6 ([after-precompile](vast/after-precompile.jsonl)) | 11 | 1 loaded | 19.2 s, 1.6 s loading | 12.3–13.4 s, 7 prompts from 17 to 499 tokens | 768²: 9.0 s; 720×1280: 11.9 s; 1184×896: 13.6 s |

- **Planner.** In every run, an image compiled (or loaded) a graph exactly when its plan said so: no phantom compile and no unpredicted one.
- **Memory.** The peaks stayed within the budgets: VRAM at most 3.40 of 4 GiB and 4.83 of 5.5 GiB; RSS at most 5.71 of 6 GiB and 7.50 of 8 GiB.
- **The block.** At the same token count, the dynamic graph is 1.0–1.5% slower than a static one: 36.1 against 35.6 ms at 4096 tokens ([probe-dynamic.log](vast/probe-dynamic.log), [probe-static.log](vast/probe-static.log)). Its compile takes 9.0 s, a static graph's 7.7 s.
- **Pixels.**
  - Repeating a prompt in a process gave the same pixels, static or dynamic.
  - The static and the dynamic runs compiled different graphs. 28 of their 36 common prompts still gave identical pixels. 8 did not, all with captions of 160 to 512 tokens; two others that long (288 and 480 tokens) did. Two cold compiles may differ in bits ([performance.md](../../performance.md#the-first-image-pays-the-compile)).

## The laptop

### The compile at install time

`python -m zimage_consumer.precompile` ran from an empty `models/.zic-compile` (the user's cache was moved aside, and restored after) ([laptop/precompile.jsonl](laptop/precompile.jsonl)):
- **Time:** 46.8 s for the whole command; its own estimate, from the plan of its image, was 45.9 s. That includes loading the engine, one 512² image (30.7 s, of which 16.8 s in the compiled call that compiled), and the check (1.9 s).
- **The check:** the 28 token counts of the 11 preset sizes and the custom extremes compiled no graph.
- **The console:** its output held no Triton or inductor warning. The old code printed "Not enough SMs to use max_autotune_gemm mode" once per process.

### Then the images, in new processes

| Run | Images | Compiles | First image | Warm |
|---|---:|---:|---|---|
| After the compile, 4 / 6 ([after-precompile](laptop/after-precompile.jsonl)) | 16 | 1 loaded | 1024²: 22.1 s (planned 25.7), 2.9 s of it loading the graph | 1024², 11 prompts from 17 to 499 tokens: 15.1–19.3 s; 768²: 12.8 s; 720×1280: 17.2 s; 1184×896: 20.3 s; 1536²: 54.3 s (planned 35.4 s: 37 s of it waiting for the disk) |
| Again, same sequence, 4 / 6 ([restart-4-6](laptop/restart-4-6.jsonl)) | 6 | 1 loaded | 22.3 s, 3.0 s loading | 15.5–18.2 s; **the same pixels as the run before, 6 of 6** |
| Again, first image of another size, 5.5 / 8 ([restart-5.5-8](laptop/restart-5.5-8.jsonl)) | 6 | 1 loaded | 1184×896: 26.9 s, 3.7 s loading | 1024²: 17.8–19.8 s; 720×1280: 17.2 s; 768²: 12.0 s |

- **Compiles.** No image after the first compiled or loaded anything, at any size or prompt length.
- **Memory.** Every peak was within its budget: VRAM at most 3.55 of 4 GiB and 4.71 of 5.5 GiB; RSS at most 5.68 of 6 GiB and 7.60 of 8 GiB.

### Old against new, same prompts, same laptop, one after the other

The warm medians below are slower than the 14.6–15.3 s measured on this laptop earlier the same day with the same packs (FP8 text encoder, ConvRot, step cache). [Where the time goes](#where-the-time-goes) shows why: the early images of each run match it, and the later ones slow down in old and new code alike. The question here is whether the fix changes the time. Three runs of the same 10 prompts in the 32-, 64- and 96-token buckets, alternating old and new code, each with its own inductor cache ([ab-old-1](laptop/ab-old-1.jsonl), [ab-new](laptop/ab-new.jsonl), [ab-old-2](laptop/ab-old-2.jsonl)):

| Run | Median of the warm images | Median denoise | Compiles after the first image |
|---|---:|---:|---|
| Old (static) | 18.41 s | 13.49 s | 2 (graphs loaded from the disk, 0.5–0.6 s each) |
| New (dynamic) | 18.61 s | 13.77 s | 0 |
| Old (static) again | 18.49 s | 13.72 s | 2 |

The new code is 0.6–1.1% slower warm, within 5%, as the block probe predicted. The same prompt in the same bucket gave the same pixels in old and new for 4 of the 10 prompts.

### Where the time goes

All at 1024², 4 / 6 GiB, from the `phases_s`, `steps_s` and `io` fields of the files above.

**Short and long prompts, early in a run.** These are the first warm images of the run after the compile.

| Prompt | Total | Encode | Denoise | Decode | Steps 2–6, mean |
|---|---:|---:|---:|---:|---:|
| 17 tokens (32 padded) | 15.06 s | 1.86 | 10.97 | 1.11 | 1.59 s |
| 499 tokens (512) | 16.52 s | 1.83 | 12.36 | 1.16 | 1.81 s |
| 300 tokens (320) | 16.28 s | 1.83 | 12.03 | 1.17 | 1.75 s |

- **A short prompt takes ~15 s, as before.** The restart run gave 15.52 s for it. The old code took 15.4–15.8 s for its early short prompts (old-report images 1, 2 and 8–10).
- **A 512-token caption costs ~1.4 s more in denoise.** The layers see 4608 tokens instead of 4128.

**Later in each run, every image slows down, whatever its prompt.**
- The mean of steps 2–6 grows from ~1.6 s to ~2.0 s, and the stream's wait from ~8.8 s to ~10.9 s.
- The disk time per image stays ~8 s.
- The old code does the same in the same session: old-report images 5–6 and 12–15 took 17.1–18.1 s, and the A/B runs sit at 18.0–19.1 s for old and new alike.

So the 18.6 s median is neither the prompts' length nor the fix. It is a slowdown of the whole run that this report did not isolate. It fits lower GPU clocks (the GPU was at 73 °C), but clocks were not logged.

**The first image after a restart: 22.06 s against 15.06 s.**

| Phase | First image | A warm one | Extra |
|---|---:|---:|---:|
| Building the runtime (`load`) | 0.75 | 0 | 0.75 |
| Encode | 2.30 | 1.86 | 0.44 |
| Denoise step 1 | 7.06 | 1.31 | 5.75, of which 2.88 loading the compiled graph |
| Denoise steps 2–8 | 9.28 | 9.66 | — |
| Decode | 1.25 | 1.11 | 0.14 |

- **Step 1's other ~2.9 s** are the first launch of the loaded kernels and of CUDA's libraries in the process.
- **This is not new.** The old code, with its graphs on the disk, paid the same: 23.45 s and 23.78 s for its first images, against 23.98 s for the new code (the A/B runs).
- **What could take it off the first image.** Running the compiled graph once in the background when the server starts, with inputs of the same shapes and types, would move the graph load and the kernels' first launch (~5.8 s) there. It would make the first image ~16 s. It is not part of this change, because those inputs must match every guard of the real call: a mismatch would compile in the background instead.

### Quality

The 8 items of the proxy, through the engine at 5.5 / 8 GiB, against the exact references, old and new code under the same conditions ([quality](laptop/quality.jsonl), [quality-old](laptop/quality-old.jsonl)):

| | PSNR | SSIM |
|---|---:|---:|
| New (dynamic) | 24.21 dB | 0.879 |
| Old (static) | 23.79 dB | 0.876 |

Item by item, the two are within 1.8 dB of each other (hanfu-1024-s1234: 22.05 against 20.28), the noise between two compiles. Both chose the FP8 text encoder on this laptop. The documented 25.50 dB / 0.904 is ConvRot with skip 7 and the bf16 text encoder, so it is not comparable.

Not from this change: cat-1024-s7's RSS peaked at 8.56 GiB with an 8 GiB budget, and at 8.70 GiB with the old code.

## No personal data

- The JSON files hold token counts, sizes, times, memory peaks and pixel digests: no prompt, no path, no host name, no GPU UUID.
- The VAST's three logs (`vast/*.log`) keep the absolute paths PyTorch and the tools printed, under `/workspace/` (the rented machine's checkouts, its virtual environment and its `bin`): no user name and no home directory, nothing that names a person or a computer.
- The recompile log's file path was shortened to `zimage_consumer/compiled.py`.
- The laptop's `profile.json` is not copied.
