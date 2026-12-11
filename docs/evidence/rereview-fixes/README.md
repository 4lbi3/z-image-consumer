# External re-review of 0.2.0: the measure, the Least preset, a retry's figures, and the first start with the performance pack alone

These checks ran on 2026-12-07 on the laptop: an RTX 3060 Laptop 6 GB with Windows 11. They used the main checkout's `.venv`, with torch 2.15.0+cu132 and triton-windows 3.9.0.post30. They cover findings 5 and 6 of the external re-review, its P3 notes on the Least preset, a retry's figures and the negative controls, and the GPU check it found still uncovered: the first start with the performance pack alone. Findings 1–4 (the model manager) are fixed on another branch.

The code is this branch, `claude/rr-runtime-432e41`, from `85d144a`. Each fix has a test in [tests/test_runtime_rereview.py](../../../tests/test_runtime_rereview.py) that fails on `85d144a` ([tests-before.txt](tests-before.txt)) and passes after its commit.

**Paths and names.** No log shows a path: `SCRATCH` stands for the scratch directory, `REPO` for this checkout, `MAIN` for the main checkout, `PYTHON` for the interpreter's directory and `user` for the Windows user name. The machine profiles are not published, because their `name` is the host name.

## The fixes and their tests

| Item | Fix (commit) | Test on the CPU, failing on `85d144a` |
|---|---|---|
| 5 · A ConvRot probe that fails | Measure writes the profile anyway: the other measures kept, ConvRot's defaults, the error printed and kept in `measured.convrot_error`. `--convrot-only` leaves the profile as it was (`5f875bc`) | `ConvRotProbeFails`: an error injected in the probe; the profile is saved with ConvRot's defaults, and `server.start_app` builds the engine from it (out of setup mode) |
| 6 · `calibrate.py SNAPSHOT PROFILE` with DF11 only | Without `--disk-dir`, the disk is read on the installed transformer (bf16, else FP8, ConvRot, DF11), named in `measured.disk_weights`; with none, it stops before measuring (`1eaee93`) | `DiskOfDf11`: a real DF11 conversion of a small transformer, the bf16 shards removed, the GPU measures stubbed; the disk is read for real on the DF11 files |
| P3 · Least | The minimum VRAM and RAM are published unrounded; the page rounds them up to the slider's step (`77f0bdc`) | `LeastAtEverySize`: ConvRot alone, laptop profile, through `/api/plan` on a real HTTP server, the preset applied in sequence at 1008², 1312², 1648² (failing before) and 1024² |
| P3 · A retry's figures | The whole request: the time since the first start, the largest peaks of both attempts; the attempt that made the image in `last_attempt`, the failed one in `failed_attempt` (`1e85c5b`, [performance.md](../../performance.md#triton-and-without-it)) | `RetryMetrics`: the failed attempt's own figures read in `_generate`'s failure path; the merged result; an image made at once unchanged |
| P3 · Negative controls | M2, C6 and C12 match the source again; C6 runs `test_lossless_quarantine`, whose complete-original case guards it (`40a79f3`) | All 117 fragments match exactly once; the three are caught ([negative-controls.txt](negative-controls.txt)) |
| Found here · ConvRot's error | The refusal and the page said only dynamo's first line, `BackendCompilerFailed: backend='backend' raised:`. They now say the wrapped error (`131e4c0`) | `ConvRotErrorLine` |

[negative-controls.txt](negative-controls.txt) also puts each fix back in a copy of the tree, one at a time: its tests fail every time (8/8). These ad hoc controls are not added to `tools/negative_controls.py`, which another branch extends.

## The first start with the performance pack alone

[gpu_check.py](gpu_check.py) drives the real server on HTTP, as the page does, from an empty models directory and no profile. The scratch directory held the models, the profile, the compile cache and the images; it was deleted afterwards. The main checkout's `models/` and `profile.json` were not read or written.

### Setup through the model manager ([first-start.jsonl](first-start.jsonl))

| Step | Result |
|---|---|
| Start | setup mode; both modes off; a plan is refused with "the models are not installed yet, or this computer is not measured"; the performance pack is `base`, `transformer-convrot`, `text-encoder-bf16` |
| Install `pack:performance` | 14.43 GB downloaded, Comfy-Org's ConvRot imported, in 234 s. Available: base 0.18 GB, text encoder bf16 8.05 GB, ConvRot 6.30 GB |
| Triton | already installed at the pin; the check passed in 11 s |
| Measure | 128 s, the quick measure (no bf16 transformer), the disk read on ConvRot's files; ConvRot's block measured: 10.4 s per cold compile, 0.61 s from the cache on disk; CUDA context 1013 MiB |
| Engine | built 6 s after the measure: out of setup mode, performance mode on, ConvRot available, exact mode off |

### Two 1024² images, the plan against the measure

Performance mode, hanfu prompt, VRAM 5.5 GiB and RAM 8 GiB. The planner chose ConvRot, the bf16 text encoder, the exact decode and step 7 reused.

| | First image (seed 42), cold compile | Second image (seed 7) |
|---|---|---|
| Planned total | 49.6 s | 14.05 s |
| Measured total | **42.69 s** (−14%) | **12.86 s** (−8%) |
| Runtime build | 3.0 s planned, 0.78 s measured | none |
| Text encoder | 5.61 s planned, 5.25 s | the same prompt, cached: 0 planned, 1.06 s measured |
| Transformer (compile included) | 23.36 + 1.88 + 12.65 = 37.9 s planned, 34.22 s measured | 1.87 + 10.94 = 12.8 s planned, 9.47 s |
| Decode | 0.84 s planned, 2.23 s measured | 0.84 s planned, 2.16 s |
| VRAM | 5.12 GiB planned for the process; 3.49 GiB reserved by PyTorch plus the 0.99 GiB context: 4.48 GiB | the same |
| RAM | 7.64 GiB planned, RSS peak 7.45 GiB | the same |

Both images fit the budgets, and both totals are below the plan. Two parts are off. The exact decode of 1024² takes 2.2 s against 0.84 s planned: this measure fitted the decode time on 512² and 768² only, the sizes whose full-frame decode fits 60% of the free VRAM. In the second image the prompt is the first one's, cached, and the plan counts no encoding; the 1.06 s measured from the encode phase's start to the first step were not looked into. The pixels of seed 42 differed from those of an earlier fresh start of the same check, as [performance.md](../../performance.md#the-first-image-pays-the-compile) says of two cold compiles.

### ConvRot's compile failing, no other transformer ([convrot-fails.jsonl](convrot-fails.jsonl))

The same server and directory, started with inductor's `compile_fx` failing (`gpu_check.py serve --inject`). The engine plans ConvRot; the image fails in its first compile and is refused, not retried:

> ConvRot failed in this process (BackendCompilerFailed: RuntimeError: inductor: ConvRot's block failed to compile (injected)), and the performance mode has no other transformer: install another transformer in Models (bf16, DF11 or FP8), or restart the server to try ConvRot again

The next plan gives the same reason, the performance mode is off, and the Models panel says "ConvRot failed" on the pack's card, "Downloaded, but ConvRot failed in this process and no other transformer is installed. Install another transformer (below), or restart the server to try ConvRot again.", and the error in the Triton row ([page-text.json](page-text.json)).

Before `131e4c0` the same check gave "ConvRot failed in this process (BackendCompilerFailed: backend='backend' raised:)": dynamo's first line, without the cause ([convrot-fails-before-fix.jsonl](convrot-fails-before-fix.jsonl)).

### Findings 5 and 6 on the GPU ([measure-by-hand.jsonl](measure-by-hand.jsonl))

`tools/calibrate.py SNAPSHOT PROFILE` by hand on the same directory, without `--disk-dir`, with ConvRot's compile failing:
- it falls back to the quick measure (no bf16 transformer);
- it reads the disk on ConvRot's files (`disk_weights: convrot`, 2.17 GB/s);
- ConvRot's probe fails and is reported; the measure goes on;
- exit 0, the profile written with ConvRot's defaults (`convrot_block_a` 0, `compile_s` 12) and `convrot_error`.

The measure from the manager read the same files at 1.29 GB/s, right after the 14 GB download and import; the measure by hand, a few minutes later, at 2.17 GB/s.

## The unit suite

`.venv/Scripts/python.exe -m unittest discover -s tests` on `131e4c0`, the last code commit: **433 tests, OK**, 5 skipped, 251 s ([unittest.txt](unittest.txt)). It ran after the GPU check, with the GPU to itself.
