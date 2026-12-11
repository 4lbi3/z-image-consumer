# Acceptance of the 0.1.0 review fixes

The review of 0.1.0 (commit `da8c225`) asked for an acceptance protocol on the final code:
CPU tests with negative controls, the laptop from a fresh clone, the VAST matrices, and the
provenance of every result. This is the record.

Personal data was taken out of the published files: the laptop's host name (the `name` of
its profile, now `laptop`), the Windows user name in a directory listing (now `user`), and
the GPUs' UUIDs (now `GPU-(UUID withheld)`). Nothing else in them was changed.

## CPU tests and negative controls

- `uv run python -m unittest discover -s tests`: on `ffd11ee`, 95 tests, all pass (Linux, and
  Windows in the working copy). The laptop's clone of `ca5dcd0` ran the 92 tests of that
  commit, 2 skipped ([unittest.txt](laptop/unittest.txt)).
- `uv run python tools/negative_controls.py`: each of 35 regressions is put back alone in a
  copy of the tree (the code before the fix, or its essence), and the tests that guard it
  must fail; all 35 are caught, and the restored copy passes. The first run of this tool
  found 6 regressions the tests missed; tests were added until each was caught. With the
  weights and the laptop's profile present: without them one test was skipped and its
  regression went unnoticed (the second review found it; see below).

The second review (on `de61e84`) and what was done about it are at the end of this page.

## Laptop: RTX 3060 Laptop 6 GB, Windows 11

Fresh clone of `ca5dcd0` in another directory, its own `uv sync`, its own download.
Environment: driver 595.79, torch 2.15.0+cu132 (CUDA 13.2, cuDNN 9.26), diffusers 0.43.0,
transformers 5.26.0, one GPU throughout (its UUID is withheld)
([provenance.txt](laptop/provenance.txt)). The oracle is the original pipeline run on the same
laptop with diffusers' offload to disk (`runs/oracle-laptop`, [docs/references.md](../../references.md)).

| Check | Result |
|---|---|
| `uv sync`, `python -m zimage_consumer check` | pass: sm_86, kernels in the build, 113 GB free |
| Download interrupted after the first converted shard, then run again | pass: the done shard was re-checked (size, SHA-256) and skipped; the rest fetched; staging removed |
| Converted weights against the existing snapshot | every file has the same SHA-256. The script's digest comparison reported a difference: the older record lacks `converted_sha256` for the rewritten transformer index, whose bytes are identical (`636853b5…`) |
| `calibrate.py` | pass |
| CLI, cold, hanfu 1024² seed 42 at 5.8 / 9 GiB | pixels `1f2f553f…`, the oracle's; **52.2 s from the command to the PNG**, 34.2 s of it generation |
| hanfu-1024-s42, new process, against the oracle | pass: 109/109 tensors, RGB, PNG |
| the same, warm (prompt cache on disk) | pass: the text encoder skipped (`prompt_cache: disk`), 74/74 tensors, RGB, PNG |
| 2048² exact at 5.8 / 9 GiB | pass: equal to the earlier laptop run of the consumer (the original cannot run 2048² on the laptop; its decoder was checked from fixed latents) |
| 2048² with 2.0 GiB of VRAM; with 2 GiB of RAM | refused, exit 1, with the minimum (3.8 GiB VRAM; 6.5 GiB RAM); nothing written |
| A transformer block raises in the middle of step 1, then two images | the runtime is dropped; both images have the oracle's pixels ([recovery.json](laptop/recovery.json)) |
| The first PNG cannot be written (no space), then two jobs | the job fails, no partial file, the next two are done with the oracle's pixels |
| Another process holds 1 GiB of VRAM | **failed on `ca5dcd0`**: CUDA on Windows does not see other processes, so the default budget ignored them ([shared-gpu.json](laptop/shared-gpu.json)). Fixed in `9873e58` (the driver's count, by GPU UUID); rerun: 1.3 GiB seen, default 4.5 GiB, the runtime's allocator cap equal to the plan's (3210 MiB), the oracle's pixels; at the announced minimum (2.3 GiB) the oracle's pixels again; 0.2 GiB less and more than is free are refused ([shared-gpu-fixed.json](laptop/shared-gpu-fixed.json)) |
| Web UI (`ffd11ee`) | the "All free" preset reads the budgets again; hanfu 1024² seed 42: the oracle's pixels, 37.9 s (39 s planned); a PNG with markup in its prompt shows it as text; a PNG with markup in a typed field shows no metadata; seed 9223372036854775807 shown and sent exactly, 2^63 refused |
| CPU tests in the clone | pass |

Two script errors in the first run, not of the program: the prompt was read through a
Windows console encoding and came out empty, so the CLI and refusal steps ran without a
prompt; they were run again with the prompt ([acceptance-run.txt](laptop/acceptance-run.txt)
is the first run, the reruns are in the table). After the induced error one more thread was
alive: `tqdm_monitor`, tqdm's progress-bar monitor, not a weight loader.

## VAST: RTX 3060 12 GB, Linux

A clone of `ffd11ee` made from a git bundle, clean tree (`git_modified: []`), with the
environment, the converted snapshot and the original's reference runs of the VAST linked in
(read only). Driver 595.91.07, the same torch, CUDA, cuDNN, diffusers and transformers as the
laptop, one GPU throughout (its UUID is withheld), snapshot digest `fa2adfae…`
([provenance.txt](vast/provenance.txt), [vast-accept.sh.txt](vast/vast-accept.sh.txt)). Every script exited 0 and
wrote its `.done` marker ([results.txt](vast/results.txt)).

| Check | Result |
|---|---|
| CPU tests | 95, pass (2 skipped: they need the laptop's machine profile) |
| `check` | pass |
| `exact_matrix.sh`: the 40-image corpus | 40/40 identical to the original (tensors, RGB, PNG) |
| `exact_matrix.sh`: VRAM 3.5 / 4.5 / 5.5 GiB × RAM cache 0 / 6 GiB × 5 items up to 2048² | 30/30 identical |
| `budget_matrix.sh`: six VRAM/RAM budgets, the planner in charge | 27/27 identical; the 3 refusals expected (2048² at 5.5/4, 4.0/6, 3.5/10 GiB) recorded as refusals; at 3.0/12 GiB the 2048² decode puts its workspace in host RAM and is identical |
| `perf_matrix.sh`: the same budgets, performance mode | every image with the exact profile identical; the others as chosen: FP8 at 512² with little RAM (23 dB), tiled decode at 2048² (41.9 dB) and at 1536² with 3 GiB (44 dB); no RAM over budget |
| `decode_matrix.sh`: the decoder from saved latents | 97/97 identical: 84 planned decodes (0.3–6 GiB) and 13 control decodes; 41 of the planned ones put cuDNN scratch in mapped host RAM |

## Second review (on `de61e84`)

The second review asked to hold the tag for two fixes and listed residual defects. All were
fixed in `a7457f9` and `5d69a7a`; the GPU acceptance below ran on `5d69a7a` (clean tree).

| Finding | Fix | Check |
|---|---|---|
| `phase1_pilot.sh`, `phase1_corpus.sh` went on after a failed `cd` and deleted `runs/pilot` in the caller's directory | they work in their own checkout (the script's path), stop on any failure (`set -euo pipefail`) and need their interpreter | `tests/test_gate.py` `ResearchScripts`: run from another directory with a sentinel there, without and with an interpreter, and with a failing comparison; the old scripts fail it |
| `budget_matrix.sh` approved a run over its RAM budget | `budget_report.py` runs for every budget before `.done` | `Matrices.test_budget_matrix_ram_over_budget_fails`: a fake capture with the right pixels and 9 GiB of peak RSS at 4 GiB fails, 3 GiB passes |
| `phase3_campaign.sh` compared without `--expect` and wrote `.done` with the runner missing | strict mode, `--expect`, RSS gate on every capture | the same `ResearchScripts` tests |
| Archived acceptance wrappers deleted a fixed directory and did not propagate failures | kept as text records (`*.sh.txt`); the new wrapper exits 1 on any failed step | [vast-accept-r2.sh.txt](r2/vast/vast-accept-r2.sh.txt) |
| The oracle's stage could be lost when the swap failed twice | an interrupted swap is restored before anything is deleted; group files checked by SHA-256 | `tests/test_oracle.py` |
| A damaged download came back identical from the Hub client's local record | the file and its record are removed when the digest differs | `test_a_file_damaged_in_transit_is_downloaded_again` |
| Pinned RAM not released after a failed read or pin | released on every path; `Engine.close` unpins cache and staging | `tests/test_recovery.py` `PinnedRelease` |
| Windows: the two device counts could be of different GPUs | the base is taken only when both are of the GPU CUDA opened, else 0 (the safe side) | `tests/test_vram_contract.py` |
| The persistent prompt cache trusted a stale recorded digest | the key also has the file's size, times and file id | `tests/test_p2.py` |
| Linux calibration counted other programs as the context | the driver's count after the context less before, on the same GPU | `tests/test_calibrate.py`; VAST: 112 MiB, "driver count after the context less before" ([calibrate.log](r2/vast/calibrate.log)) |
| A negative control escaped without the weights | the planner tests use the snapshot's unit sizes and the laptop's profile from `tests/data/` | 50/50 regressions caught with `--no-weights` on Windows ([output](r2/negative-controls-windows-no-weights.txt)) and Linux ([output](r2/vast/negative-controls.txt)) |
| README: "the workspace always stays in VRAM" | corrected: in mapped host RAM when even alone it does not fit | |

**The minimum with the encoder cold found a real defect.** `shared_gpu_check.py` now runs with
the prompt cache off, so every image runs the text encoder, and also at 256x256. On `a7457f9`,
1024x1024 at the announced minimum (2.3 GiB) ran out of memory in the first transformer block:
the text phase empties the allocator's cache while the encoder's outputs are still alive, and
once they are freed 190 MiB stay reserved and fragmented, which the transformer cannot spare at
the minimum. The earlier check passed only because the prompt was already cached. `5d69a7a`
empties the cache at the start of the transformer phase.

| Laptop (`5d69a7a`, another process holding 1 GiB) | Result |
|---|---|
| Default budget 4.5 GiB, 1024x1024 | the oracle's pixels, caps 3210 = 3210 MiB |
| Announced minimum 2.3 GiB, 1024x1024, encoder cold | the oracle's pixels, caps 957 = 957 MiB |
| Announced minimum 1.8 GiB, 256x256, encoder cold | the pixels of the same request at 4.5 GiB, caps 445 = 445 MiB |
| 0.2 GiB under each minimum; more than is free | refused, with the minimum ([shared-gpu-cold.json](r2/shared-gpu-cold.json)) |
| Recovery after a transformer error and a write error | two images and two jobs with the oracle's pixels ([recovery.json](r2/recovery.json)) |

| VAST (`5d69a7a`, [provenance](r2/vast/provenance.txt), [results](r2/vast/results.txt)) | Result |
|---|---|
| RSS check on the 27 runs of the first campaign (`ffd11ee`) | all within their budget, the closest 0.2 GiB under ([bm-rss-ffd11ee.txt](r2/vast/bm-rss-ffd11ee.txt)) |
| CPU tests | 113, pass (1 skipped: it needs the FP8 weights) |
| Negative controls without weights | 50/50 caught |
| `budget_matrix.sh` with its RAM check | 27/27 identical, the 3 expected refusals, every peak RSS within its budget (the closest 0.24 GiB under), `.done` written ([bm-matrix.log](r2/vast/bm-matrix.log)) |

The other matrices (exact, performance, decoder) were not run again: since `ffd11ee` the
runtime changed only in when the allocator's cache is emptied and in how pinned buffers are
released, which the budget matrix and the laptop checks exercise.

## Before 0.2.0: regression check of `experimental` (r3)

Exact mode on `experimental` (`07b8350` plus one fix, `8b4cd91`) was checked on the VAST. The check covered the budget matrix, the lossless transformer, groups, slots and the model manager's paths, and every image compared kept the reference bits. One bug was found and fixed: a race in the model manager. See [r3/README.md](r3/README.md).

## 0.2.0 on the laptop from a fresh clone (r4)

`experimental` at `20c653b`, cloned from GitHub, installed with `install.bat`, both packs downloaded from the page, Triton installed from the page. The exact mode kept the reference bits (`1f2f553f…`) through the CLI and the page; the performance images stayed within 5.5 / 8 GiB; cancel and resume, the restart after Triton, the FP8 fallback without Triton and the compile cache in a second process worked. Four defects in the page and the server were found and fixed. See [r4-laptop/README.md](r4-laptop/README.md).
