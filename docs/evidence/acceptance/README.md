# Acceptance of the 0.1.0 review fixes

The review of 0.1.0 (commit `da8c225`) asked for an acceptance protocol on the final code:
CPU tests with negative controls, the laptop from a fresh clone, the VAST matrices, and the
provenance of every result. This is the record.

## CPU tests and negative controls

- `uv run python -m unittest discover -s tests`: 95 tests, all pass (Windows and Linux).
- `uv run python tools/negative_controls.py`: each of 35 regressions is put back alone in a
  copy of the tree (the code before the fix, or its essence), and the tests that guard it
  must fail; all 35 are caught, and the restored copy passes. The first run of this tool
  found 6 regressions the tests missed; tests were added until each was caught.

## Laptop: RTX 3060 Laptop 6 GB, Windows 11

Fresh clone of `ca5dcd0` in another directory, its own `uv sync`, its own download.
Environment: driver 595.79, torch 2.15.0+cu132 (CUDA 13.2, cuDNN 9.26), diffusers 0.43.0,
transformers 5.26.0, GPU `GPU-740ee980-3cae-8f21-f646-c873d8036cad`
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
laptop, GPU `GPU-537ba26b-5c9b-a112-ba09-1788b75e52ad`, snapshot digest `fa2adfae…`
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
