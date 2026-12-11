# 0.2.0 acceptance on the laptop (r4)

The 0.2.0 candidate (`experimental` at `20c653b`) installed as a new user would: a fresh
clone from GitHub, `install.bat`, `start.bat`, and the models downloaded from the page's
Models panel, one mode at a time. Everything ran on the target laptop on 2026-12-07.
The commands, in order, are in [accept-r4.sh.txt](accept-r4.sh.txt).

Personal data was taken out of the published files: the Windows user name in paths (now
`user`) and the laptop's host name, which is the machine profile's `name` and is shown by
the page (now `laptop`). No GPU UUID was recorded.

**Verdict: pass, with four defects found and fixed on this branch (below) and three
observations left open.** The exact mode gives the reference bits (`1f2f553f…`) through
the CLI and through the page; the performance mode runs ConvRot within the budget; the
cancel, resume, restart, FP8 fallback and compile cache paths all work.

## Environment

RTX 3060 Laptop GPU (6 GiB, driver 595.79), Windows 11, 23.7 GiB of RAM; budgets used:
5.5 GiB of VRAM and 8 GiB of RAM (this laptop's class). Python 3.12.14, torch
2.15.0+cu132 (CUDA 13.2, cuDNN 9.26), diffusers 0.43.0, transformers 5.26.0, uv 0.12.12,
triton-windows 3.9.0.post30 once the page installed it ([provenance.txt](provenance.txt)).
The clone was `C:\dev\tools\zic-accept`, with its own `.venv` and `models/`; nothing was
taken from the main checkout. 97.9 GB were free on C: at the start; never less than 58 GB.

## Results

| Check | Result |
|---|---|
| `install.bat` in the fresh clone | pass: a new `.venv`, 52 packages, GPU check `sm_86` ok, 20 s (uv's cache warm) ([install.txt](install.txt)) |
| `start.bat` without models | setup mode: the page opens on the Models panel; both modes disabled with "Download 32.8 GB / 14.4 GB to enable" |
| Models panel, empty | 7 components, all "Not downloaded", sizes as in [docs/models.md](../../../models.md): exact 32.8 GB down, 22.5 GB at most while installing, 20.5 GB after; performance 14.4 GB down, 14.5 GB, 14.5 GB |
| Performance pack from the page | pass: progress bar, file, speed and time left; base, ConvRot (download and import, 6.4 GiB peak RSS of the import) and the bf16 text encoder in 230 s at about 60–80 MB/s; 14.5 GB on disk |
| Cancel at 2.45 GB of the ConvRot file, then resume | pass: the partial file kept (component "Partly downloaded · 2.45 GB already downloaded", "Resume"), resumed from it, file checked, staging removed. **Defect 1** (fixed): see below |
| Exact refused before the exact pack | pass: "the exact mode needs its models: download 24.6 GB in Models" ([plan](plan-exact-perfpack-notriton.json)) |
| Performance refused before Triton | pass: "install and check Triton in Models" ([plan](plan-performance-perfpack-notriton.json)) |
| "Measure now" (no exact models: `--quick`) | pass, 106.5 s; the engine built after it |
| Triton from the page | pass: install, GPU check, ConvRot measure in 85.5 s: 43 ms per block at 4128 tokens, a compile 9.6 s cold, 0.6 s from the disk cache |
| Before the restart | performance refused with "restart the server to use Triton" and the Generate button disabled with that reason. **Defect 2** (fixed): the pack card said "Ready" |
| Restart after Triton | pass: ConvRot planned (`triton_restart` false) |
| Performance images (page), 5.5 / 8 GiB | all ConvRot + step 7 reused + full-frame decode, within the budget: table below |
| A second process (CLI) with the disk cache | pass: the same pixels as the server's image (`be127e1e…`); denoise 19.3 s against 38.6 s with a cold compile. Observation 1 |
| Exact pack from the page | pass: three float32 shards downloaded, cast to bf16 and checked, 406 s; both modes ready without a restart |
| hanfu-1024-s42, exact, page | **pass: pixels `1f2f553f…`**, 47.3 s (41 s planned) |
| hanfu-1024-s42, exact, CLI | **pass: pixels `1f2f553f…`**, 36.2 s of generation, 64.9 s from the command to the PNG ([cli-exact.txt](cli-exact.txt)) |
| Exact only (ConvRot directory moved aside) | as documented: exact ready; performance ready on the exact weights (bf16, step 7 reused), its card offering "Download the rest" (ConvRot 6.2 GB) ([models](models-exact-only.json), [plan](plan-performance-exact-only.json)) |
| Performance only (before the exact pack) | as documented: exact disabled with "Download 24.6 GB" (the text encoder is shared); performance needs Triton for its only transformer |
| FP8 transformer from the page (local conversion) | pass, 85.8 s |
| FP8 fallback without Triton (`uv sync` removed it) | pass: Triton row "Not installed / Install"; performance plans FP8 + step cache at 4.0/6, 3.5/4 and 5.5/4 GiB, bf16 + step cache at 5.5/8 (FP8 must save 10% + 2 s there, it saves 2.3 s); the FP8 image at 4.0/6 GiB: 31.3 s, 5.36 GiB RSS ([models](models-no-triton.json)) |
| Triton installed again from the page, then a restart | pass: 80.7 s; restart notice; after the restart ConvRot again, the same pixels `be127e1e…` as before |
| Unit tests of this branch | 329 tests, OK, 5 skipped (GPU or weights beside the checkout) ([unittest.txt](unittest.txt)) |

### Images

From [images.jsonl](images.jsonl). RSS: the sampled peak of the process (every 0.5 s);
GPU: `nvidia-smi`'s memory used, context included; reserved: PyTorch's peak reserved.

| Image | Profile | Time (planned) | VRAM: reserved / GPU used, of 5.5 | RAM: RSS peak, of 8 |
|---|---|---|---|---|
| 1024², first after the restart (compile) | ConvRot, step 7 reused | 47.1 s (43.7) | 3.71 / 3.85 GiB | 7.50 GiB |
| 1024², warm | ConvRot, step 7 reused | 13.0 s (14.2) | 3.71 / 3.85 | 7.68 |
| 1344×768, first (compile) | ConvRot, step 7 reused | 31.6 s (33.3) | 3.86 / 4.00 | 7.61 |
| 1344×768, warm | ConvRot, step 7 reused | 12.9 s (14.0) | 3.86 / 4.00 | 7.61 |
| 1024², CLI, second process | ConvRot, step 7 reused | 27.5 s (25.7) | 3.75 / 3.89 | 7.40 |
| 1024², exact, page | bf16 | 47.3 s (40.9) | 3.98 / 4.12 | 6.91 |
| 1024², exact, CLI | bf16 | 36.2 s (40.9) | 3.98 / 4.12 | 7.47 |
| 1024², FP8 fallback, 4.0 / 6 GiB | FP8, step 7 reused | 31.3 s (34.7) | 2.38 / 2.52 of 4.0 | 5.36 of 6 |
| 1024², after the Triton reinstall | ConvRot, step 7 reused | 27.6 s (25.0) | 3.71 / 3.85 | 7.38 |

The planned peaks were 5.12 GiB of VRAM and 7.67 GiB of RAM for the ConvRot images: the
measured RSS stayed under the plan's figure but one (7.68 GiB, 0.01 over the plan, 0.32
under the budget).

## Defects found and fixed on this branch

1. **A resume showed the hash of the held bytes as a download speed.** Resuming 2.45 GB
   of the 6.2 GB ConvRot file, the panel said "Downloading · 851 MB/s · 15 s left" for
   11.6 GB while it hashed the partial file; the speed then decayed for about 10 s
   ([models-poll.jsonl](models-poll.jsonl), task 2). Also, during a bf16 cast or an
   import the last download's speed stayed on screen with a time left. Fix
   (`downloads.Task`): the held bytes count toward the progress, not the speed; a new
   phase `resume` ("Checking the bytes already downloaded"); the speed and time left only
   while bytes come in (or a verify task hashes). Tests:
   `test_the_bytes_hashed_before_a_resume_are_not_a_download_speed`,
   `test_the_speed_counts_only_received_bytes` (both fail on `20c653b`).
2. **"Ready" before the restart Triton needs.** After the page installed and checked
   Triton, the performance card said "Ready / Everything this mode needs is here" and the
   mode's button had no hint, while the engine refused every plan ("restart the server").
   Fix (`App.models`): a pack is reported ready only when the running engine can run its
   mode, with `restart: true` when Triton waits for a restart; the card says "Restart
   needed", the button and the mode's note say to restart. Test:
   `test_a_pack_this_engine_cannot_run_until_a_restart_is_not_ready` (fails on `20c653b`).
   The page was checked in the browser with that state.
3. **A traceback in the start.bat window at every reload.** A page that closed its
   connection while an answer was written (a reload, a poll cut short) printed a 30-line
   `ConnectionAbortedError` traceback: 16 of them in five of the six server runs. Fix (`Server.handle_error`):
   those three connection errors are not printed; others are. Tests: `ClosedByThePage`
   (one fails on `20c653b`).
4. **The pack card's disk figures read as a contradiction** after a cancel: "Needs 11.9 GB
   of disk while installing, 14.3 GB after" (the first is what is still to be written,
   the partial file counted; the second is the total). Now: "Needs 11.9 GB more free disk
   while installing (what is already downloaded counts); 14.3 GB on disk after."

## Observations, not changed

1. **The first ConvRot image of a new process takes about 6 s more than planned.** With
   every graph in the disk cache the planner adds `compile_cached_s` (0.6 s) per graph,
   but the first image of the CLI process and of the restarted server spent 19.3 s in the
   denoise against 12.2 + 1.2 s planned (27.5 s against 25.7, 27.6 against 25.0). The
   calibration measures the cached compile in a process whose inductor and Triton are
   already loaded; a process's one-time start is not counted. Within the "Approximate"
   badge; fixing it needs a measure in a fresh process.
2. **The bf16 cast holds a float32 shard in RAM.** The server's RSS reached 11.9 GiB at its highest
   sample during the casts (9.7 GiB at the first shard's), above this laptop's 8 GiB class; Windows grew its page file meanwhile (one sample of
   free disk 10 GB lower, for half a second). It worked here (23.7 GiB of RAM). It is the
   documented reason the conversions do not run beside an image; a machine with 8 GB of RAM
   would page.
3. **The exact pack's disk peak** could not be measured cleanly: the free disk moved by
   about 3 GB for other reasons during the 406 s (the final use was 9.2 GB for 12.3 GB
   installed). The lowest sample, 58.05 GB free from 83.25, is the page-file growth above.

## Disk

97.86 GB free before the clone; 67.60 GB with both packs, the FP8 transformer, the clone's
`.venv` and the raw logs. Deleting the clone (its models, `.venv` and outputs) freed
33.14 GB: 100.74 GB free afterwards (2.9 GB more than at the start: other programs
wrote and freed space on C: meanwhile, as noted for the exact pack). The `.venv` is mostly hard links into uv's cache, so it freed little.

## Files

- [accept-r4.sh.txt](accept-r4.sh.txt): the commands and clicks, in order.
- [provenance.txt](provenance.txt), [install.txt](install.txt) (`install.bat`'s output, wrapped by PowerShell), [uv-sync-exact.txt](uv-sync-exact.txt).
- [images.jsonl](images.jsonl): every image, its plan, times, memory and pixels.
- [models-poll.jsonl](models-poll.jsonl): the running task as `GET /api/models` gave it, every second (downloads, cancel, resume, casts, imports, Triton, conversions).
- [samples-10s.jsonl](samples-10s.jsonl): free disk, GPU memory used and the processes' RSS, every 10 s.
- `models-*.json`: `GET /api/models` after Triton, after the exact pack, exact only, without Triton.
- `plan-*.json`: the plans and refusals quoted above.
- [cli-exact.txt](cli-exact.txt), [cli-perf-second-process.txt](cli-perf-second-process.txt): the CLI runs.
- The machine profile the page measured is not in the repository (`.gitignore` excludes `profile.json`, and its `name` is the host name by default).
- [unittest.txt](unittest.txt): the suite on this branch.
