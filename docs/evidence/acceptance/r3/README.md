# r3: exact-mode regression check of `experimental` before the 0.2.0 review

**Verdict: pass.** At every budget tried, exact mode gives the reference bits. This holds through the planner, the lossless transformer, groups of 2 and 4, 1 to 3 transformer slots, and the model manager's paths. Every image compared equals its reference. The check found one bug: a race in the model manager that made a unit test fail on Linux. It is fixed on this branch. With the fix, the unit suite and all 109 negative controls pass.

## What was tested

- **Commit:** `8b4cd91`, branch `exp/release-regress`. It is `experimental` at `07b8350` plus the one fix and its tests and controls (below).
- **Where:** the VAST, RTX 3060 12 GB, Linux; one GPU throughout. Driver 595.91.07, torch 2.15.0+cu132, diffusers 0.43.0, transformers 5.26.0 ([provenance.txt](provenance.txt): `git_modified: []`, snapshot revision `f332072a…`).
- **Clone:** a fresh clone from GitHub, in its own directory. The venv, the models and the references (`runs/reference-group`, `runs/reference-highres`) are symlinks to the main clone's.
- **Scripts:** [vast-regress-r3.sh.txt](vast-regress-r3.sh.txt) and [vast-regress-r3-extra.sh.txt](vast-regress-r3-extra.sh.txt). Each step's exit status is in [results.txt](results.txt). The model-manager checks are in [mm_check.py](mm_check.py).
- **Stop rule:** any exact image that differed would have stopped the scripts at once. None did.

## Results

| Check | Result |
|---|---|
| Unit suite, Linux | 295 tests pass, 3 skipped (they need the laptop's profile) ([unittest.log](unittest.log)) |
| `negative_controls.py --no-weights` | 109 of 109 regressions caught; the restored copy passes ([negative-controls.txt](negative-controls.txt)) |
| Lossless transformer (`zic-df11/lossless`) is current | Its format is `compress.FORMAT`. Its record of 521 tensors and its layout equal [the conversion's record](../../compression/CONVERSION_LOSSLESS-transformer.json). The planner accepts it. `lossless_check.py --units all`: all 34 blocks decode on the GPU byte for byte to the bf16 ones ([lossless-current.txt](lossless-current.txt), [lossless-check.log](lossless-check.log)) |
| `budget_matrix.sh` (r2's six VRAM/RAM budgets, the planner in charge) | 27 of 27 images identical. The 3 refusals were expected (2048² at 5.5/4, 4.0/6 and 3.5/10 GiB). RSS stayed within budget ([bm-matrix.log](bm-matrix.log)) |
| Lossless transformer, single images | 13 images, 109/109 tensors each. Forced (`--transformer-dir`): 6 at 5.5/8 and 3.0/12. Chosen by the planner (`--lossless-dir`): 6 at 4.0/6 and 5.5/4, all of them lossless; at 1536² and 5.5/12 the planner chose bf16 |
| Groups of 2 and 4 | 28 images, 109/109 each. bf16: groups of 2 and 4 at 512² (5.5/8, 4.0/4), and a group of 2 at 1024². With `--lossless-dir` at 4.0/6 the planner chose bf16. Lossless forced: groups of 2 and 4 at 512², and a group of 2 at 1024² (10 images) |
| Transformer slots 1, 2, 3 (`--dit-slots`) | 7 images, 109/109 each: 512² and 1024² at 5.5/8 with 1, 2 and 3 slots; 1024² at 3.0/12 with 1 slot |
| RSS of the runs above | within the RAM budget in all 17 runs (`budget_report.py`, [captures.log](captures.log)) |
| Model manager, gating | 27 of 27 checks ([mm-gating.txt](mm-gating.txt), [mm-gating.json](mm-gating.json)); details below |
| Model manager, images through the command line | 12 of 12 PNGs have the reference's pixels (SHA-256 of the RGB array against `image.rgb8`). Exact-pack directory: 512², 1024² at 3.0/12, and a group of 2 at 1024² (seeds 42 and 7). With the lossless transformer beside it: 8 images, 3 of them run with the lossless transformer ([mm-pixels.txt](mm-pixels.txt), `mm-cli-*.txt`) |

In all, 75 images were compared tensor by tensor, 109 tensors each: 27 from the matrix and 48 from the runs above. 22 of them ran the lossless transformer, as did 3 of the command-line images. Their manifests are in [manifests.tgz](manifests.tgz).

## The model manager's paths

Three models directories were made from symlinks to the shared weights; nothing was copied ([mm-layout.txt](mm-layout.txt)):

- `exact`: the exact pack, with the bf16 originals only.
- `exact-df11`: the same, plus the lossless transformer in `Z-Image-Turbo-lossless`.
- `fp8`: the base files and the FP8 weights only, with no exact weights.

What was checked:

- **Registry** (`models list`: [mm-list-exact.txt](mm-list-exact.txt), [mm-list-exact-df11.txt](mm-list-exact-df11.txt), [mm-list-fp8.txt](mm-list-fp8.txt)): each directory shows what it holds.
  - `exact` and `exact-df11`: the exact mode is ready.
  - `fp8`: the exact mode is "not ready". It offers `transformer-bf16` and `text-encoder-bf16`, 32.7 GB to download.
  - `models verify base` passes.
- **Engine and planner, `exact` directory:**
  - The engine allows bf16 only.
  - At 512²/5.5/8, 1024²/3.0/12 and 1024²/5.5/4, every plan is exact, in both modes. Every profile weighed is bf16.
  - So the performance mode runs on the exact pack only as designed (docs/models.md). Its plans use bf16 weights, and it can choose only the tiled decode; the command line says so ([mm-plan-exact-performance.txt](mm-plan-exact-performance.txt)).
- **Engine and planner, `exact-df11` directory:**
  - The engine allows bf16 and lossless.
  - The exact plans weigh only exact kinds. Their profiles are bf16 and lossless. Through the command line the planner chose lossless at 512² at all four budgets tried, and bf16 at 1024² ([mm-df11-plans.txt](mm-df11-plans.txt)).
- **Engine and planner, `fp8` directory:**
  - The engine's exact mode is not ready.
  - An exact request is refused before planning: "the exact mode needs its models: download 32.7 GB in Models". The command line exits 1 ([mm-plan-fp8-exact.txt](mm-plan-fp8-exact.txt)).
  - The performance mode plans FP8 only.

## The bug found, and the fix

On `07b8350` the Linux unit suite failed: 293 tests, 2 errors. Both were `test_install_through_the_page`, in `Endpoints` and in `ReviewServer`, which inherits it. The negative controls caught 93 of 94; the full suite failed on the restored copy too ([probe-07b8350/](probe-07b8350/)).

**Cause.** The manager's worker gave a task its final status first. It then re-read the models' state, and only after that put the task among the recent ones. A thread woken in between saw the task finished but not yet in `recent`: `wait()` returned, then the page asked for the state. On the user's page, a finished task could vanish for a moment.

**Fix** (`zimage_consumer/downloads.py`). The status, the end time and the move to `recent` now happen in one step, under the lock. The new test `test_a_finished_task_is_already_among_the_recent_ones` wakes `wait()` while the state is re-read. It fails without the fix.

**Negative controls** (`tools/negative_controls.py`):

- **C6** follows the code it guards. The model manager had moved that code: the snippet was no longer found, so the control counted as missed.
- **MM1–MM15** are new. They cover:
  - the staging area: containment, and the marker;
  - placement inside the models directory;
  - the download and verify digests;
  - the disk check: the refusal, the tasks queued before, what partial files hold, and the check again when the task starts;
  - gating: the exact mode in the engine, the registry and the planner, and FP8 never in the exact mode;
  - model installs refused beyond loopback;
  - the race above.

  Two guards had no test that failed without them. Each got one: a file is never placed outside the models directory; FP8 alone does not make the exact mode ready.

## Personal data

- The GPU UUID in the manifests is replaced with `GPU-(UUID withheld)`.
- The provenance has no UUID or host name.
- The archive's owner is 0/0.
- Nothing else was changed.
