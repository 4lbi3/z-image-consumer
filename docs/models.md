# Models: download per mode from the page

The installation installs the program and its page only (`install.bat`: uv, the environment, the GPU check). The models are downloaded from the page's **Models** panel, per mode, so that someone who uses only the performance mode does not download the exact mode's 33 GB, and the other way round.

- The panel shows every component as available or not, with its size. While one downloads, it shows a progress bar, the speed and the time left. It becomes "available" only once its files are checked.
- The planner chooses only among installed weights. A mode whose models are missing is disabled, with "download X GB to enable".
- The command line has the same: `python -m zimage_consumer models list|install|verify`.

Code: [zimage_consumer/models.py](../zimage_consumer/models.py) (registry), [zimage_consumer/downloads.py](../zimage_consumer/downloads.py) (download manager), [zimage_consumer/triton_setup.py](../zimage_consumer/triton_setup.py) (Triton), the Models panel in [zimage_consumer/ui/index.html](../zimage_consumer/ui/index.html). Tests: [tests/test_models.py](../tests/test_models.py).

## Registry

A **component** is one set of files in the models directory (`models/` by default). A **pack** is what one mode needs: the base files, one transformer and one text encoder among the pack's variants.

| id | Pack | Kind | Disk | Download | Source |
|---|---|---|---:|---:|---|
| `base` | all | | 0.18 GB | 0.18 GB | Tongyi-MAI/Z-Image-Turbo: VAE, tokenizer, scheduler, `model_index.json`, the transformer's and text encoder's configs |
| `transformer-bf16` | exact | bf16 | 12.3 GB | 24.6 GB | Tongyi-MAI, published in float32: each shard is downloaded, checked, cast to bf16 here with `tools/fetch_weights.py`'s own cast, and checked again |
| `transformer-df11` | exact | lossless | 8.3 GB | – | our repository (not yet); until then a local conversion from `transformer-bf16` (`tools/convert_lossless.py`) |
| `text-encoder-bf16` | exact | bf16 | 8.0 GB | 8.0 GB | Tongyi-MAI |
| `transformer-convrot` | performance | convrot | 6.3 GB | 6.2 GB | Comfy-Org/Z-Image-Turbo `split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors`, imported with `tools/import_comfy_int8.py` |
| `text-encoder-fp8` | performance | fp8 | 4.4 GB | – | our repository (not yet); until then a local conversion from `text-encoder-bf16` (`tools/convert_fp8.py`) |
| `transformer-fp8` | performance | fp8 | 6.2 GB | – | the same, from `transformer-bf16`: the performance mode's transformer while ConvRot is not in the planner, and its fallback without Triton |

Each component records:
- its id, pack, role (base, transformer, text encoder) and kind (bf16, lossless, fp8, convrot);
- its directory and files. Each file has its installed size and SHA-256, or the git blob id for the Hub's git files (configs, tokenizer). A file that is downloaded in another form also has the download's size and digest: the float32 shards, and the transformer index, whose `total_size` is rewritten for bf16;
- its sources, the preferred first (`Source`): a Hub repository at a revision, with what is done to the files after the download (as they are, `cast_bf16`, `import_comfy`), or a local conversion by a tool from other components (`requires`);
- its install state, which is never stored: it is read from the disk (below).

Every digest is pinned in the registry: the Tongyi-MAI files at the revision `tools/fetch_weights.py` pins, from its own record of the download. Comfy-Org's file is pinned by its SHA-256 (`be517ebd…358635`, docs/convrot.md step 5). The files made here (the conversions, the ConvRot import) have no pinned digest. Their digests are recorded in `models/.zic-models.json` when they are made, and `verify` compares against those.

Where the files go: the directories the runtime already uses. `models/Z-Image-Turbo` (base, bf16), `Z-Image-Turbo-lossless/transformer`, `Z-Image-Turbo-fp8/{transformer,text_encoder}`, `Z-Image-Turbo-convrot/transformer`. An installation made before the manager is recognized as it is (below).

**Our own Hugging Face repository is a stub.** `models.OURS` is `None`. Once the repository is created and the files are uploaded (the user's go is needed for both), the DF11 and FP8 components get a `hub` source in front of the conversion, with their files' sizes and SHA-256. The conversions stay as the fallback.

## Install state

A component is **available** when its files are complete in their final place. The check reads sizes and safetensors headers, never whole files, so it runs at every start and after every task:

| Kind | Complete when |
|---|---|
| base | every file at its registry size |
| bf16 | every shard and the index at their sizes, the headers readable (`bf16_component` for directories outside the registry) |
| lossless | `budget.lossless_component`: `CONVERSION_LOSSLESS.json` in the decoder's format and the index's shards all there. It is also checked against the bf16 component's tensor names, when that component is installed |
| fp8 | `budget.fp8_component`: `CONVERSION_FP8.json` and the index's shards all there |
| convrot | `models.int8_component`: `CONVERSION_INT8.json` with `rotate=256` and the index's shards all there |

These are the checks the runtime already relies on, and in each case the file they look for is written last. So a component is never seen half installed.
- **Partial:** some files are there but the check fails, or the staging area holds bytes of an interrupted download. The panel then offers "Resume".
- **Missing:** otherwise.

Verifying hashes is a task of its own ("Verify" in the panel, `models verify ID`): every file is hashed against its pinned or recorded digest.

An installation made by `tools/fetch_weights.py` and the conversion tools is recognized: the checks are the same. Its files made here have no record in `.zic-models.json`, so `verify` can check only the pinned ones (every file of the base and of the bf16 components).

## Download flow

One task at a time runs on a server thread (`downloads.Manager`), in the order asked for. The page polls `GET /api/models` (every second while a task runs or the panel is open, every five seconds otherwise).

1. **Plan.** The target (a component, or `pack:exact` / `pack:performance`) is resolved with its requirements first. Components already available, or already in a queued or running task, are left out.
2. **Disk check before starting.** The disk must hold the most the task needs at once and `KEEP_FREE` (1 GiB) more. That is everything the task leaves installed, plus its largest transient staging (one float32 shard of 10 GB for the cast; the 6.2 GB Comfy file until its import is done), less what partial files already hold. Otherwise the task is refused before anything is written. A full disk during the task makes it fail, with its partial file kept.
3. **Download with resume.** Every partial file is in the manager's own staging area, `models/.zic-staging/<component>/`, marked as its own. A new attempt sends an HTTP `Range` request from what the partial file holds, after hashing those bytes. A dropped connection resumes the same way, up to three times, with a back-off. A server that ignores the range gets the file from the start.
4. **Verify.** Every download's size and SHA-256 (or git blob id) are checked against the registry. A file that does not match is removed (its own partial file, nothing else) and the task fails, saying so. Trying again starts that file anew.
5. **Into place.** A checked file is moved to its final place with `os.replace` on the same disk. For the cast, the bf16 shard is written under another name, checked against its pinned SHA-256, then renamed. The file that completes a component comes last. Its directory is never written in place: the conversion tools write their marker last themselves.
6. **Available.** The component's check runs. Its files' digests are recorded in `.zic-models.json`, and its staging directory is removed. For the original snapshot, `CONVERSION.json` is kept in `tools/fetch_weights.py`'s format. The runtime's prompt cache reads its digests there, and `fetch_weights.py` sees what is done.

**Never deleting outside the models directory.** The manager removes only:
- partial files inside its marked staging area;
- its own component staging directories, after a success;
- a file it has just written whose check failed.

`_remove_own` refuses any other path. It also refuses everything when the staging area is not marked as the manager's.

**Cancel.** The running task stops between two chunks of a download, or its subprocess is stopped. Partial downloads are kept, to resume. A queued task is removed from the queue.

**After a task.** The server re-reads which weights are installed (`Engine.refresh_weights`), or builds the engine if it did not exist yet.

## The planner and the engine see only installed components

- `budget.plan(..., allowed={"dit": kinds, "text": kinds})` plans only those kinds. Without bf16 weights, its `inventory` argument still gives the VAE and the model's shape, built from whatever is installed. A mode with no allowed transformer or text encoder is refused with `needs={"models": mode}`. With `allowed=None` nothing changes: the command line and the tools behave as before.
- `Engine.refresh_weights` reads the installed weights where the engine looks for them (`models.planner_weights`: the snapshot, `--fp8-dir`, `--lossless-dir`). It builds one inventory per kind, filling a component that is missing in that kind with the installed one, and sets `allowed`. The planner may use `models.PLANNER_KINDS = ("bf16", "lossless", "fp8")`; the exact mode may use bf16 and lossless.
- A mode without its models is refused before any planning. The reason says how much to download (`download_GB`), from the registry's plan for its pack. The page disables that mode's button, with "Download X GB to enable (Models)".
- **ConvRot** is registered and downloadable but not planned: its kind `convrot` is not in `PLANNER_KINDS`, and the registry marks it `planner: false`. The hook for the later task:
  - add `convrot` to `PLANNER_KINDS`;
  - give `budget.plan` an inventory for it, built like the FP8 one;
  - in `Engine._runtime_for`, pass `ConsumerRuntime(transformer_dir=…, compiled=CompiledBlocks(…))` for that profile.

  Until then, the performance pack also installs `transformer-fp8`, so that the mode runs.

## Packs today, and what our repository changes

What each mode downloads from an empty models directory, today and once our repository publishes the DF11 and FP8 files:

| Mode | Today (no own repository) | With our repository |
|---|---|---|
| Exact | base, `transformer-bf16`, `text-encoder-bf16`: 32.8 GB down, 20.5 GB on disk | base, `transformer-df11`, `text-encoder-bf16`: about 16.5 GB down and on disk |
| Performance | base, `transformer-convrot`, `transformer-bf16` → `transformer-fp8`, `text-encoder-bf16` → `text-encoder-fp8`: 39 GB down, 37 GB at most on disk | base, `transformer-convrot`, `text-encoder-fp8`, and `transformer-fp8` until ConvRot is planned: about 11–17 GB |

Without our repository, the performance mode cannot avoid the originals: its FP8 files are converted from them. The goal of performance-only installs without 20–40 GB of downloads needs:
- the repository, for the FP8 text encoder;
- ConvRot in the planner, so that the FP8 transformer becomes only the fallback without Triton.

## Triton

ConvRot runs through `torch.compile`, whose kernels are Triton's. On Linux, PyTorch's wheels bring Triton. On Windows it is the separate `triton-windows` package, and its version must match PyTorch's.

1. **An explicit click.** "Install" in the panel's ConvRot runtime row (`POST /api/models/triton`). Nothing installs it otherwise.
2. **Pinned to the installed PyTorch.** `triton_setup.PINS` maps the PyTorch minor version to a release: today `2.15 → triton-windows==3.9.0.post30`. A PyTorch without a pin is refused, with the reason. The package goes into the project's environment, through `uv pip install --python <the environment's python>`, or `python -m pip` when uv is not found.
3. **Checked.** A subprocess compiles one small function with `torch.compile` on the GPU and compares it with eager. The result, with the PyTorch and Triton versions, goes into `.zic-models.json`. Triton counts as available only after a check that passed with the versions installed now. A PyTorch upgrade asks for a new check.
4. **A clear failure.** If the install or the check fails, the panel shows the error: "the performance mode keeps the FP8 transformer". ConvRot is not offered then, and `transformer-fp8` is the performance mode's transformer.
5. **`pyproject.toml` and `uv.lock` are not changed.** Re-locking with the installed uv rewrites the NVIDIA markers of the lock. Two consequences:
   - `uv sync` (exact by default) would remove Triton: `install.bat` now runs `uv sync --inexact`. `uv run` does not remove packages.
   - After an exact sync, the panel finds Triton missing and offers it again.

   A safe way to put Triton in the project, left for later: a dependency group with a Windows marker, locked by the same uv version that made the current lock, and checked by diffing the lock for the NVIDIA markers.

## Calibration

`tools/calibrate.py` measures the disk by reading a transformer's files, and the real image it runs uses the exact mode. So it runs after the first download:
- the panel's "This computer" row offers "Measure now" once a transformer is installed (`POST /api/models/calibrate`);
- the disk is measured on the bf16 transformer, or on the installed one (`--disk-dir`, new): the speed of the disk does not depend on the files' format;
- without the exact mode's models it runs `--quick`: no real image; the process RAM and the per-step overheads keep their defaults.

The engine is built when the base files and `profile.json` are there. Until then the server answers in setup mode. `/api/info` says `setup: true`, plans are refused with "the models are not installed yet", and the page opens on the Models panel.

## API

| Request | Answer |
|---|---|
| `GET /api/models` | every component's state and sizes, the packs (ready, plan, download, disk at most and after), the running task (phase, file, bytes, speed, time left, log), Triton, whether `profile.json` exists, free disk, and the engine (ready, building, error, modes) |
| `POST /api/models/install` `{target}` | `{task}`; 409 when there is nothing to do, or not enough disk |
| `POST /api/models/cancel` `{task?}` | `{cancelled}` |
| `POST /api/models/verify` `{component}` | `{task}` |
| `POST /api/models/triton` | `{task}` |
| `POST /api/models/calibrate` | `{task}` |

The same rules as the rest of the API apply: localhost only, the host checked, JSON bodies.

## Command line

```sh
uv run python -m zimage_consumer models list
uv run python -m zimage_consumer models install pack:exact      # or a component id
uv run python -m zimage_consumer models verify transformer-bf16
```

`tools/fetch_weights.py` still downloads the whole original in one go. The manager recognizes what it installs, and the other way round, since both keep `CONVERSION.json`.

## Tests

[tests/test_models.py](../tests/test_models.py) runs on CPU only. A local HTTP server with ranges serves small fake files; nothing comes from the internet.
- **Progress and resume:**
  - a connection cut after 1 MB resumes with `Range: bytes=1000000-`, and the progress never goes back;
  - an interrupted partial file is resumed from its bytes: only the rest is sent;
  - cancel keeps the partial file, and the next task resumes from it.
- **A wrong digest:**
  - a wrong SHA-256, and a wrong git blob id, are refused;
  - only that partial file is removed: another component's partial file, the installed base and a file outside the models directory stay;
  - the next try works.
- **A full disk:** the task is refused before anything is written. What partial files hold counts toward the space needed.
- **The bf16 cast:**
  - a float32 shard is cast with `tools/fetch_weights.py`'s own conversion, checked against its pinned bf16 digest, and recorded in `CONVERSION.json` in that tool's format;
  - a cast that does not give the pinned bytes is removed, its temporary too.
- **Never removing outside the staging area:** `_remove_own` refuses paths outside it, `..` paths, and an unmarked staging area.
- **Registry:**
  - an empty directory has nothing, and the plans of the two packs are as in the table above;
  - every download has a digest and a size;
  - bf16 detection needs the index and its shards;
  - a partial download is partial;
  - the modes' readiness follows the installed kinds;
  - ConvRot is registered but not planned;
  - a cycle of requirements is refused.
- **Planner gating:**
  - nothing changes without `allowed`;
  - exact without exact weights is refused;
  - exact plans only the installed exact kinds;
  - performance plans only installed profiles;
  - the engine's refusal says how many GB to download.
- **Triton:**
  - the pin follows PyTorch;
  - the install targets the project's environment;
  - available only after a passing check;
  - a failed check is recorded, and says FP8.
- **The server without an engine:** setup mode, and an install through the page's endpoints.

## Not done here

- Our Hugging Face repository: creating it and uploading need the user's go. Its URL and pinned digests are stubs.
- ConvRot in the planner (a separate task, hook above).
- Removing a component from the panel. The manager deletes nothing installed.
- Comfy-Org's repository revision is `main`, pinned by the file's SHA-256 only: a changed file is refused, not used.
- A real download was not run in this task. The flow was tested against the local server only, so the Hub's redirects to its CDN are untested here. urllib follows them and keeps the `Range` header.
