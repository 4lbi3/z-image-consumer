# Models: download per mode from the page

The installation installs the program and its page only (`install.bat`: uv, the environment, the GPU check). The models are downloaded from the page's **Models** panel, per mode, so that someone who uses only the performance mode does not download the exact mode's 33 GB, and the other way round.

- The panel shows every component as available or not, with its size. While one downloads, it shows a progress bar, the speed and the time left. It becomes "available" only once its files are checked.
- The planner chooses only among installed weights. A mode whose models are missing is disabled, with "download X GB to enable".
- The command line has the same: `python -m zimage_consumer models list|install|verify`.
- The manager knows only the default layout: `models/Z-Image-Turbo` and its `-fp8`, `-lossless` and `-convrot` siblings. `serve` with another `--snapshot` name or a `--fp8-dir`, `--lossless-dir` or `--convrot-dir` turns the manager off and says so (the page's Models panel then installs nothing), and stops if those weights cannot build the engine.

Code: [zimage_consumer/models.py](../zimage_consumer/models.py) (registry), [zimage_consumer/downloads.py](../zimage_consumer/downloads.py) (download manager), [zimage_consumer/triton_setup.py](../zimage_consumer/triton_setup.py) (Triton), the Models panel in [zimage_consumer/ui/index.html](../zimage_consumer/ui/index.html). Tests: [tests/test_models.py](../tests/test_models.py), [tests/test_models_review.py](../tests/test_models_review.py).

## Registry

A **component** is one set of files in the models directory (`models/` by default). A **pack** is what one mode needs: the base files, one transformer and one text encoder among the pack's variants. A pack's **extras** are offered beside it, never installed by it: the performance pack's FP8 weights, which still need the originals (below).

| id | Pack | Kind | Disk | Download | Source |
|---|---|---|---:|---:|---|
| `base` | all | | 0.18 GB | 0.18 GB | Tongyi-MAI/Z-Image-Turbo: VAE, tokenizer, scheduler, `model_index.json`, the transformer's and text encoder's configs |
| `transformer-bf16` | exact | bf16 | 12.3 GB | 24.6 GB | Tongyi-MAI, published in float32: each shard is downloaded, checked, cast to bf16 here with `tools/fetch_weights.py`'s own cast, and checked again |
| `transformer-df11` | exact | lossless | 8.3 GB | – | our repository (not yet); until then a local conversion from `transformer-bf16` (`tools/convert_lossless.py`) |
| `text-encoder-bf16` | exact | bf16 | 8.0 GB | 8.0 GB | Tongyi-MAI |
| `transformer-convrot` | performance | convrot | 6.3 GB | 6.2 GB | Comfy-Org/Z-Image-Turbo `split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors`, imported with `tools/import_comfy_int8.py` |
| `text-encoder-fp8` | performance (extra) | fp8 | 4.4 GB | – | our repository (not yet); until then a local conversion from `text-encoder-bf16` (`tools/convert_fp8.py`) |
| `transformer-fp8` | performance (extra) | fp8 | 6.2 GB | – | the same, from `transformer-bf16`: the performance mode's fallback when Triton is missing or failed |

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
| lossless | `budget.lossless_component`: `CONVERSION_LOSSLESS.json` in the decoder's format, every tensor it records and the index's shards all there, and its `config.json` the base snapshot's ([below](#copy-configs)). It is also checked against the bf16 component's tensor names, when that component is installed |
| fp8 | `budget.fp8_component`: `CONVERSION_FP8.json`, every tensor it records and the index's shards all there, and its `config.json` the base snapshot's |
| convrot | `models.int8_component`: `CONVERSION_INT8.json` with `rotate=256`, its `config.json` the base snapshot's transformer config (with the layer counts the engine's inventory reads, `n_layers` and `n_refiner_layers`), every tensor the marker lists in the shards there, and the index's shards all there; for the registry, its index and every file the import writes there too, and for the planner every file the manager recorded for the import (`models.managed_complete`) |

These are the checks the runtime already relies on, and in each case the file they look for is written last. So a component is never seen half installed.

<a id="copy-configs"></a>**A copy's config.** The runtime builds a model from the `config.json` of the directory it loads: a DF11, FP8 or ConvRot copy is built from its own. The conversion tools copy the snapshot's, so a copy is usable only when its config holds the same JSON as the base snapshot's config of the same component (`transformer/config.json` or `text_encoder/config.json`), whatever the formatting (`models.copy_config_problem`). The base snapshot's configs belong to the base pack, so this holds also when the bf16 shards are not installed. It is one decision, used by the registry, Verify, the planner (`fp8_component`, `lossless_component`, `int8_component`), Repair and the runtime, which refuses such a copy before it touches CUDA. A copy whose config differs, is empty or is missing is partial: not available, not verified, not planned. Repair writes a managed copy's config again here, from the base, without the conversion and without its bf16 source; the exact pack repairs such a DF11 copy rather than download the original. (Found in 0.2.0's third external re-review: a DF11 copy whose config said one layer instead of two passed Verify and was planned in the exact mode, and the runtime built a one-layer transformer; with an empty config the server stayed in setup.)

For a conversion made with an older manager or with a conversion script, use **Verify** on **Base files** when checking it against the published model. This checks the local base against the pinned digests. If the base was already damaged when the conversion copied its config, the two local configs can still match. Repair the base first, then check the copy.

- **Partial:** some files are there but the check fails, or the staging area holds bytes of an interrupted download. The panel then offers "Resume". Resume keeps a file already in its final place only once its bytes match its pinned digest (phase `check`): a file damaged in place, its length kept, is moved to the quarantine and downloaded or made again, alone. (Found in 0.2.0's external review: a bf16 shard whose header changed made the component partial, Resume trusted its size and its `done` in `CONVERSION.json`, sent no request and failed with "incomplete after its installation"; the text encoder's path did the same.) Hashing what is kept costs about as long as reading it (10 GB for two cast shards), far less than downloading it again. Every kept file is hashed before anything is downloaded, and the disk is then checked again for the files actually to make, with the reserve ([below](#disk)).
- **Damaged:** a Verify found a file that does not match ([below](#verify)). The component is partial, whatever its structural check says: the planner and the engine no longer use it, and the panel offers "Repair".
- **Missing:** otherwise.

Verifying hashes is a task of its own ("Verify" in the panel, `models verify ID`). Every file is hashed against, in this order:
- its pinned digest (the base and bf16 components);
- the digest recorded in `.zic-models.json` when the manager made it;
- for a converted shard with neither, the per-tensor digests its conversion tool wrote into its marker (`CONVERSION_FP8.json`, `CONVERSION_INT8.json`: `sha256`; `CONVERSION_LOSSLESS.json`: `source_sha256` for a tensor stored as it is, `parts_sha256` over a compressed tensor's parts). The bytes of each tensor are read from the file and hashed.

ConvRot's `config.json` and index are made by the import: their digests are recorded at the install like the shards'. The config is also compared with the snapshot's transformer config ([above](#copy-configs)), with or without a record, and the index's weight map, for an import made before it was recorded, with the shards' headers. (Found in 0.2.0's external review: the registry did not list them, so without its `config.json` ConvRot stayed available, Verify passed, Install found nothing to do, and the engine could not build its inventory with the performance pack alone. `int8_component` now needs the config too, so the engine leaves such a ConvRot out instead of failing.)

**Repairing a copy's own files.** A DF11 or FP8 copy whose config alone is wrong or missing is repaired as ConvRot's own files are: the config is copied from the base snapshot, here, once the copy's shards and marker match their records; it needs the base only, not the bf16 component it was converted from. **ConvRot's own files.** When only the config or the index is to be made again (missing, moved aside by a Verify, or not matching its record: with no record, the snapshot's config and the shards' headers; `Registry.local_repair`), Install writes them again here, without the 6.2 GB download and the import: the config copied from the snapshot, the index from the shards' headers as the import writes it. The shards and the marker are hashed first against their records (the digests recorded at the install, or the marker's per-tensor digests), and a file written again must match its own record when there is one. Otherwise the whole import runs again.

Such a repair is priced at its own bytes (the recorded sizes of the two files, the snapshot's config, or 1 MB for an index never recorded), not at the import's 12.5 GB, so it starts with little free disk. When it cannot be done here after all (a shard does not match its record), the disk is checked again for the whole import before it downloads anything, and the task fails cleanly if it does not fit. The digests and checks the local repair made stay its own until it succeeds: after an import every file is hashed and recorded as the import made it. (Found in 0.2.0's re-review: a 473-byte config was refused without 13.57 GB free; and after a repair that fell back on the import, the record kept the damaged digest of a shard the import had just made again, so the next Verify moved the sound shard aside.)

A config that is there but lacks what the engine's inventory reads (an empty JSON, no `n_refiner_layers`) leaves ConvRot unavailable rather than failing the engine, and Install writes it again in the same way. Without its index, ConvRot is complete only if the marker's tensors are all in the shards there, and, when the manager installed it, if every file it recorded is there: the planner no longer offers an import with a shard and the index gone. (Found in 0.2.0's re-review: the planner judged it by the shards that remained.)

A file with none of these cannot be checked. The task then says so ("cannot check …; nothing found wrong") and the component is not marked verified. The marker itself is the record the shards are checked against.

<a id="verify"></a>**A file that does not match.** The component is recorded as damaged in `.zic-models.json` (`damaged`: its paths) before anything else, so it is no longer available even if what follows fails: the planner and the engine leave it out (`models.planner_weights` skips its directory; a damaged base leaves no weights at all), and its pack is no longer ready. The task then moves the bad files out of the component, into `.zic-staging/<component>/damaged/` (phase `quarantine`; the engine's runtime is dropped first, since it may have them open), and fails with "… is marked damaged and no longer used (…): Install repairs it". Install (the panel's "Repair") moves any damaged file still in place to the same quarantine, downloads or makes the missing files again, and clears the record once the component's check passes. The quarantine is removed with the component's staging directory after a success. (Found in 0.2.0's review: a failed Verify only said so, the damaged file stayed in use, and Install saw the component as installed.)

An installation made by `tools/fetch_weights.py` and the conversion tools is recognized: the checks are the same. Its converted directories have no record in `.zic-models.json`; their shards are verified against their markers' tensor digests.

## Download flow

One task at a time runs on a server thread (`downloads.Manager`), in the order asked for. The page polls `GET /api/models` (every second while a task runs or the panel is open, every five seconds otherwise).

0. **One process at a time per component.** Each install, verify or repair holds a lock file, `.zic-staging/<component>.lock` (`msvcrt` on Windows, `fcntl` elsewhere), for its component. A second server, or the command line, on the same models directory waits for it, then sees what the first one installed. The documents every component shares, `.zic-models.json` and the snapshot's `CONVERSION.json`, are changed one process at a time too: each update takes a lock of its own (`models/.zic-models.json.lock`, `models/.zic-conversion.lock`), reads the document again, changes only its own entries and replaces the file whole (`models.Registry.update`, `Manager._update_manifest`; a temporary name per process, and on Windows the rename is tried again while a reader has the file open). So the page and the command line installing different components keep both records and every digest; so do a Verify's quarantine and the Triton check's record. (Found in 0.2.0's external review: each process wrote back what it had read before the other's write, and the cast wrote back the `CONVERSION.json` it had read before its download.) `tools/fetch_weights.py` writes `CONVERSION.json` without that lock: do not run it beside the manager. When the manager starts, and after each task, it removes the staging directories of components that are available, unless another task or process holds them (a server closed after a ConvRot import, before its clean-up, left the 6.2 GB Comfy file there for good before 0.2.0's review). The staging of a component that is not available is kept: its partial downloads resume.
1. **Plan.** The target (a component, or `pack:exact` / `pack:performance`) is resolved with its requirements first. Components already available, or already in a queued or running task, are left out.
2. <a id="disk"></a>**Disk check when asked, and again when it starts.** The disk must hold the most the task needs at once and `KEEP_FREE` (1 GiB) more. That is everything the task leaves installed, plus its largest transient staging (one float32 shard of 10 GB for the cast; the 6.2 GB Comfy file until its import is done), less what partial files already hold. A downloaded component counts only the files still to make (`Registry.install_bytes`): a file in its final place at its size and recorded as done in `CONVERSION.json` counts for nothing, and the cast's peak is that of the file it reaches it at, its float32 download beside its bf16 cast. The downloads an import keeps in the staging area at their size count as held too: a Resume of ConvRot after its 6.2 GB checkpoint was downloaded needs room for the import's output only. (Found in 0.2.0's third external re-review: only `*.part` files counted, and the staged checkpoint was charged again.) (Found in 0.2.0's external review: with two shards already cast, a resume asked for 22.3 GB and was refused with 10 GB free; it needs 7.0 GB and the reserve.) When asked, the components of the running and queued install tasks count first, as if installed before it: queuing the exact pack and then the performance pack checks the disk for both. When the task starts, the check runs again on what is still missing (other tasks or programs may have written since). It runs a third time once the files in place are hashed (Resume, Repair): a file in place and recorded as done counts for nothing in the first two, and if its hash is wrong it is moved aside and made again, so the disk is checked for the files actually to make, with the components the task installs after it, before any byte is written. For a bf16 shard that is its float32 download and its cast together (14.96 GB for the first shard), and with several shards damaged the casts already made count too; the reserve stays free. (Found in 0.2.0's re-review: with exactly the reserve free, Resume downloaded the damaged shard and spent it.) A ConvRot repair priced as a local one is checked again for the whole import before it falls back on it (above). Otherwise the task is refused, or fails, before anything is written. A full disk during the task makes it fail, with its partial file kept.
   A download kept in the staging area between two tasks (ConvRot's checkpoint and the Hub's index, under their final names until the import is done) is hashed against its pinned digest before the import (phase `check`). One that differs is removed and downloaded again, alone, once the disk is checked again for it. (Found in 0.2.0's third external re-review: one byte changed in the staged checkpoint, header and length kept, was imported, the digests of what it gave were recorded, and Verify passed; a clean import gave another shard.) For the same reason a conversion (DF11, FP8) or an import hashes the installed files it reads, those of the components it requires, against their pinned digests before it runs (`Manager._check_sources`), and a local repair the base config it copies: a file that differs is recorded as damaged and moved aside, as Verify does, and the task fails until Install repairs that component.
3. **Download with resume.** Every partial file is in the manager's own staging area, `models/.zic-staging/<component>/`, marked as its own. A new attempt sends an HTTP `Range` request from what the partial file holds, after hashing those bytes. While it hashes them the panel says so (phase `resume`); those bytes count toward the progress, not toward the speed, and the speed and the time left are shown only while bytes come in (a verify task: while it hashes). (Found in 0.2.0's laptop acceptance: a resume showed the hash's 850 MB/s and "15 s left" for 11.6 GB.) A dropped connection resumes the same way, up to three times in a row, with a back-off; a try that brought bytes resets the count. A server that ignores the range gets the file from the start.
4. **Verify.** Every download's size and SHA-256 (or git blob id) are checked against the registry. A file that does not match is removed (its own partial file, nothing else) and the task fails, saying so. Trying again starts that file anew.
5. **Into place.** A checked file's size on the disk is checked again, then it is moved to its final place with `os.replace` on the same disk. For the cast, the bf16 shard is written under another name by a subprocess (`tools/cast_bf16.py`), checked against its pinned SHA-256, then renamed. The cast reads and writes one tensor at a time (`fetch_weights.convert_shard`): its RAM is one float32 tensor and its bf16 copy, not the whole 10 GB shard (the server's RSS reached 11.9 GiB in 0.2.0's laptop acceptance, [r4-laptop](evidence/acceptance/r4-laptop/README.md)). In a subprocess it can be stopped, and its memory goes back to the system when it ends. The file that completes a component comes last. Its directory is never written in place: the conversion tools write their marker last themselves.
6. **Available.** The component's check runs. Its files' digests are recorded in `.zic-models.json`, and its staging directory is removed. A file is recorded as verified only when its bytes were hashed against a pinned digest during this task; the component is marked verified only when every file was. For the original snapshot, `CONVERSION.json` is kept in `tools/fetch_weights.py`'s format. The runtime's prompt cache reads its digests there, and `fetch_weights.py` sees what is done.

**Never deleting outside the models directory.** The manager removes only:
- partial files inside its marked staging area;
- its own component staging directories, after a success;
- a file it has just written whose check failed.

`_remove_own` refuses any other path. It also refuses everything when the staging area is not marked as the manager's.

**Cancel.** The running task stops between two chunks of a download or of a hash, or its subprocess is stopped, with every process it started (`taskkill /T /F` on Windows, the process group elsewhere). Partial downloads are kept, to resume. A cast's output not yet in place is removed once its subprocess has exited: the `*.zic-new` file and its record, and the subprocess's own temporaries, `*.zic-new.tmp` (the shard being written: up to 5 GB). The float32 download stays in the staging area, and Resume casts it again without downloading it. (Found in 0.2.0's external review: the `.zic-new.tmp` of a cancelled cast stayed beside the shards; the test wrote `.zic-new` only.) A component already in place when the cancel comes (while its digests are recorded) is recorded as installed, without the digests left and not marked verified, and its staging directory is removed. A queued task is removed from the queue.

**Not beside an image.** The server's image queue and these steps share one lock (`App.exclusive`):
- the conversions (the bf16 cast, `convert_fp8.py`, `convert_lossless.py`, the ConvRot import) and the quarantine of damaged files, for their RAM: the engine's runtime is dropped first, with its pinned RAM cache (up to the RAM budget) and its GPU memory;
- the Triton test, the measure and the compile, which also need the GPU: the runtime is dropped the same way.

The next image builds the runtime again (`rebuild_s`).

Such a step waits (phase `waiting`) until no image is being made or queued. New images wait in the queue until it is done. Downloads run beside images. `POST /api/models/triton`, `/api/models/calibrate` and `/api/models/compile` are refused (409) while an image is being made or queued.

**After a task.** The server re-reads which weights are installed (`Engine.refresh_weights`) and the machine profile (`Engine.reload_machine`: a measure from the page writes a new `profile.json`), or builds the engine if it did not exist yet.

## The planner and the engine see only installed components

- `budget.plan(..., allowed={"dit": kinds, "text": kinds})` plans only those kinds. Without bf16 weights, its `inventory` argument still gives the VAE and the model's shape, built from whatever is installed. A mode with no allowed transformer or text encoder is refused with `needs={"models": mode}`. With `allowed=None` nothing changes: the command line and the tools behave as before.
- `Engine.refresh_weights` reads the installed weights where the engine looks for them (`models.planner_weights`: the snapshot, `--fp8-dir`, `--lossless-dir`, `--convrot-dir`). It builds one inventory per kind, filling a component that is missing in that kind with the installed one, and sets `allowed`. The planner may use `models.PLANNER_KINDS = ("bf16", "lossless", "fp8", "convrot")`; the exact mode may use bf16 and lossless.
- The planner's command line (`python -m zimage_consumer.budget`) reads the installed weights the same way. Its `--convrot-dir` plans ConvRot as if Triton were installed and checked, but only for a directory the engine would use (`models.convrot_component`): a complete import, its config the snapshot's, every file the manager recorded, nothing recorded as damaged. Otherwise it says so on stderr and plans without it. (Found in 0.2.0's third external re-review: with the index and one shard removed, the command still planned `dit=convrot`.)
- A mode without its models is refused before any planning. The reason says how much to download (`download_GB`), from the registry's plan for its pack. The page disables that mode's button, with "Download X GB to enable (Models)".
- **ConvRot** is planned only when Triton is usable (`Registry.usable`, `Engine.triton_ready`):
  - the manager's last check passed with the PyTorch and Triton installed now (below);
  - and this process can compile with it (`triton_setup.usable_here`). PyTorch decides once per process whether Triton is there: `torch._dynamo` asks when it is imported, and building the engine imports it. So a Triton installed from the page while the server runs is used only after a restart. The Triton row then says "Checked. Restart the server to use it", the pack's card says "Restart needed" (`/api/models` reports a pack ready only when the running engine can run its mode, with `restart` set in this case; found in 0.2.0's laptop acceptance, where the card said "Ready"), a performance request is refused with "restart the server to use Triton" when ConvRot is its only transformer, and otherwise it plans without ConvRot. (Found in the release work: without this check, the first ConvRot image after the install failed with PyTorch's `TritonMissing`.)

  A ConvRot image that fails in its compiled blocks (the compile, or a Triton kernel when it first runs; out of memory excepted) takes ConvRot out of the plans for the rest of the process (`Engine.convrot_error`, shown in the Triton row), and is made again once without it. The performance mode then plans what else is installed: the FP8 transformer if installed, otherwise the exact weights (bf16 or DF11), with the step cache and the tiled decode still available. The profiles themselves are in [performance.md](performance.md#profiles).

## Packs today, and what our repository changes

What each mode downloads from an empty models directory, today and once our repository publishes the DF11 and FP8 files:

| Mode | Today (no own repository) | With our repository |
|---|---|---|
| Exact | base, `transformer-bf16`, `text-encoder-bf16`: 32.8 GB down, 20.5 GB on disk | base, `transformer-df11`, `text-encoder-bf16`: about 16.5 GB down and on disk |
| Performance | base, `transformer-convrot`, `text-encoder-bf16`: 14.4 GB down, 14.5 GB on disk, no transformer original | base, `transformer-convrot`, `text-encoder-fp8`: about 10.8 GB |
| Performance extras | `transformer-fp8` (from `transformer-bf16`: 24.6 GB down), `text-encoder-fp8` (from `text-encoder-bf16`) | downloaded as they are: 6.2 and 4.4 GB |

The performance pack no longer needs an original: Comfy-Org's ConvRot file is imported as it is, and the text encoder is Tongyi's bf16. Its two FP8 weights are **extras**: the pack card lists them, the pack does not install them. Until our repository exists they are converted from the originals, so the FP8 transformer, the fallback without Triton, costs the 24.6 GB float32 download. With the repository, the FP8 text encoder replaces the bf16 one in the pack (`models.OURS`, a stub).

## Triton

ConvRot runs through `torch.compile`, whose kernels are Triton's. On Linux, PyTorch's wheels bring Triton. On Windows it is the separate `triton-windows` package, and its version must match PyTorch's.

1. **An explicit click.** "Install" in the panel's ConvRot runtime row (`POST /api/models/triton`). Nothing installs it otherwise.
2. **Pinned to the installed PyTorch.** `triton_setup.PINS` maps the PyTorch minor version to a release: today `2.15 → triton-windows==3.9.0.post30`. A PyTorch without a pin is refused, with the reason. The package goes into the project's environment, through `uv pip install --python <the environment's python>`, or `python -m pip` when uv is not found.
3. **Checked.** A subprocess compiles one small function with `torch.compile` on the GPU and compares it with eager. It is stopped after `triton_setup.TEST_SECONDS` (15 minutes: the first compile on Windows builds Triton's runtime), and that counts as a failed check. The result, with the PyTorch and Triton versions, goes into `.zic-models.json`. Triton counts as available only after a check that passed with the versions installed now. A PyTorch upgrade asks for a new check.
4. **Measured.** After a check that passed, with ConvRot installed and `profile.json` there, the task runs `tools/calibrate.py SNAPSHOT PROFILE --convrot-only` (GPU to itself, same deadline): ConvRot's compiled block at three token counts and the seconds of one compile, cold and from the inductor's cache on disk, into the machine profile. A failed measure is only logged: the planner then uses `budget.CONVROT_BLOCK_RATIO` (0.48 of the bf16 block) and the default compile times.
5. **Compiled.** Then the same task compiles ConvRot's blocks for this GPU, so that the first image does not: [The compile](#the-compile), below.
6. **A clear failure.** If the install or the check fails, the panel shows the error, with what happens instead: "without Triton the performance mode uses the FP8 transformer if installed, otherwise the exact weights". ConvRot is not offered then.
7. **`pyproject.toml` and `uv.lock` are not changed.** Re-locking with the installed uv rewrites the NVIDIA markers of the lock. Two consequences:
   - `uv sync` (exact by default) would remove Triton: `install.bat` now runs `uv sync --inexact`. `uv run` does not remove packages.
   - After an exact sync, the panel finds Triton missing and offers it again.

   A safe way to put Triton in the project, left for later: a dependency group with a Windows marker, locked by the same uv version that made the current lock, and checked by diffing the lock for the NVIDIA markers.

## The compile

ConvRot's blocks run through one compiled graph that serves every image size and prompt ([performance.md](performance.md#the-first-image-pays-the-compile)). Compiled cold, it takes about 8–10 s on the laptop; a process that finds it in the inductor's cache on disk (`models/.zic-compile`) loads it in 1–2 s. The model manager compiles it when the performance mode is installed, so the user's first image, their first contact with the program, only loads it.

- **What runs.** `python -m zimage_consumer.precompile SNAPSHOT PROFILE`, a subprocess with the GPU to itself (the server's runtime dropped, no image beside it), with Triton's deadline. It makes one 512² performance-mode image through the engine, ConvRot forced, not saved: the graph a real image makes, by the same code. Then it calls that graph at the token counts of every size the page offers (512², 768², 1024², 1536², 2048², 3:4, 4:3, 2:3, 3:2, 9:16, 16:9) and of the custom sizes' extremes (256², 256×2048, 2048×256): the noise refiners' count (image tokens) and the main layers' with the shortest (32) and the longest (512) caption, 28 counts. None may compile another graph: if one did, the task fails (exit 3), since the planner prices one graph. Every custom size from 256 to 2048 in steps of 16 lies within the graph's token range, so no size compiles later.
- **When.** As soon as it has its four needs, in whatever order they come: ConvRot installed, Triton checked with this PyTorch, a text encoder the planner may use (its image encodes a prompt) and `profile.json` there. One function says whether it has them, `Manager.compile_blockers` (the list of what is missing, each in a sentence), and everything asks it: the scheduler, Compile now, the panel's row (`compile.ready` and `compile.blockers` in `GET /api/models`) and the command line. The manager asks it again after every task that ends, whatever it installed, repaired, checked or measured, except a compile's own (a failed compile is not run again by itself), and queues the compile as a task of its own when it can run and the record does not say it is compiled here. It is queued once: Compile now meanwhile returns the same task. Alone: "Compile now" in the panel's "Compiled for this GPU" row (`POST /api/models/compile`), or `python -m zimage_consumer models compile`. `python -m zimage_consumer models install` runs the compile's subprocess after any component whenever the compile can run, installed now or before, and lets it answer "already": the command line has not initialised CUDA, so it cannot tell that the GPU changed, and the subprocess can. Otherwise, for the performance pack, it says what is missing. (Found in 0.2.0's external reviews 5 and 6: only Triton's check compiled, then only an install of ConvRot or a measure asked, and the text encoder was not among the needs, so installing it last left the compile to the first image while the panel offered it; and the command line skipped it after a GPU change.)
- **Its record.** `models/.zic-compile/graphs.json` holds the graph's name (`budget.COMPILED_GRAPH`) with the PyTorch and Triton versions it was compiled for, the inductor cache's directory, the graph's cache keys and their files in it, the GPU, the first image's call (for the warm-up at start) and, once the check of every count has passed, `validated`. The compile removes `validated` before its image and writes it only at its end, so a run cancelled, out of memory or failed during its check leaves the graph on disk but the compile unfinished. The panel's row says Compiled only for a finished compile that still holds here; Not compiled without a record; Out of date otherwise: another PyTorch, Triton, GPU or cache directory, a cache cleared since, a record without the warm-up's call (an earlier build), a graph an image compiled on its own, an unfinished compile, or a malformed record (`compile.reason` in `GET /api/models` says which). "Compile now" compiles it again, and `models compile` answers "already" only for a finished compile. A finished compile has one graph from its image, none more from its check, and the graph's files in the inductor's cache: the mark names them (`validated.entries`). The graph's files are those of the keys under which the compiled blocks' own compile looked the graph up (`CompiledBlocks.cache_keys`, from the AOTAutograd and FX graph caches' log), and only those: nothing new or present in the directory stands for them, since another program may share the cache directory (`TORCHINDUCTOR_CACHE_DIR`). The record is trusted only on that evidence (`precompile.load`, which every reader uses: the planner, the warm-up, this panel, the command line, the mark and an image's update, each reading the record once): this PyTorch, Triton and GPU, this build's graph, the cache directory recorded, the graph's keys with files of those keys only, still there. Anything else is out of date, priced as a cold compile, and not warmed up. With `TORCH_COMPILE_DISABLE=1` the image runs eagerly and compiles none, and with the cache disabled it leaves none: both fail (exit 3) instead of showing Compiled. A record whose cache held no entry serves no graph either. Removing the mark changes nothing else: the record keeps the GPU, cache directory and entries it was written with until the compile's image writes its own, so a compile stopped before its image leaves an old record as out of date as it was. One writer at a time: the compile holds a lock file beside the record (`.graphs.lock`) from its first read to its mark, a second compile is refused (exit 4) and an image's update of the record waits 2 s at most for it, then leaves the record to the compile; each writer replaces the file through a temporary file of its own, and the mark is set only if the record is still the one the compile's image wrote. A PyTorch upgrade also asks for a new Triton check, which compiles again at its end. The task's result goes into `.zic-models.json` (`compile`: ok, seconds or the error).
- **The estimate.** The subprocess plans its image first and reports the planned seconds, plus the check's; the page shows "N s of about M s" from then, "about a minute" before.
- **Cancel and failure.** Cancel stops the subprocess; the inductor's cache keeps what was written, and the next run starts over from it. Stopping the server does the same for the task running then, whichever way it is stopped (Ctrl+C, SIGTERM or SIGHUP on POSIX, its console window closed on Windows, an error): the queued tasks are dropped, the running one is cancelled, its subprocess and every process it started are stopped, and the server waits for the manager's worker before it exits (a compile left running kept the GPU and wrote the shared cache after the server had exited). `models` on the command line stops its manager the same way. Every tool runs as a `downloads.ProcessTree`: a process group of its own on POSIX, led by `process_guard.py`, which ends the group if the server dies even by SIGKILL; a Job Object on Windows, which the system closes with the server's last handle. Stopping a tool watches its whole group, not only its first process, through the grace period (20 s), then kills what is left, and it is done however the tool ends. If the compile fails, Triton stays checked and ConvRot stays usable: the panel says that its first image compiles instead, about 10 s more, and offers to compile again.
- **Measured.** From an empty cache: 46.8 s on the laptop (its estimate said 45.9 s), 28.2 s on the VAST. A server started after it loads the graph at its first image in 2.9–3.7 s on the laptop (1.6 s on the VAST), and compiles nothing after that, at any size or prompt length ([evidence/prompt-graphs](evidence/prompt-graphs/README.md#the-compile-at-install-time)).

## Calibration

`tools/calibrate.py` measures the disk by reading a transformer's files, and the real image it runs uses the exact mode. So it runs after the first download:
- the panel's "This computer" row offers "Measure now" once a transformer is installed (`POST /api/models/calibrate`);
- the disk is measured on the bf16 transformer, or on the installed one (`--disk-dir`, new): the speed of the disk does not depend on the files' format. Without `--disk-dir`, `tools/calibrate.py` finds the installed transformer itself, in the manager's order: bf16, FP8, ConvRot, DF11 (`calibrate.disk_directory`); the profile's `measured.disk_weights` says which, and with none installed it stops before measuring anything, asking for `--disk-dir`. (Found in 0.2.0's external re-review: run by hand with DF11 only, it read the snapshot's bf16 directory, which had no blocks, and stopped on `max() iterable argument is empty`.);
- without the bf16 transformer or the bf16 text encoder it runs `--quick`: no real image; the process RAM and the per-step overheads keep their defaults. The real image runs `tools/capture.py` in the exact mode on the snapshot's bf16 weights, and its inventory reads them too. So with DF11 as the only transformer (the exact mode runs) the measure is the quick one, and `tools/calibrate.py` run by hand falls back to it the same way, saying so (`full_probe_missing`). (Found in 0.2.0's external review: the manager passed DF11 to `--disk-dir` only and chose the full measure, whose image then opened the missing bf16 transformer, so a computer without a profile could not finish its setup.)
- ConvRot's probe is optional. When Triton imports but ConvRot's block fails to compile or run, the measure prints the error and goes on: the profile is written with the other measures, ConvRot keeps its defaults (`budget.CONVROT_BLOCK_RATIO` of the bf16 block and the default compile times), and the error is kept in the profile's `measured.convrot_error`. With `--convrot-only` (the Triton task's measure) the profile is left as it was and the error is the task's log. (Found in 0.2.0's external re-review: the general Measure stopped on the probe's error before writing `profile.json`, and without it the server stayed in setup mode even with healthy bf16 weights.)

The engine is built when the base files and `profile.json` are there. Until then the server answers in setup mode. `/api/info` says `setup: true`, plans are refused with "the models are not installed yet", and the page opens on the Models panel.

## API

| Request | Answer |
|---|---|
| `GET /api/models` | every component's state and sizes, the packs (ready, plan, download, disk at most and after), the running task (phase, file, bytes, speed, time left, the compile's estimate, log), Triton, the compile (`compiled`, `missing` or `stale`, with its `reason`; whether it is needed), whether `profile.json` exists, free disk, and the engine (ready, building, error, modes) |
| `POST /api/models/install` `{target}` | `{task}`; 409 when there is nothing to do, or not enough disk |
| `POST /api/models/cancel` `{task?}` | `{cancelled}` |
| `POST /api/models/verify` `{component}` | `{task}` |
| `POST /api/models/triton` | `{task}` |
| `POST /api/models/calibrate` | `{task}` |
| `POST /api/models/compile` | `{task}`; 409 without ConvRot, a checked Triton or `profile.json` |

The same rules as the rest of the API apply: the host checked, JSON bodies. In addition, the `POST /api/models/*` requests are answered only when the server listens on the loopback address (the default). With `--host` set to another address they are refused (403), because they download about 40 GB, run `pip install` and use the GPU, and without a loopback address the host is not checked. `GET /api/models` still answers. A token printed at start was the alternative; the simpler rule was chosen because the models are installed once, from the computer itself.

## Command line

```sh
uv run python -m zimage_consumer models list
uv run python -m zimage_consumer models install pack:exact      # or a component id
uv run python -m zimage_consumer models verify transformer-bf16
uv run python -m zimage_consumer models compile                 # ConvRot's blocks, for this GPU (once Triton is checked)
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
  - ConvRot is planned only once Triton is checked;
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
- **After the branch's review:**
  - the disk check counts the components of the tasks queued before (a task that would fit alone is refused), and runs again when a task starts (a task whose disk filled meanwhile fails without writing);
  - a cancel while a made component's digests are recorded is a cancel, the component stays installed (recorded, not marked verified) and its staging is removed; a cancel during a verify is a cancel too;
  - a file with no digest anywhere is said ("cannot check") and not marked verified;
  - FP8 and DF11 directories made by `tools/convert_fp8.py` and `tools/convert_lossless.py`, run on a small synthetic transformer, verify against their markers' tensor digests; one changed byte is found; a marker without digests cannot check;
  - a tool that runs past its deadline is stopped; the Triton check gets `TEST_SECONDS` and the GPU to itself, and a timeout is recorded as a failed check;
  - a cast that fails midway, or a shard without a pinned digest and of the wrong size, leaves no `*.zic-new` file; the cast runs inside `exclusive`, with the runtime dropped;
  - `calibrate` and `triton` are refused (409) while an image is being made; `App.exclusive` waits for the image, frees the engine's GPU memory, holds new images in the queue, and stops waiting on cancel;
  - after a task the engine reads the machine profile again (`Engine.reload_machine`);
  - with the server bound beyond loopback, `POST /api/models/*` is refused (403) and `GET /api/models` still answers.
- **After 0.2.0's review:**
  - a failed Verify records the component as damaged, quarantines the bad file and says that Install repairs it; a damaged component is partial, its pack not ready, and the planner's weights leave it out; Install makes the file again and clears the record; a record whose move failed is quarantined by the next Install;
  - the cast streams tensor by tensor and gives the same bytes as `safetensors.save_file`; it runs as a subprocess; the conversions, the import, the quarantine, the Triton test and the measure drop the runtime first;
  - a second manager waits for a component's lock; the staging of available components is removed at start and after a task, a resumable partial kept; the retry count resets after progress; a placed file of the wrong size is refused; stopping a tool stops its process tree; a file not hashed is not marked verified;
  - without uv and without pip the Triton install says so instead of failing in pip.
- **After 0.2.0's external review** ([tests/test_models_review.py](../tests/test_models_review.py)):
  - a bf16 shard whose header is damaged, its length kept, makes the component partial; Resume downloads that shard alone, for the cast and for the text encoder, and a kept file is hashed before it is kept;
  - an update of `.zic-models.json` that read the record before another one wrote keeps the other's; two processes recording different components 60 times each keep every entry; a cast keeps what another manager recorded in `CONVERSION.json` while its shard was cast;
  - Cancel during a real cast subprocess, stopped at its second tensor, leaves none of its files beside the shards and keeps the float32 download; Resume casts it without a request for it;
  - with the first two bf16 shards in place, a resume of the real `transformer-bf16` needs 7.01 GB and the reserve: refused one byte short of it, accepted with 10 GB free; a file in place but not recorded as done counts again;
  - with DF11 and the bf16 text encoder only, the manager's Measure asks for `--quick` and reads DF11 for the disk; `tools/calibrate.py` run with those arguments, its GPU measures replaced, writes a new profile without opening the bf16 transformer; run alone it finds the bf16 transformer missing;
  - ConvRot installed through the real import of a small Comfy-format file records its `config.json` and index; without the config it is partial and the engine leaves it out without failing; Install writes it again with no download, and the engine's ConvRot inventory builds again; a changed config or index is found by Verify and repaired; without recorded digests they are checked against the snapshot's config and the shards' headers.
- **After the re-review of 0.2.0** (`tests/test_models_rereview.py`; the first test of each class is the reviewer's own, failing on 85d144a):
  - a text-encoder shard damaged in place, with exactly the reserve free: Repair fails with no HTTP request and the shard moved aside, then succeeds with the room for that shard; a bf16 shard needs its float32 download and its cast (refused one byte short); two damaged bf16 shards need the first cast beside the second shard's download and cast; the catalog's first shard needs 14,960,551,472 bytes;
  - a damaged ConvRot shard with the config removed: the local repair falls back on the import, every recorded digest is that of the file on the disk, and Verify passes;
  - the config or the index alone is repaired with 10 kB free (the plan is priced at their recorded sizes, the whole import when a shard is missing); the fallback with 10 kB free fails before any request or staged file, with the records unchanged, and succeeds with the room;
  - [tests/test_copy_configs.py](../tests/test_copy_configs.py): DF11 and FP8 copies of a tiny two-layer transformer and text encoder made by the real converters, with and without the bf16 shards: a config that is empty, or whose `n_layers` (`num_hidden_layers`) goes from 2 to 1, is not available, fails Verify, is not planned or offered by the engine, and the runtime refuses it before CUDA; Repair writes a managed copy's config again with no conversion and no download, and the exact pack repairs it rather than download the original; ConvRot's config with another layer count is refused without a record;
  - [tests/test_convrot_staging.py](../tests/test_convrot_staging.py): a byte changed in ConvRot's staged checkpoint after an interrupted task is downloaded again and the shards match a clean import; the staged Hub index likewise; the resume is accepted with 1,600,000 bytes free and no request; a staged file found wrong is priced again; a bf16 shard or a base config changed in place is not converted; `--convrot-dir` does not plan an incomplete ConvRot, one whose config differs, or one recorded as damaged;
  - with the index and one shard removed, or the index alone, the planner does not offer ConvRot; without the manager's record the marker's tensors decide, and a missing config still leaves it out; a config that is empty, lacks `n_refiner_layers` or has it as a string leaves ConvRot unavailable and partial, the engine builds without it, and Install writes the config again with no download, with or without a record.

## Not done here

- Our Hugging Face repository: creating it and uploading need the user's go. Its URL and pinned digests are stubs.
- Removing a component from the panel. The manager deletes nothing installed.
- Comfy-Org's repository revision is `main`, pinned by the file's SHA-256 only: a changed file is refused, not used.
- The real download of the performance pack (14.4 GB, from the page's API into an empty models directory) ran on the laptop in 0.2.0's release work (docs/performance.md#profiles), followed by the Triton install, check and measure. It found one bug, fixed: the Hub's transformer index is staged in a subfolder that did not exist yet. The exact pack's real download (three float32 shards cast to bf16, 406 s) ran through the page in the laptop's clean-clone acceptance ([evidence/acceptance/r4-laptop](evidence/acceptance/r4-laptop/README.md)), with both packs, the FP8 transformer and the Triton install.
