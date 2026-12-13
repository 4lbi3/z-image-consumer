# Command line and web UI

Both run images through `zimage_consumer/engine.py`, which does for each request what `tools/capture.py` does for each corpus item, without recording tensors:

1. `budget.plan` chooses the configuration for the VRAM and RAM budgets, among the weights that are installed. In both modes it may choose the DF11 compressed weights (`lossless`, the same bits as bf16) when they are faster. In the performance mode it also chooses the profile: the transformer (bf16, DF11, FP8, or ConvRot's int8 run through `torch.compile` once Triton is checked), the text encoder (bf16, DF11 or FP8), the step cache (step 7 reuses step 6's residual, one image at a time) and the tiled decode ([performance.md](performance.md#profiles)).
2. The runtime is built on the first image. It is built again only when the plan needs other weights: another kind (bf16, DF11, FP8, ConvRot) for the transformer or the text encoder, and always for an exact image after lossy weights (FP8 or ConvRot). The planner prices that rebuild. A new VRAM budget is applied without a rebuild (`ConsumerRuntime.set_vram_budget`), and so are the step cache (`set_step_cache`), the decode and the streaming slots; the RAM cache is resized to the plan's (`configure_cache`).
3. The unmodified diffusers `ZImagePipeline` runs on it with the original's settings: bf16, 8 steps, guidance 0, a CUDA generator seeded per image.

The runtime stays loaded between images, so its RAM cache and prompt cache serve the next ones. The planner knows what they hold: the second image of the same prompt is planned, and runs, faster.

## Command line

```sh
uv run python -m zimage_consumer generate "a red fox in fresh snow at dawn" --size 1024x1024 --seed 42 43 44
uv run python -m zimage_consumer generate --prompt-file prompt.txt --vram 4 --ram 6 --mode performance
uv run python -m zimage_consumer generate "..." --size 2048x2048 --plan-only   # the plan, nothing runs
```

- `--vram` and `--ram` are budgets for the whole process: GiB of VRAM, CUDA context included, and GiB of RAM. Without them the budgets are what the GPU and the RAM have free now, less a margin. What other programs hold on the GPU is read from CUDA on Linux, and from the driver's own count (`nvidia-smi`) on Windows, where CUDA does not see other processes.
- `--machine` is the machine profile from `tools/calibrate.py` (default `profile.json`).
- `--snapshot` is the weights directory (default `models/Z-Image-Turbo`). With another name, or with `--fp8-dir`, `--lossless-dir` or `--convrot-dir` outside the default layout, `serve` turns the Models panel's installs off ([models.md](models.md)).
- In the performance mode, `generate` says when neither ConvRot (with a checked Triton) nor the FP8 transformer can be used: the mode can then only choose the step cache and the tiled decode.
- The PNGs go to `outputs/` (`--out`).

Each PNG carries its request and result in a text chunk named `z-image-consumer`: prompt, size, seed, budgets, mode, the profile that ran, whether it is exact, measured and planned seconds, and the SHA-256 of the RGB pixels. The pixel hash is the `image.rgb8` signature of `tools/capture.py`, so an image can be checked against any recorded run, whatever its PNG metadata.

The page shows less of it than the PNG holds: a job's result and the gallery (`GET /api/history`) carry the request, the profile, whether it is exact, the pixel hash, `seconds.total` and the planned seconds, read against a fixed schema (`server.public_metadata`). When a ConvRot image fails and is made again without ConvRot, `seconds.total` is the whole request, both attempts included, and the planned seconds are the retry's plan; each attempt's phases and the memory peaks of both are in the PNG only ([performance.md](performance.md#triton-and-without-it)).

## Web UI

```sh
uv run python -m zimage_consumer serve --open
```

The page is at http://127.0.0.1:7860. It is one HTML file (`zimage_consumer/ui/index.html`) served by the Python standard library: there is no new dependency, and nothing is loaded from the internet.

The request panel on the left is short: everything needed for an image is visible at once on the laptop's screen (1920×1080 at 125% or 150%), with no scrolling; in the image tab, at 150%, the budget line and Advanced settings are reached by scrolling. The technical details are under **Advanced settings**, closed by default.

![The page: the compact request panel](images/ui-page.png)

The main panel:

- **Tabs.** *Text to image* and *Image to image* (the arrow keys move between them). They share one form; each keeps its own width and height as typed, also one that is not valid, and the page remembers the tab open. The image tab adds the input image and *How much to change* above the prompt, and only it sends them: with no image it plans and generates nothing. The image stays there while the other tab is open. An image dropped or pasted on the page, or *Start from this image*, opens the image tab; *Use these settings* opens the tab of its result. A new image chosen replaces the one before at once: until the server has it, after a failed upload, or after a reload meanwhile, the image tab has none. An image still loading, or the image tab's plan, does not hold up *Text to image*. Changing tab is a new revision of the request, as any other input ([Image to image](img2img.md)).
- **Prompt.** Ctrl+Enter generates, from anywhere on the page but the Models panel.
- **Mode.** Exact or performance, with one line on what each gives. When a mode's models are missing, the line says what to install instead.
- **Size.** Presets for common sizes and aspect ratios; *Custom* opens Advanced settings at the width and height. The size chosen is shown with its megapixels.
- **Budget line.** The budget preset and its values, for example *Budget: Balanced · VRAM 4.0 · RAM 6.0 GiB*. Clicking it opens Advanced settings at the budget. When the preset leaves memory unused and the planner predicts that the *Fastest* preset saves at least 10% and 3 s, a small *Fastest: ≈ N s* button beside it switches to it.
- **Estimated time** and **Generate**, pinned at the bottom of the panel, so they stay visible when Advanced settings is open or the window is short. The estimate is the planner's, before anything runs: the time, its range when it is wide, and one tag: *Bit-exact* or *Approximate* (the performance mode chose lossy weights, the step cache or the tiled decode), plus *incl. N s one-time compile* when the plan compiles or loads ConvRot's blocks (the first ConvRot image of a server start). While the server warms ConvRot's graph up after it starts, the budget's heading says "warming up ConvRot…"; when the warm-up ends, the page plans again, so the estimate no longer counts the graph's start. When the request does not fit, the estimate says why, with a button that sets the budget it needs (that budget is then *Custom*): the least this size needs, rounded up to the slider's step, or, when the budget asks for more VRAM than the GPU has free, what is free, rounded down; when the mode's models are missing, a button opens Models. Generate, and Ctrl+Enter, follow one rule: they send the request only when the plan on screen answers exactly the inputs as they are and nothing that can change the request or its admission is still on its way (the last plan asked, a preset's read of the free memory; the comparison with *Fastest* is only a suggestion and is not waited for). Every input is a new revision of the request: the prompt (each keystroke), the size, the mode, a slider, a preset chosen (the one already on too), the fix button, *Use these settings*, and a budget *Lightest* follows. After one, the estimate says *Planning…* and Generate waits for the plan of that revision: about 120 ms after the last keystroke, plus the plan's answer (for *Fastest* and *Balanced* the free memory is read first; *Lightest* takes two or three plans). An answer asked for an older revision is dropped before it moves anything, the minimum included. A width, height or seed typed and not yet left is taken when Generate is pressed: a new size then waits for its plan. Nothing the page draws again writes over what is being typed, and a field that is not valid (a size off the grid of 16, a seed past 2^63 - 1) is said and marked, and stops Generate: nothing is sent in its place. A budget replaced while *Fastest* or *Balanced* reads the free memory (another preset, a slider, the fix, *Use these settings*) drops that read; a read that fails leaves the budget on screen, as *Custom*. Each tab keeps its own copy of its settings in its session storage, and when the page is left or hidden (it loads again, F5, the tab closed, or hidden and later discarded by the browser) it first takes the fields, each on its own, into that copy; every save of the copy keeps the fields that are not valid as typed (an answer saved while the tab is hidden too). A load of the tab comes back as it was, even when every open tab loads again on the same event, and with what was typed while the reload was on its way: a field that is not valid comes back as typed, still marked (Advanced settings opened to show it), and still stops Generate. A new tab starts from the settings the tabs save. The browser's storage never stops the page: a value that cannot be read (damaged, edited by hand) counts as none, a saved preset the page does not know keeps a saved budget as *Custom*, and a write the browser refuses (its storage full or blocked) is left out, with the older value it would have replaced. The seed changes no plan. The page also plans again when the server's answer for the same inputs may have changed: the warm-up over, an image finished, failed or refused, a task of Models over or the engine refreshed; and it loads again when its events come back after they were lost (the server may have restarted). (External reviews 5 and 6: *Lightest* chosen, or chosen again, and Generate pressed at once sent the previous budget; a prompt edited with its plan on the way was sent under the plan of the text before.)

**Advanced settings** (its open or closed state is remembered in the browser):

![The request panel with Advanced settings open](images/ui-advanced.png)

- **Seed**, with the dice for a random one, and *New random seed for each image*: checked, a new seed is drawn at once and after each image, so the seed shown is always the one the next image takes.
- **Custom size**: any multiple of 16 from 256 to 2048.
- **Budget.** The presets, and the two sliders, VRAM and RAM, for the whole process. Under each slider: the device's total, the RAM available now, and the least this size needs; the part of each track below that least is red. Moving a slider makes the budget *Custom*. The sliders and the presets take input once the page has its server's first answer and has set the budget.
  - *Fastest*: all the VRAM and RAM free now, less a margin (`/api/defaults`, read again when the preset is chosen and when the page loads): the fastest plan.
  - *Balanced*, the default: leaves room for other programs. Up to two thirds of the GPU (at least 4 GiB) and a third of the RAM (at least 6 GiB), never more than *Fastest* gives. On the laptop (6 GB GPU, 16 GB RAM) that is 4.0 GiB of VRAM and 6.0 GiB of RAM.
  - *Lightest*: the smallest budgets that fit this size and mode, which it follows when they change. `/api/plan` gives the minimum VRAM and RAM unrounded (`minimum`, and a refusal's `needs`), and the page rounds them up to the sliders' steps (0.1 GiB of VRAM, then, after a new plan, 0.5 GiB of RAM), so the preset always fits. (Found in 0.2.0's external re-review, when this preset was called *Least*: rounded to two decimals, a minimum of 2.3049 GiB at 1008² became 2.30, the slider took 2.3, and the plan then asked for 2.4; so at 1312² and 1648². `tests/test_runtime_rereview.py` applies the preset through `/api/plan` at those sizes and at 1024².)
  - *Custom*: set by hand, kept as it is. Choosing it keeps the budget on screen and opens the sliders; a preset still reading the free memory then stops there.

  The page remembers the preset by its name, so *Fastest* and *Balanced* follow the memory free when the page opens. A *Custom* budget is kept as it is: at most lowered to the sliders' ends on another computer, never raised. The budgets saved by the page before 0.2.0, two values without a preset, are *Custom*. Before the models are installed and this computer measured (setup mode) the server knows no totals, and the sliders are drawn with placeholders (6 GiB of VRAM, 16 GiB of RAM): a saved budget is then neither lowered nor saved; the page loads again with the measured totals once the engine starts. *Use these settings* on an image sets its budgets as *Custom*, even when they match a preset's now: *Fastest* and *Balanced* follow the free memory at every load, so only a click on one of them gives its name to the budget.
  *Fastest* and *Balanced* read the free memory from the server first; a slider moved or another preset chosen meanwhile wins, and the late answer is dropped.
- **Plan.** The planner's whole answer, updated as the settings change:
  - the estimated time, split into phases (runtime, compile, prompt, resident blocks, the 8 steps, decode);
  - *Bit-exact* or *Approximate*, and whether the steps are compute-bound or disk-bound;
  - the VRAM and RAM peaks against the budgets, with the RAM cache's share;
  - what stays where: transformer blocks resident on the GPU, streaming slots, the RAM cache;
  - in the performance mode, the chosen profile (transformer, text encoder, steps, decode) and what it gives up.
- **This computer.** The GPU, and that the times come from this computer's measured profile. The profile's name, which `tools/calibrate.py` takes from the computer's name, is only in this line's tooltip: the page shows no computer name, so screenshots do not carry it.

The rest of the page:

- **Progress.** The current phase, the denoising steps, and elapsed time against the estimate. An image can be cancelled between two steps. Further requests wait in a queue: while an image runs, Generate reads *Queue another*, and the line under it counts the queue. When ConvRot fails in its compiled blocks, ConvRot stays off until the server restarts. If another transformer is installed, the image says so ("ConvRot failed here: planning again without it") and starts over once without ConvRot. With the performance pack alone, the image is refused with ConvRot's error and what helps: another transformer from Models, or a restart to try ConvRot again ([performance.md](performance.md#triton-and-without-it)).
- **Models.** When ConvRot's compiled blocks are out of date, the panel's row says why, as the server gives it (another PyTorch or Triton, a cache cleared, a check that did not finish, an earlier build's record). The Models panel downloads, verifies and repairs the weights per mode, and installs Triton ([models.md](models.md)). A component a Verify found damaged is no longer used and shows "Repair". When the page loses the server, the panel keeps its last state and says "Lost contact with the server".
- **Results.** Each image appears with its measured and planned time, the profile, and the pixel hash (click to copy). *Use these settings* puts its request back in the form: prompt, size, seed, mode, and the budgets in Advanced settings. A strip shows all the PNGs of the output directory.

On a window narrower than 900 px the panel goes above the image, and the estimate with Generate stays pinned at the bottom of the window.

### Looking at the page without a GPU

`tools/ui_preview.py` serves the page with the planner only: the real server and planner, the synthetic inventories of the tests (`tests/data`: bf16, DF11, FP8 and ConvRot all installed) and the laptop's calibrated profile. It imports no CUDA and holds no weights, so it runs beside a server that is making images. The VRAM and RAM free are given (`--vram-free`, `--ram-available`, `--ram-total`); Generate is refused.

```sh
uv run python tools/ui_preview.py --port 7861 --out outputs
```

`tools/ui_screenshots.py --outputs DIR` takes the two screenshots above through it, with headless Chrome or Edge and the laptop's numbers. The page then names the profile `laptop` and the GPU's model only.

The server listens on 127.0.0.1 only, unless `--host` says otherwise. It answers only requests that name it as host (against DNS rebinding), and its POSTs must carry JSON, which a form on another site cannot send.

### API

| Request | Answer |
|---|---|
| `GET /api/info` | GPU, machine profile's name, default budgets, sizes |
| `GET /api/defaults` | the budgets free now: VRAM other programs do not use, RAM available, each less a margin |
| `POST /api/plan` `{prompt, width, height, vram_gib, ram_gib, mode}` | the plan, or the refusal with what it needs; and the minimum VRAM and RAM for the request |
| `POST /api/generate` (the same, plus `seed`) | `{job}` |
| `POST /api/cancel` `{job}` | cancels it, running or queued |
| `GET /api/events` | server-sent events: the whole state at every change |
| `GET /api/history` | the PNGs of the output directory, newest first, with their metadata |
| `GET /outputs/NAME[?thumb=1]` | a PNG, or a JPEG thumbnail |
| `GET /api/models` | every component's state, the packs, the running task's progress ([models.md](models.md)) |
| `POST /api/models/install` `{target}` | `{task}`: installs a component id, or `pack:exact` / `pack:performance` |
| `POST /api/models/cancel` `{task?}` | cancels it (partial downloads are kept, to resume) |
| `POST /api/models/verify` `{component}` | `{task}`: hashes its files |
| `POST /api/models/triton` `{}` | `{task}`: installs and checks Triton (ConvRot) |
| `POST /api/models/calibrate` `{}` | `{task}`: measures this computer (`tools/calibrate.py`) |

The `POST /api/models/*` requests are answered only when the server listens on the loopback address (the default).

## Checked on the laptop

RTX 3060 Laptop 6 GB, the `hanfu-1024-s42` item of the corpus, whose exact laptop runs all have pixels `1f2f553fe7cf6912…`:

| Through | Sequence in one process | Pixels |
|---|---|---|
| `Engine` | exact 5.8/9 GiB, then performance 5.8/4, then exact 5.8/9, then exact 4.5/9 (new VRAM budget, same runtime) | all four `1f2f553f…` |
| the web UI | an image cancelled at step 3, then the same item | `1f2f553f…` |
| the command line | a new process | `1f2f553f…` |

In the second image the performance mode kept the bf16 weights it had loaded. A switch to FP8 costs a rebuild and empty caches, and with those priced in the saving was too small for the loss (`LOSS_PRICE`). In a new process the same request chooses FP8 for the transformer and the text encoder, as in [performance.md](performance.md).
