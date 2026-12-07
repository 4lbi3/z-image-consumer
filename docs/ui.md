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

- **Prompt, size, seed.** The sizes are multiples of 16 from 256 to 2048, with presets for common aspect ratios. The seed can be drawn anew for each image.
- **Mode.** Exact or performance.
- **Budget.** Two sliders, VRAM and RAM. The part of each track below the minimum for the chosen size is red.
  - *All free*: what is free now, less a margin, read again when the button is pressed.
  - *Light*: at most 4 GiB of VRAM and 6 GiB of RAM.
  - *Least*: the smallest budgets that fit this size. `/api/plan` gives the minimum VRAM and RAM unrounded (`minimum`, and a refusal's `needs`), and the page rounds them up to the sliders' steps (0.1 GiB of VRAM, then, after a new plan, 0.5 GiB of RAM), so the preset always fits. (Found in 0.2.0's external re-review: rounded to two decimals, a minimum of 2.3049 GiB at 1008² became 2.30, the slider took 2.3, and the plan then asked for 2.4; so at 1312² and 1648². `tests/test_runtime_rereview.py` applies the preset through `/api/plan` at those sizes and at 1024².)
- **Plan.** The planner answers while the sliders move. It shows:
  - the estimated time, split into phases;
  - whether the image will be bit-exact;
  - whether the steps are disk-bound or compute-bound;
  - the VRAM and RAM peaks against the budgets, with the RAM cache share;
  - in the performance mode, the chosen profile.

  When a request does not fit, the page says why, with a button that sets the budget it needs.
- **Progress.** The current phase, the denoising steps, and elapsed time against the estimate. An image can be cancelled between two steps. Further requests wait in a queue. When ConvRot fails in its compiled blocks, ConvRot stays off until the server restarts. If another transformer is installed, the image says so ("ConvRot failed here: planning again without it") and starts over once without ConvRot. With the performance pack alone, the image is refused with ConvRot's error and what helps: another transformer from Models, or a restart to try ConvRot again ([performance.md](performance.md#triton-and-without-it)).
- **Models.** The Models panel downloads, verifies and repairs the weights per mode, and installs Triton ([models.md](models.md)). A component a Verify found damaged is no longer used and shows "Repair". When the page loses the server, the panel keeps its last state and says "Lost contact with the server".
- **Results.** Each image appears with its measured and planned time, the profile, and the pixel hash (click to copy). *Use these settings* puts its request back in the controls. A strip shows all the PNGs of the output directory.

The server listens on 127.0.0.1 only, unless `--host` says otherwise. It answers only requests that name it as host (against DNS rebinding), and its POSTs must carry JSON, which a form on another site cannot send.

### API

| Request | Answer |
|---|---|
| `GET /api/info` | GPU, machine profile, default budgets, sizes |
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
