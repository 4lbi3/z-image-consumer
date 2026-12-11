# The warm-up at start

The server calls ConvRot's compiled graph once in the background after its planner is ready, with zero inputs laid out as the first image's call that `graphs.json` records (`call`: shapes, strides, dtypes, the Parameter type, `requires_grad` and the inference flag). The mechanism is in [performance.md](../../performance.md#the-warm-up-at-start).

`tools/prompt_graphs_check.py` makes images in one process, one JSON line each: the time, the phases, dynamo's new graphs and recompiles at the image, the inductor's compiles, the peaks and the pixels' SHA-256. With `--warm` the warm-up runs first on its own thread and writes its own line (its wall time and the graphs it loaded); with `--overlap` the first image is asked for while it runs. No prompt or path is written. The prompts of `--sequence` are the corpus's, cut to the token counts given.

## On the VAST (RTX 3060 12 GB, 6 GiB card emulated), 4 / 6 GiB, 1024²

Each run is a new process; the inductor's cache on disk was filled once before (`record`: the first image compiled the graph and recorded the call, [graphs.json](vast/graphs.json)).

| Run | Warm-up | First image | Its new graphs | Later images | Pixels |
|---|---|---|---|---|---|
| [nowarm-4-6](vast/nowarm-4-6.jsonl): no warm-up | | 19.29 s | 1 | 12.39–13.42 s | |
| [warm-4-6](vast/warm-4-6.jsonl) | 3.06 s, 1 graph | 16.51 s | 0 | 12.37–13.37 s | the same 6 as nowarm |
| [overlap-4-6](vast/overlap-4-6.jsonl): asked for during the warm-up | 3.11 s | 19.57 s, the wait included | 1 (loaded by the warm-up while it waited) | 12.42–13.47 s | the same 6 |
| [warm-5.5-8](vast/warm-5.5-8.jsonl), 5.5 / 8 GiB, 1184×896 first | 3.10 s | 19.30 s | 0 | 11.22–12.94 s | |

- **The first image after a warm-up compiles and loads nothing:** dynamo counts no new graph at it, and step 1 takes 2.9 s instead of 5.5 s. Its remaining extra time over a warm image (about 4 s) is the runtime's build (1.2 s) and the first fill of the RAM cache (it reads 3.3 GB more from the disk); both are in its plan.
- **An image asked for during the warm-up waits for it** (the engine's lock): one graph loaded once, never a second compile, and the same pixels.
- [warm2-4-6](vast/warm2-4-6.jsonl): an experiment that also ran the context refiner's eager path in the warm-up. The first image took the same 16.51 s, so it was dropped.

## A fresh install on the VAST

The inductor's cache moved aside (an empty `.zic-compile`, as after installing the performance mode), then the install-time compile as `models compile` runs it ([compile](vast/fresh/compile.jsonl)): 24.5 s, the graph compiled in 6.3 s, 28 token counts checked with 0 more compiles, and the call recorded in `graphs.json`. Then two server starts ([server_check.py](server_check.py), the GPU not capped, budgets 4 / 6 GiB), two 1024² images each:

| Start | Warm-up (page events) | First image | Second image |
|---|---|---|---|
| [the first after the compile](vast/fresh/start1.jsonl) | 5.25 → 8.23 s after the start | 17.2 s (planned 18.6, no graph start priced) | 13.1 s |
| [a restart](vast/fresh/start2.jsonl) | 5.26 → 8.23 s | 17.2 s | 13.2 s |

The first start after installing warms up: the compile's own image records the call. Both starts gave the same pixels. The cache was put back after.

## On the laptop (RTX 3060 Laptop 6 GB, Windows 11)

[server_check.py](server_check.py) starts the real server (`python -m zimage_consumer serve`, on a spare port), follows its page events (ready, warming up), asks for 1024² images at 4 / 6 GiB in the performance mode through `/api/generate`, and reads each PNG's own record. With `--during` it asks for the first while the page shows the warm-up.

[server-first](laptop/server-first.jsonl): the first start after an upgrade. The laptop's `graphs.json` came from the install-time compile of the earlier code and has no `call`, so the server did not warm up (correctly: nothing to lay the inputs out from), and the first image recorded the call:

| Image | Planned | Taken (request to PNG) |
|---|---|---|
| cat-1024-s42, first | 25.6 s, 4.5 s for the graph | 22.8 s |
| hanfu-1024-s42 | 15.5 s | 15.4 s |
| portrait-1024-s42 | 15.3 s | 15.4 s |
| landscape-1024-s42 | 15.3 s | 15.3 s |

The first image took 7.4 s more than the warm ones: the README's "+7 s" without the warm-up.

Then, with the same `.zic-compile` (restored after), `models compile` as it runs it (`python -m zimage_consumer.precompile`, [compile](laptop/compile.jsonl)): the graph was in the cache but the call was not, so it ran its image again instead of answering "already" (26.9 s, the graph loaded, 28 token counts checked, 0 compiles), and recorded the call. Two server starts followed, two 1024² images each at 4 / 6:

| Start | Warm-up (page events) | First image | Second image |
|---|---|---|---|
| [first after the compile](laptop/after-compile-start1.jsonl) | 9.05 → 13.36 s after the start | 18.0 s (planned 21.1, no graph start priced) | 15.1 s |
| [a restart](laptop/after-compile-start2.jsonl) | 9.00 → 13.25 s | 18.3 s | 15.3 s |

The first image after the warm-up took 2.9–3.2 s more than a warm one, against 7.4 s without it; the rest is the runtime's build (0.7 s) and the first fill of the RAM cache. The pixels were the same as without the warm-up (cat-1024-s42 `f54e1312…`, hanfu-1024-s42 `4e6c03f5…`). Working set at most 5.61 GiB, private 5.41, VRAM 2.35 GiB.
