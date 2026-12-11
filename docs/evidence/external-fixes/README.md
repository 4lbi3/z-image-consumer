# External review of 0.2.0: runtime, DF11 and planner fixes on the laptop

These checks ran on 2026-12-07 on the laptop: an RTX 3060 Laptop 6 GB with Windows 11. They used the main checkout's `.venv`, with torch 2.15.0+cu132 and triton-windows 3.9.0.post30. They cover items 2, 3, 5, 9, 10 and 12 of the external review, and its note on the measurement window. The model manager's items (1, 4, 6, 7, 8, 11) are fixed on another branch.

The code is the fixes' branch, after commit 73a0f5e. Each fix has a regression test that fails on the candidate (e59ed15) and passes after its commit.

**Paths and names.** The JSON logs show no path. [unittest.txt](unittest.txt) keeps the paths of its tracebacks and warnings (the checkout under `C:\dev\tools`, Python's install), with `SCRATCH` for a temporary directory and `user` for the Windows user name. The machine profiles are not published, because their `name` is the host name.

## Results

| Check | Result |
|---|---|
| Unit suite: `.venv/Scripts/python.exe -m unittest discover -s tests` | **403 tests, OK**, 5 skipped, 201 s ([unittest.txt](unittest.txt)) |
| DF11 start error, on the code before the fix (e59ed15) | Each failed start leaves one `weight-loader` thread and about 1.2 GiB of allocated VRAM. After two failures: 2 threads and 2366 MiB ([gpu-check-before-fix.jsonl](gpu-check-before-fix.jsonl)) |
| DF11 start error with the fix: a read error injected on `dit.base`, then on the third resident block (`dit.layers.6`) | After each error: 0 threads and **0 MiB allocated**. What stays reserved (404 and 444 MiB) is free memory in the allocator's cache ([gpu-check.jsonl](gpu-check.jsonl)) |
| Then, in the same process: hanfu-1024-s42, exact mode, with DF11 (the planner's choice) | **pixels `1f2f553f…`**, 35.1 s, GPU peak 3.79 GiB, RSS peak 7.41 GiB |
| Then: the same image with bf16 (`lossless=False`) | **pixels `1f2f553f…`**, 36.3 s, GPU peak 3.98 GiB, RSS peak 7.65 GiB |
| Each runtime dropped | 0 threads, 0 MiB allocated and 0 MiB reserved |
| Performance mode, ConvRot and bf16 installed; a failure injected into ConvRot's compiled function at its first call | ConvRot is planned (step 7 reused) and fails. ConvRot is then turned off (`allowed` keeps only `bf16`). The image is planned again on bf16 with the step cache, with progress phase `retry` and `convrot_fallback` in its plan. The retried image took 33.7 s, with a GPU peak of 3.67 GiB and an RSS peak of 7.84 GiB, within 5.5 / 8 GiB |

The script is [gpu_check.py](gpu_check.py), and it runs every check above in one process. Its arguments are the main checkout's `models/` and `profile.json`, which it only reads, plus the scratch directory below.

## How ConvRot was set up

The main checkout has no Comfy-Org ConvRot. So, as in [release-fixes](../release-fixes/README.md#how-convrot-was-set-up), the file was installed with this branch's model manager into a scratch models directory:

```
python -m zimage_consumer models install transformer-convrot --models SCRATCH/mm
```

This downloaded 6.38 GB and ran the import, in 2 min 14 s.

A second scratch directory holds two directory junctions, one to the main checkout's `Z-Image-Turbo` and one to that ConvRot. Its bf16 transformer is therefore the alternative that the retry needs. The manager's Triton task ran there:

- the GPU check passed;
- ConvRot was measured into a copy of the profile: 10.2 s per cold compile, 0.63 s from the cache.

The compile cache was in the scratch directory too. The main checkout's `models/` and `profile.json` were not written. The scratch data was deleted afterwards.

## What the memory figures are

The GPU peak (`gpu_peak_GiB`) is the PyTorch allocator's reserved peak, `torch.cuda.max_memory_reserved`. It excludes the CUDA context and other processes, which `nvidia-smi` counts. The RSS peak is sampled every 50 ms. Both are measured from before the runtime is built, so the cold runtime's loads count: the result says `measured_from: "before the runtime"`. These first images of a new engine include the runtime's build.
