# Compiled blocks prototype: evidence

The laptop, December 7, 2026. What these files show is in [docs/compiled.md](../../compiled.md).

| File | What it holds |
|---|---|
| [stream-bf16.json](stream-bf16.json) | Gate 1, compiled bf16, real rotation: four layers resident and streamed through 2 slots (RAM, then disk). It holds the bit-identity check, the compile count, the block times, the ready and end events of every block, the gaps and the GPU state. |
| [stream-bf16-complex-rope.json](stream-bf16-complex-rope.json), [stream-w8a8-complex-rope.json](stream-w8a8-complex-rope.json) | The same with diffusers' complex rotation, for bf16 and W8A8 (the first INT8 file, context refiners in bf16; the layers are the same). |
| [images/](images/) `<config>/run.json` | Gate 2, the cold process of each configuration: the plan, the versions, and per image the seconds, the step times, the compiles, the VRAM peaks, the disk and copy bytes, the phases and the GPU state. `performance` is the planner's pick (the exact profile), `fp8-dit` today's FP8 transformer, `compiled-bf16` and `compiled-w8a8` the prototype. |
| [images-cached/](images-cached/) `<config>/run.json` | The second process of each compiled configuration, with the inductor cache the first one filled. |
| [images-ram10/compiled-w8a8/run.json](images-ram10/compiled-w8a8/run.json) | W8A8 with 10 GiB of RAM in place of 8: the whole INT8 transformer cached in RAM. |
| [summary.json](summary.json) | The tables of [docs/compiled.md](../../compiled.md): per configuration the warm median, the recompiles after warm-up, the peaks, the disk bytes, the plan; PSNR, SSIM, mean absolute error and share of pixels off by more than 16 against the `performance` images. |
| [grid-compiled-bf16.png](grid-compiled-bf16.png), [grid-compiled-w8a8.png](grid-compiled-w8a8.png), [grid-fp8-dit.png](grid-fp8-dit.png) | Per item: exact, candidate, difference ×4. |
| [crops-exact-fp8-w8a8.png](crops-exact-fp8-w8a8.png) | Full-resolution crops of the three items where W8A8 and FP8 differ most from exact: exact, FP8, W8A8. |

The images themselves (PNG, 1–2 MB each) stay in `logs/compiled/images*` on the laptop; the sheets above hold them.

Commands (from the main checkout; `ao-venv` for the compiled configurations, `.venv` for `performance` and `fp8-dit`):

```
python tools/convert_int8.py models/Z-Image-Turbo models/Z-Image-Turbo-int8
python tools/compiled_probe.py stream --mode bf16 --capture logs/int8/capture-1024.pt --out logs/compiled/stream-bf16.json
python tools/compiled_probe.py images --config CONFIG --items hanfu-1024-s42 cat-1024-s42 neon_sign-wide-s42 hanfu-512-s42 hanfu-1024-s42 hanfu-1024-s42 hanfu-1024-s42
python tools/compiled_probe.py images --config CONFIG --items hanfu-1024-s42 hanfu-1024-s42 --out-dir logs/compiled/images-cached
python tools/compiled_probe.py images --config compiled-w8a8 --ram 10 --items hanfu-1024-s42 hanfu-1024-s42 hanfu-1024-s42 hanfu-1024-s42 --out-dir logs/compiled/images-ram10
python tools/compiled_report.py logs/compiled/images --configs fp8-dit compiled-bf16 compiled-w8a8 --out logs/compiled/report
```

Each compiled configuration's first process ran with `TORCHINDUCTOR_CACHE_DIR` set to a new, empty directory, its second process with the same directory. The `performance` and `fp8-dit` processes ran the first four items only once each, with three more `hanfu-1024-s42` for `performance`.
