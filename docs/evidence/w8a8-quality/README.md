# W8A8 quality: evidence

The laptop, December 7, 2026. What these files show is in [docs/w8a8-quality.md](../../w8a8-quality.md).

| File | What it holds |
|---|---|
| [sweep-512.jsonl](sweep-512.jsonl) | The proxy at 512² (`hanfu-512-s42`, `neon_sign-512-s42`), one line per configuration and item: the policy, the smoothing, the teacher-forced velocity error of each of the 8 steps and their mean, compiles, GPU state. Paths 1 and 2, the FP8 transformer, the mixed-precision combinations. |
| [probe-512.jsonl](probe-512.jsonl) | All seven Linears int8, `hanfu-512-s42`: per block, the error of its quantized update against the same block in bf16 on the same input, mean over the steps. |
| [eval-tf.jsonl](eval-tf.jsonl) | The proxy on `cat-1024-s42`, `hanfu-1024-s42`, `neon_sign-wide-s42`, with the FP8 transformer and the converted W8A8 files themselves. |
| [calibration-summary.json](calibration-summary.json) | The calibration's items and, per block and group, the largest and the median per-channel maximum of the input. The calibration file itself (per-channel maxima of 34 blocks, 4 MB) is not in the repository. |
| [full/](full/) `<variant>/run.json` | The full images of each variant in a cold process: plan, versions, and per image the seconds, steps, compiles, VRAM peaks, disk and copy bytes, phases, GPU state. `int8` is all seven Linears int8; `int8-keep-w2` and so on keep those Linears in bf16. |
| [recheck/](recheck/) | The baseline (`performance`) and `int8` measured again once the disk had settled. |
| [seeds/](seeds/) | `cat-1024-s7`, `hanfu-1024-s7`, `hanfu-1024-s1234`, `neon_sign-wide-s7`: the exact runtime (`performance`) and the FP8 transformer (`fp8-dit`); and `seeds-kv2.json`, the finalist's second fresh compile on all 8 items. |
| [deterministic/](deterministic/) | The finalist twice with `TORCHINDUCTOR_DETERMINISTIC=1`, each with a fresh inductor cache. |
| [summary.json](summary.json) | `tools/compiled_report.py` over the full images: warm medians, peaks, disk, PSNR and SSIM per item against exact. |
| [quality-8.json](quality-8.json) | PSNR and SSIM of the FP8 transformer and of the finalist's two compiles over the 8 items. |
| [sheet-exact-fp8-w8a8.png](sheet-exact-fp8-w8a8.png), [crops-exact-fp8-w8a8.png](crops-exact-fp8-w8a8.png) | Exact, FP8, all int8, `w2` `k` `v` bf16: the four items, and full-resolution crops. |
| [grid-int8-keep-w2-k-v.png](grid-int8-keep-w2-k-v.png), [grid-int8.png](grid-int8.png) | Exact, candidate, difference ×4, per item. |

Commands (from the main checkout, `ao-venv`; `.venv` for `performance` and `fp8-dit` images):

```
python tools/w8a8_quality.py reference --items hanfu-512-s42 neon_sign-512-s42
python tools/w8a8_quality.py calibrate --items portrait-512-s42 landscape-512-s42 anime-512-s42 long_scene-1024-s42 interior-wide-s42 --out logs/w8a8q/calibration.pt
python tools/w8a8_quality.py sweep --items hanfu-512-s42 neon_sign-512-s42 --config "w2-only:linears=w2" --config "sq-0.5:alpha=0.5" --calibration logs/w8a8q/calibration.pt
python tools/w8a8_quality.py --ram 8 sweep --items hanfu-512-s42 neon_sign-512-s42 --runtime fp8-dit --config fp8:
python tools/convert_int8.py models/Z-Image-Turbo models/Z-Image-Turbo-int8-keep-w2-k-v --policy "linears=q,out,w1,w3"
python tools/compiled_probe.py --int8-dir models/Z-Image-Turbo-int8-keep-w2-k-v images --config compiled-w8a8 --block-ms 57 --items hanfu-1024-s42 cat-1024-s42 neon_sign-wide-s42 hanfu-512-s42 hanfu-1024-s42 hanfu-1024-s42 hanfu-1024-s42
python tools/w8a8_quality.py --ram 8 --int8-dir models/Z-Image-Turbo-int8-keep-w2-k-v sweep --items cat-1024-s42 hanfu-1024-s42 neon_sign-wide-s42 --runtime compiled-w8a8 --config int8-keep-w2-k-v:
```

The sweeps ran with 10 GiB of RAM (the default of `w8a8_quality.py`) and 768 MiB more activation reserve for the weights quantized before each call; their times are not measurements. Each full-image variant ran with `TORCHINDUCTOR_CACHE_DIR` set to a new, empty directory.
