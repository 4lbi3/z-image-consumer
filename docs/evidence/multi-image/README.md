# Evidence: groups of images

December 6, 2026, VAST machine, branch `exp/multi-image`. See [docs/multi-image.md](../../multi-image.md).

| File | What |
|---|---|
| `gm-matrix-512.log`, `gm-matrix-1024.log` | `tools/compare_runs.py` of every image against `runs/reference-group`: groups of 1, 2, 4, VRAM 5.5 GiB, RAM 8 GiB |
| `gl-matrix-512.log`, `gl-matrix-1024.log` | The same at RAM 4 GiB |
| `gr-matrix.log`, `gr2-matrix.log` | 1024², groups of 1 and 2, RAM 8 GiB, run again (another job used the GPU during the first runs) |
| `group_report.txt` | `tools/group_report.py` of every run: measured and predicted time per group, encode, step, resident blocks, VRAM and RSS peaks |
| `merge-512-ram4.log`, `merge-1024-ram8.log`, `merge-512-ram4-nohashes.log`, `merge-report.txt` | After the merge with `experimental` (the planner chooses the slots): comparisons and the report, with the slots each run's plan chose |
| `extra.out` | FP8 (performance mode): a group of 2 against the same images alone |
| `cli.log` | `python -m zimage_consumer generate "a cat" "<hanfu prompt>" --seed 42 7 --size 512x512 --vram 5.5 --ram 8`: one group of 4; the pixels of the seed-42 images equal the references (`31a4c834…` cat, `c6bfd417…` hanfu) |

The run directories (manifests, tensors at 512² and 1024², PNGs) stay on the VAST machine
under `/workspace/zic-multi/runs`.
