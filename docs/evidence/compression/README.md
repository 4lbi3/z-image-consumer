# Compressed weights: evidence

December 6, 2026, VAST (RTX 3060 12 GB, torch 2.15.0+cu132). See [compression.md](../../compression.md).

Format `zic-lossless-bf16/1` (the one in the code):
- [convert-transformer.log](convert-transformer.log), [CONVERSION_LOSSLESS-transformer.json](CONVERSION_LOSSLESS-transformer.json): `tools/convert_lossless.py` on the transformer, and its record (SHA-256 of each source tensor, of its decoded bytes and of the stored parts).
- [check-transformer.log](check-transformer.log), [check-transformer.json](check-transformer.json): `tools/lossless_check.py`, all 34 blocks loaded on the GPU through the runtime's code, in a slot and as residents, against the bf16 blocks; decode and copy timings of `layers.15`.
- [convert-text-shard1.log](convert-text-shard1.log), [check-text-shard1.log](check-text-shard1.log), [check-text-shard1.json](check-text-shard1.json): the same for the text encoder's first shard (layers 0–14), converted into a temporary folder for lack of disk space and deleted afterwards.
- [check-flip.log](check-flip.log): negative control, `lossless_check.py --flip layers.0`: one bit flipped in the bytes read, the check finds the tensor different and fails.
- [compare-m1.txt](compare-m1.txt): `tools/compare_runs.py` of the bit-identity matrix (`capture.py` with its tensor hashes) against the original's references: compressed transformer at 6 budgets and with 1 slot, and bf16 controls.
- [compare-m2text.txt](compare-m2text.txt): the same with the text encoder's first shard compressed too.
- [timing-vast.txt](timing-vast.txt), [compare-t1.txt](compare-t1.txt): `tools/lossless_report.py` of the timing runs (bf16 then compressed for each budget, `--no-step-hashes`), and their comparison.
- [manifests.tgz](manifests.tgz): the 81 manifests of those runs. The GPU's UUID is withheld (`GPU-(UUID withheld)`); nothing else was changed.

The planner's choice (after groups of images were merged):
- [planner/planner-p1.txt](planner/planner-p1.txt): `tools/group_report.py` of the runs: for each group, measured and predicted time, the weights the planner chose and its prediction for the others (that one includes the rebuild and the empty caches of a switch).
- [planner/compare-p1.txt](planner/compare-p1.txt): `compare_runs.py` of every run against the references: 43/43 identical.
- [planner/planner_matrix.sh.txt](planner/planner_matrix.sh.txt): the script (each capture under `gpu.sh`: the LOCK file and the shared flock), run as `planner_matrix.sh p1 auto "a512:5.5:6:1:I4 a512g2:5.5:6:2:I6 a512g4:5.5:6:4:I8 c1024:5.5:8:1:hanfu,cat,anime-1024 c1024g2:5.5:8:2:J4"`, then `bf16 "a512g2:..."` and `lossless "a512g4:... c1024g2:..."` (I4: cat, portrait, landscape, anime at 512; I6 adds food and macro; I8 hanfu and interior; J4: cat, anime, portrait, landscape at 1024). [planner/logs](planner/logs) has each capture's output.
- [planner/manifests.tgz](planner/manifests.tgz): their 43 manifests, the GPU's UUID withheld.
- [planner/negative-controls.txt](planner/negative-controls.txt): `tools/negative_controls.py` on the laptop's CPU: 94/95 regressions caught, among them every S (slots), M (groups) and C (compressed weights, C1–C14) control; the P2 one had a stale snippet, updated and checked by hand (at the end of the file).

Phase 1–2 (first format, 0.19 bit of overhead per value; superseded):
- [ratios-transformer.json](ratios-transformer.json), [ratios-text.json](ratios-text.json): `tools/compress_probe.py ratios`, the size of every unit.
- [gpu-layers15.json](gpu-layers15.json): the first GPU decode of one block.
- [est-2.39.txt](est-2.39.txt), [est-2.0.txt](est-2.0.txt), [est-2.39-fast.txt](est-2.39-fast.txt): `tools/compress_estimate.py`, the planner's model with the laptop's profile (disk 2.39 or 2.0 GB/s; decode at 70 or 140 GB/s).

Scripts used on the VAST (not in the repository; their lines are in the manifests and logs): each GPU command ran under the `LOCK.zimage-df11` file and `flock /workspace/.zimage-gpu.flock`. The matrix ran `capture.py models/Z-Image-Turbo benchmarks/corpus.json RUN --runtime consumer --vram-budget-gib V --ram-gib R --machine vast-calibrated5.json --vae-tiling exact [--transformer-dir lossless/Z-Image-Turbo-lossless/transformer] [--dit-slots 1] [--no-step-hashes] --items ...`, then `compare_runs.py runs/reference-group RUN --expect ...`.
