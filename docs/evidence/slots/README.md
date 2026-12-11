# Streaming slots: evidence

December 6, 2026, VAST (RTX 3060 12 GB) under the laptop's limits, and the model's study. See [budget.md](../../budget.md#streaming-slots).

- [study.txt](study.txt): `tools/slot_study.py` with the laptop and VAST profiles, the final model.
- [m1-capture-timing.txt](m1-capture-timing.txt), [m1-capture-timing-old-model.txt](m1-capture-timing-old-model.txt): first matrix, 28 images, slot counts forced with `capture.py --dit-slots`, with `capture.py`'s tensor hashes; the current model and the model before this work.
- [m2-production-timing.txt](m2-production-timing.txt): the same budgets and one more (5.5 GiB / 4 GiB), 42 images, every count, `--no-step-hashes`.
- [m3-planner-chooses.txt](m3-planner-chooses.txt): one process of 4 images where the planner chose the count. Its times are not valid (another job shared the GPU); its bits are.
- [trace-syncs.txt](trace-syncs.txt): where the Python thread waits for the GPU in a `capture.py` run with its hashes, step by step (two images; the runtime's own wait is `_bitwise_equal`).
- [compare.txt](compare.txt): `tools/compare.py` of every run against the original's references.
- [manifests.tgz](manifests.tgz): the 74 manifests. The GPU's UUID is withheld (`GPU-(UUID withheld)`); nothing else was changed.
