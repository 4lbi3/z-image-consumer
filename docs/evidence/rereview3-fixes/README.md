# The third external re-review's fixes (candidate 4d8fa60)

The third external re-review of 0.2.0 asked for changes on `4d8fa60` (one P1, three P2, the retry test on a machine without a CUDA driver, a stale negative control and two points of documentation). This directory holds the evidence of the fixes. Paths that named the computer's user are replaced with `%TEMP%` and `%SCRATCH%`.

Machine: the laptop (RTX 3060 Laptop GPU, 6 GB, driver 595.79), Windows 11, Python 3.12.14, PyTorch 2.15.0+cu132.

## The reviewer's script, before and after

`riproduzioni-4d8fa60.py`, the reviewer's CPU reproduction, run from the repository's root with the project's interpreter:

- [reproductions-before.txt](reproductions-before.txt), on `4d8fa60`: the DF11 and FP8 copies with an empty config or with `n_layers` from 2 to 1 are available, pass Verify and are planned; with one layer the runtime builds one; with an empty config the server stays in setup. The resume after a byte changed in ConvRot's staged checkpoint makes no request, ends `done`, passes Verify, and one shard differs from a clean import. The estimate for that resume (`picco_preventivato`, 2,072,495 bytes) charges the staged file again. The command line plans `convrot` with the index and one shard removed.
- [reproductions-after.txt](reproductions-after.txt), on the fixes: the copies with an empty or one-layer config are not available, fail Verify and are not planned (with their original config they still are, with two layers in the runtime). The resume downloads the checkpoint again (one request, for it alone) and every shard matches a clean import. The estimate is 1,000,000 bytes, the fixture's output alone. With the index and one shard removed the command line plans no ConvRot and says why on stderr (it then has no transformer to plan, exit 1).

The forward check at the top (one layer of two changes 4,055 of 4,096 values, at most 0.449) is the reviewer's own illustration. It runs on the CPU and differs from the review's 4,057 by the CPU's arithmetic.

## The new tests on 4d8fa60

Each fix has a test written first and run on `4d8fa60` (the test files copied into a checkout of `4d8fa60`):

- [tests-p1-on-4d8fa60.txt](tests-p1-on-4d8fa60.txt): `tests/test_copy_configs.py`, all 11 tests fail (27 failures and 6 errors across the subtests).
- [tests-p2-on-4d8fa60.txt](tests-p2-on-4d8fa60.txt): `tests/test_convrot_staging.py`, 10 of 12 fail. The two that pass are the controls: an intact staged checkpoint is kept with no request, and intact sources are converted.
- [tests-retry-on-4d8fa60.txt](tests-retry-on-4d8fa60.txt): `RetryMetrics.test_the_failed_attempt_measures_itself` with the missing driver simulated fails as the reviewer saw (`'RuntimeError' object has no attribute 'zic_attempt'`). With the engine's generator stubbed, it passes.

## Exact mode on the laptop's GPU

[gpu-exact-cli.txt](gpu-exact-cli.txt): `python -m zimage_consumer generate` with the hanfu prompt of `benchmarks/corpus.json`, seed 42, 1024², exact mode, 5.5 GiB of VRAM and 8 GiB of RAM, on the laptop's installed models and `profile.json` (read only). The planner chose the DF11 transformer (`transformer lossless`). Pixels **`1f2f553fe7cf6912`**, the reference; 36.8 s of generation (38 s planned), 49 s from the command to the PNG.

## Suites and negative controls

- [suite.txt](suite.txt): the whole suite on `8f166b6`, twice: as is, and with `CUDA_VISIBLE_DEVICES=""`. Both runs: 472 tests, OK, 5 skipped.
- [negative-controls-subset.txt](negative-controls-subset.txt): `tools/negative_controls.py` limited to the controls this round changed or added: MM7 (its fragment followed `plan_bytes`' new return), MR11b and RR3b (their code moved), and the thirteen new R3 controls. 16 of 16 caught. The whole-suite line at the end of that run reported 3 errors: `test_budget_cli` and `test_performance_profiles.BudgetCommandLine` gave `--convrot-dir` a directory with no weights on disk, which the P2 command-line check rightly refused. `5e1e177` stubs that check in those tests, as they already stub the inventory, and `suite.txt` is the run after it. The full set of controls runs on the merged commit.
- [negative-controls-full-5922503.txt](negative-controls-full-5922503.txt): the full set on the merged commit `5922503`, without the weights: 136 of 138 caught. The two misses were controls the new config check had made equivalent, not code that lost its test. "P2 partial FP8 offered" removed only the first test of `CONVERSION_FP8.json`, and `fp8_component` reads that file a few lines later, so a conversion without it was still refused. Its fragment now also drops that read. "RR4c" made `transformer_config_ok` accept anything, and the tests' broken configs now also differ from the base snapshot's, so the equality refused them first. A new test in `tests/test_copy_configs.py` gives the base and the copy the same config without one of the inventory's keys, and RR4c runs it too.
- [negative-controls-updated.txt](negative-controls-updated.txt): the two updated controls and every R3 control, run again: 17 of 17 caught, and the whole suite OK on the restored copy. The whole suite then gave 473 tests, OK, 3 skipped, on this machine.
