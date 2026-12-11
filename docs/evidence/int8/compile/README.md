# torch.compile, torchao and SageAttention on one block: evidence

The laptop, December 6, 2026. What these files show is in [docs/int8.md](../../../int8.md#torchcompile-torchao-and-sageattention-on-the-block). The venv, `C:\dev\tools\ao-venv`, takes 3.3 GB.

| File | What it holds |
|---|---|
| [compiled-3.json](compiled-3.json), [compiled-3.log](compiled-3.log) | The run in the tables. `tools/int8_probe.py compiled ... --sage` gives the versions, the GPU state, and per size: compile times, block times (median, min, max of 30), the ratios to compiled and to eager bf16, and the errors against eager bf16 and against compiled bf16 at steps 0, 3 and 7. |
| [compiled-1.json](compiled-1.json), [compiled-1.log](compiled-1.log) | The first run, without SageAttention. torchao fails on the adaLN Linear (one input row, refused by `_int_mm`); the other columns agree with compiled-3. |
| [compiled-2.json](compiled-2.json), [compiled-2.log](compiled-2.log) | Not valid at 4224 tokens: dynamo hit its recompile limit (8), and the later paths ran in eager mode (see the log). Kept to show the pitfall. |
| [fp32ref.json](fp32ref.json) | `tools/int8_probe.py fp32ref`: the errors of eager and compiled bf16 and W8A8 against a float32 block. |

Commands (paths absolute in the runs, from the ao-venv):

```
python tools/int8_probe.py compiled models/Z-Image-Turbo logs/int8/capture-512.pt logs/int8/capture-1024.pt --sage --out logs/int8/compile/compiled-3.json
python tools/int8_probe.py fp32ref models/Z-Image-Turbo logs/int8/capture-512.pt logs/int8/capture-1024.pt --out logs/int8/compile/fp32ref.json
```
