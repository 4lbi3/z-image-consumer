# INT8 block test: evidence

The laptop, December 6, 2026. What these files show is in [docs/int8.md](../../int8.md).

| File | What it holds |
|---|---|
| [captures.txt](captures.txt) | The captures of `layers.15`'s inputs and output from the runtime at 512² and 1024²: settings, token counts, SHA-256. The capture files themselves (55 and 201 MB) are not in the repository. |
| [bench-4.json](bench-4.json) | The run in the tables. It holds the versions, the GPU state (clocks, temperature, power) before and after, and the copy bandwidth. Per size it adds: the bit-identity checks, the errors at every captured step, the block times (median, min, max of 30), the Linear table, the fused estimates and the step estimate. |
| [bench-5.json](bench-5.json) | The same, repeated after a one-minute cooldown: within 1% of bench-4. |
| [step-estimate.json](step-estimate.json), [step-estimate-512.json](step-estimate-512.json) | December 7: the planner's step and image for each measured block time at 1024² and 512² (5.5 GiB VRAM, 32 GiB RAM: every weight cached), from `python tools/step_estimate.py --machine logs/df11-laptop/profile.json --ram 32 --path NAME=KIND:MS ...`. |

Commands (paths absolute in the runs):

```
python tools/int8_probe.py capture models/Z-Image-Turbo logs/int8/capture-512.pt --size 512
python tools/int8_probe.py capture models/Z-Image-Turbo logs/int8/capture-1024.pt --size 1024
python tools/int8_probe.py bench models/Z-Image-Turbo models/Z-Image-Turbo-fp8 logs/int8/capture-512.pt logs/int8/capture-1024.pt --profile logs/df11-laptop/profile.json --out logs/int8/bench-4.json
```

Three runs made while the tool was being written are not kept:
- the first agrees with these on a, b and c, but had no lean path;
- in the next two, the quantized copies kept autograd temporaries (1.9 GB each). At 4224 tokens the driver spilled into shared memory and the times were meaningless.

The tool now builds the block without gradients, and the peak reserved memory is 2.5 GiB at 4224 tokens.
