# The planned exact decode

Exact mode must give the original's image bit for bit with any VRAM budget. For the full-size VAE decode, until December 4 the solution was the *pool* of [exact.md](exact.md): every allocation that did not fit in VRAM ended up in mapped *pinned* RAM. It was exact, but slow and irregular. The reason is explained in [budget.md](budget.md#the-exact-decode-at-high-resolution): the cuDNN workspaces ended up in RAM, where the GPU writes at 2.7 GB/s.

Now the decode is **planned operation by operation** ([`zimage_consumer/decode.py`](../zimage_consumer/decode.py)). Tests and runs are from December 4–5, 2026, on the VAST (RTX 3060 12 GB). Data in [evidence/decode](evidence/decode/).

**In short:**
- **97 decodes out of 97 identical to the original**, from 512² to 2048², with VRAM from 0.3 to 6 GiB.
- **Much faster:** at 2048² with 5 GiB of VRAM, 9.8 s instead of 32 s; at 1536² with 4–4.5 GiB, 2.9 s instead of 12–15 s.
- **Regular timing:** at the same resolution and limit, the images differ by 0.1 s.
- **Predictable:** the planner does a dry run of the decode and gets exactly the decisions of the real one.

## How it works

The diffusers decoder is re-run as an explicit sequence of the same operations: convolutions, GroupNorm, SiLU, residual sums, upsampling and the attention of the mid block. Before each operation, the code decides where the tensors live:

1. **The cuDNN workspace stays in VRAM.** For a bf16 NCHW convolution it is as large as input plus output. It is the tensor the kernels write and reread the most.
2. **If VRAM is not enough, the tensors needed later go to RAM with a copy.** First the residual branch, then the input of the operation.
3. **If space is still short, the output goes directly to mapped RAM.** The kernel writes it only once, and the next operation rereads it at PCIe speed.
4. **Only if the workspace alone does not fit** does the convolution run in the old pool, with the workspace in RAM. This is the slow case.

**Why the bits stay those of the original.** The kernels and their arguments are those of `Decoder.forward`:
- `F.conv2d` is `cudnn_convolution` plus the bias. Here the output is passed already allocated (`cudnn_convolution.out`) and the bias is added the way PyTorch does it.
- *Nearest* upsampling by 2 is a copy of each value into a 2×2 block.
- SiLU and the residual sum are computed in place. They give the same values: the bf16 sum does not depend on the order of the addends.

Only the addresses of the tensors change, never the algorithms.

**A rejected shortcut.** With NHWC convolutions the workspace would disappear. At 1024² and above they give the same bits as the NCHW ones, at 512² they do not: of 35 convolutions, 12 differ, because cuDNN picks another algorithm. It is not a guarantee, so they are not used.

**Host RAM stays outside the PyTorch allocator.** The buffers are mapped `cudaHostAlloc`, seen as CUDA tensors through `__cuda_array_interface__` and reused during the decode, because pinning costs as much as copying the data. The reason for not using the allocator is a measurement on the VAST: PyTorch counts the host memory of a custom pool against VRAM in its `set_per_process_memory_fraction` check. With a limit of 0.6 GB, 3 GiB of host RAM in the pool give *out of memory*.

So with the old pool, on a 6 GB card, a 2048² decode could fail. Against the PyTorch limit, in fact, these added up:
- the VRAM in use;
- the 4–6 GiB of RAM of the pool.

Today the pool remains only for case 4. The decode first checks that VRAM and workspace fit together within the total of the card: if they do not, it stops with an error, instead of letting cuDNN change algorithm. The planner rejects these configurations in advance.

## The matrix on the VAST

[`tools/decode_matrix.sh`](../tools/decode_matrix.sh) decodes the latents saved by `capture.py --save-only vae.decode_input` under many VRAM limits, decoder only. [`tools/decode_check.py`](../tools/decode_check.py) compares the SHA-256 of the bf16 output with that of the reference (`vae.decode_output` in the manifests of `runs/reference-group` and `runs/reference-highres`).

There are 13 images:
- 512²: 1;
- 1024²: 2;
- 1344×768: 2;
- 1536²: 4;
- 2048²: 4.

**All 84 planned decodes and the 13 reference decodes are identical to the original.**

Decode times, median over the images, in the "planned" column (second run of the matrix, with the final code; the first gave the same times within 3%); for comparison, the old pool in the map of [budget.md](budget.md) (`decode-map.tsv`). The VRAM is what is left to the decode, on top of the decoder weights.

| Resolution | VRAM | Planned | Host RAM | Old pool (with its VRAM, if different) |
|---|---:|---:|---:|---:|
| 1024² | 2 GiB | 1.6 s | 0.5 GiB | 5.9 s (2.5 GiB) |
| 1024² | 1 GiB | 7.4 s | 2.2 GiB* | 7.0 s (1.5 GiB) |
| 1024² | 0.3 GiB | 29.6 s | 2.2 GiB* | — |
| 1536² | 5–6 GiB | 1.5 s | 0 | 21.7 s (5 GiB) |
| 1536² | 4–4.5 GiB | 2.9 s | 1.1 GiB | 11.6–15.1 s |
| 1536² | 2.5–3 GiB | 5.1–6.1 s | 2.2 GiB | 24.5–48.2 s |
| 1536² | 1.5 GiB | 25.8 s | 5.1 GiB* | 43.6 s |
| 1536² | 1 GiB | 45.4 s | 5.1 GiB* | — |
| 2048² | 4.5–6 GiB | 9.1–11.1 s | 4.0 GiB | 31.7–78.0 s |
| 2048² | 4 GiB | 29.7 s | 9.0 GiB* | — |
| 2048² | 3 GiB | 46.2 s | 9.0 GiB* | 66.1 s (3.5 GiB) |
| 2048² | 2 GiB | 80.7 s | 9.0 GiB* | 77.5 s (2.5 GiB) |
| 2048² | 1.5 GiB | 88.8 s | 9.0 GiB* | — |

\* With the workspace in RAM (case 4). The host RAM shown is the peak of the planned tensors plus the workspace.

Case 4 is a physical limit of the exact decode: a single convolution asks for more workspace than the available VRAM.

| Resolution | Largest workspace |
|---|---:|
| 1024² | 1 GiB |
| 1536² | 2.25 GiB |
| 2048² | 4 GiB |

Above that threshold the decode is fast. Below it, it costs about 2.4 s per GiB of workspace in RAM, for each convolution that does not fit.

The thresholds, from the dry runs. The VRAM is what is left to the decode: the budget minus CUDA context, margin and decoder weights.

| Resolution | Everything in VRAM | No workspace in RAM | Below: host RAM |
|---|---:|---:|---:|
| 1024² | from 2.2 GiB | from 1.1 GiB | 1.25 GiB + 1 GiB of workspace |
| 1536² | from 4.9 GiB | from 2.3 GiB | 2.8 GiB + 2.25 GiB |
| 2048² | from 8.6 GiB | from 4.1 GiB | 5 GiB + 4 GiB |

## The model for the planner

The decisions depend only on the shapes and the limit. `PlannedDecode.plan` runs the same code on *meta* tensors, without computing, in about a millisecond. From it, it derives:
- the host RAM;
- the bytes pinned, moved by copies, and read and written in RAM by the kernels;
- the convolutions with the workspace in RAM.

**On the 84 decodes of the matrix, the dry run made exactly the decisions of the real one.**

The time is that of the decode in VRAM plus:

```
pinned × pin_s_per_GiB + moved / decode_move_Bps + read / decode_read_Bps
    + written / decode_write_Bps + workspace in RAM × decode_scratch_s_per_GiB
```

**The calibration** ([`tools/calibrate.py`](../tools/calibrate.py)) measures the four speeds in isolation:
- copies;
- reads and writes of a kernel in mapped RAM;
- a 1024² convolution with the workspace in RAM.

Inside the decode, however, copies and writes are slower than in isolation, because they interleave with the computation. A convolution with the workspace in RAM also costs more than in the isolated test. For this reason the calibration runs two planned probe decodes, both at 1024²:
- **with 1.2 GiB of VRAM**, only copies and writes to RAM: it gives the correction factor of the two speeds (1.2 on the VAST, 1.0 on the laptop);
- **with 1 GiB**, with a workspace in RAM on top: it raises the workspace cost until the probe takes the measured time (from 2.4 to 3.6 s/GiB on the VAST, from 4.4 to 11.8 on the laptop).

The first version of the calibration used only the second probe and attributed all the extra time to copies and writes, 2.4 times slower on the VAST and 4.7 on the laptop. On decodes without workspace in RAM, the most common ones, it overestimated by up to 60% on the laptop.

[`tools/decode_fit.py`](../tools/decode_fit.py) compares the model with the matrix of the VAST ([fit-check.txt](evidence/decode/fit-check.txt), [fit-check-fitted.txt](evidence/decode/fit-check-fitted.txt)):

| Profile | Median error | 90th percentile |
|---|---:|---:|
| Calibrated (VAST: copies 5.6 GB/s, writes 2.1 GB/s, workspace 3.6 s/GiB) | +0.7% | 24.5% |
| First calibration, with a single probe | +7.0% | 31.8% |
| Derived from the matrix itself (copies 2.0 GB/s, writes 1.7 GB/s, workspace 2.5 s/GiB) | +1.0% | 18.7% |

With the calibrated profile, the decodes without workspace in RAM are within 15%, for example 9.9 s predicted against 9.8 s measured at 2048² with 5 GiB. Those with many convolutions with the workspace in RAM are overestimated by up to 27%: at 2048² with 1.5 GiB, 112.6 s predicted against 88.7 s measured. This is the safe side for the planner.

The predicted RAM is the maximum of the planned tensors plus the workspace in RAM: an upper bound.

## On the laptop

RTX 3060 Laptop 6 GB, Windows 11, December 5, 2026. Data in [evidence/decode](evidence/decode/) (`laptop-*` files).

**Bits.** [`tools/decode_check.py`](../tools/decode_check.py) decodes the latents saved on the VAST and compares them with the SHA-256 of the original on the VAST. The result:
- the diffusers decode and 9 planned decodes (1024² with 2–0.6 GiB, 1536² with 4.5–2 GiB, 2048² with 4.6 and 3 GiB) are all identical;
- so are the cases with the workspace in RAM;
- the `cudaHostAlloc` buffers seen through `__cuda_array_interface__` work on Windows as on Linux;
- the dry run makes the same decisions as the real one in all 9 cases.

| Decode | VRAM | Laptop | VAST | Predicted (laptop) |
|---|---:|---:|---:|---:|
| 1024² | 2 GiB | 1.6 s | 1.6 s | 1.6 s |
| 1024² | 1 GiB | 12.9 s | 7.4 s | 16.1 s |
| 1536² | 4–4.5 GiB | 3.4–3.6 s | 2.9 s | 3.5 s |
| 1536² | 3 GiB | 5.5 s | 5.1 s | 5.1 s |
| 1536² | 2 GiB | 30.9 s | 16.4 s | 36.1 s |
| 2048² | 4.6 GiB (VAST 4.5) | 12.2 s | 11.1 s | 10.9 s |
| 2048² | 3 GiB | 82.0 s | 46.2 s | 139.6 s |

Without workspace in RAM the laptop is close to the VAST, and the model is off by little (−11% … +2%). With the workspace in RAM the laptop is about 2 times slower: a kernel that reads mapped RAM does so at 2.6 GB/s against 13.2. In this case the model overestimates, by 17 to 82%.

The reason is that the cost per GiB of workspace in RAM is not constant. The calibration probe has a single 1 GiB convolution, which costs 11.8 s/GiB in the calibration process and about 9 s/GiB on its own. The larger convolutions of the 2048² cost about 6 s/GiB. The planner stays on the safe side, but for this case it gives pessimistic times.
