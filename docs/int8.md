# INT8 compute (W8A8) on the laptop: one block

December 6, 2026, the laptop (RTX 3060 Laptop 6 GB, Ampere sm_86, torch 2.15.0+cu132, CUDA 13.2). A micro-test outside the engine: [tools/int8_probe.py](../tools/int8_probe.py), evidence in [evidence/int8](evidence/int8/).

**Corrected December 7, 2026,** after a review (Codex GPT-6.2-Astra) of the measurements:
1. **The step estimates** used the longer of compute and transfer per block, times 34 blocks. A steady step runs 32 blocks (30 layers and 2 noise refiners; the context refiner reuses its output from step 2 on), and the copies do not always overlap the compute. Every step estimate below now comes from the planner's event simulation (`budget.simulate`, through `budget.plan`) fed with the measured block times: [tools/step_estimate.py](../tools/step_estimate.py), [step-estimate.json](evidence/int8/step-estimate.json).
2. **SageAttention's ratio** compared W8A8 + Sage with bf16 without Sage. Against bf16 + Sage, both compiled, it is 39.4 / 77.1 = 0.51, not 0.48.
3. **"Compiled W8A8 is as near the exact arithmetic as bf16"** overstated it: against a float32 block, W8A8 errs 3.2 and 3.4% at steps 3 and 7, bf16 2.6 and 2.7%. Every path got exact inputs, so how the error grows across layers and steps was not measured.
4. **The sd.cpp comparison** used different timer boundaries: our 35.6 s includes the plan and the runtime build, sd.cpp's 36.6 s only sums its phases. And it was 3 runs of sd.cpp against 1 of ours.

**The question.** Ampere has no FP8 compute. The FP8 profile only stores weights as e4m3: at every use it dequantizes them into a bf16 work buffer, then computes in bf16. At 1024² a step is compute-bound: a block takes 0.094 s to compute and 0.068 s to copy from RAM, per the profile. On paper, GeForce Ampere's INT8 tensor cores run four times bf16's rate. If an INT8 W8A8 block took at most half the time of a bf16 block, INT8 could replace FP8 in performance mode on Ampere and Turing.

## Method

- **The block.** `layers.15` from the bf16 snapshot, built as diffusers' `ZImageTransformerBlock`. The weights are read from the files and never written.
- **Real inputs.** The runtime generated one real image, the corpus prompt "hanfu" with seed 42. Its 128 caption tokens give 4224 tokens at 1024² and 1152 at 512². The probe recorded the block's inputs and output at steps 0, 3 and 7, then stopped before the decode ([captures.txt](evidence/int8/captures.txt)).
  - On every captured input, the probe's bf16 block gives the runtime's output bit for bit.
- **Paths.** Each runs in plain eager PyTorch: no `torch.compile`, and torchao is not installed.
  - **a, bf16:** the block as the runtime runs it.
  - **b, FP8 as today:**
    - the e4m3 weights of the FP8 snapshot, one bf16 scale per row;
    - `q.to(bf16) * scale` into a bf16 work buffer at every use, as `Unit.bind` does;
    - then the bf16 block.
  - **c, INT8 W8A8, on all 8 Linears:**
    - the weights are int8 with one scale per output row;
    - the activations are int8 with one scale per token, computed at run time: amax, divide, round, clamp;
    - `torch._int_mm` multiplies them (int32 result), the result is multiplied by both scales, cast to bf16 and the bias added;
    - attention (SDPA), norms, RoPE and the elementwise operations stay bf16;
    - the adaLN Linear has a single input row, but `_int_mm` needs more than 16, so that row is padded to 32;
    - all other shapes meet `_int_mm`'s rules unpadded.
  - **c′, INT8 lean:** c's arithmetic, with the same output bits on every captured input, in fewer passes over memory:
    - q, k and v share one quantized input, and so do w1 and w3;
    - the quantize skips the clamp, which can never act;
    - the rescale converts and scales in one operation.
- **Timing.**
  - CUDA events, after 5 warmup runs.
  - Each path ran 3 rounds of 10 runs, the paths alternating by round so that clock drift falls on all of them.
  - Each figure is the median of the 30 runs, timed on step 3's inputs.
  - Two full runs, [bench-4.json](evidence/int8/bench-4.json) and [bench-5.json](evidence/int8/bench-5.json), agree within 1%; the tables show bench-4.
- **The GPU.** Under load it ran at 1.2–1.3 GHz and 84–85 W, 70–75 °C. It was idle before each run at 52–59 °C.

## Block times

| Tokens | a bf16 | b FP8 | c INT8 | c′ INT8 lean | c/a | c′/a |
|---:|---:|---:|---:|---:|---:|---:|
| 4224 (1024²) | 94.7 ms | 101.1 ms | 87.2 ms | 72.7 ms | **0.92** | **0.77** |
| 1152 (512²) | 24.0 ms | 30.5 ms | 21.7 ms | 17.8 ms | 0.90 | 0.74 |

FP8 computes slower than bf16: dequantizing the 8 weights adds 6.3–6.5 ms per use of a block.

## Each Linear alone

Medians in ms, at 4224 rows. Each row is one shape; "×" is how many Linears of the block have it. The 1152-row table is in the evidence.

| Shape (k → n) | × | bf16 matmul | `_int_mm` alone | INT8 c | INT8 c′ |
|---|---:|---:|---:|---:|---:|
| 3840 → 3840 (q, k, v, out) | 4 | 6.29 | 1.60 | 5.60 | 4.35 |
| 3840 → 10240 (w1, w3) | 2 | 14.95 | 4.37 | 12.07 | 9.97 |
| 10240 → 3840 (w2) | 1 | 14.77 | 4.03 | 12.28 | 9.54 |
| 256 → 15360 (adaLN, 1 row) | 1 | 0.04 | 0.04 | 0.36 | 0.26 |
| **The block's Linears** | | **69.9** | **19.2** | **59.2** | **47.1** |

- **The raw ratio holds.** `_int_mm` runs at 76–82 TOPS against bf16's 20–22 TFLOPS: 3.6 times faster.
- **In eager PyTorch the quantize and the rescale lose most of it.** Each is a chain of elementwise operations over the whole activation, and the int32 result is read and written several times.
  - c spends 40 ms of its 59 on them: the Linears get 1.18 times faster, not 3.6.
  - c′ spends 28 ms: 1.48 times faster.
- **The rest of the block stays bf16.** Attention (SDPA), norms and the elementwise operations take 25 ms of the 95 at 4224 tokens. INT8 GEMMs cannot shorten that part.

## What fused kernels could reach (estimate, not measured)

Two figures, both estimates:
- **Quantize and rescale for free:** the bf16 block with its GEMMs replaced by `_int_mm` alone.
- **With fused kernels:** the same, plus the least memory traffic quantize and rescale need, at the copy bandwidth measured here (316 GB/s). Each distinct input is read twice and written once as int8. Each output goes once more through int32.

| Tokens | Quantize and rescale for free | With fused kernels | Fused / bf16 |
|---:|---:|---:|---:|
| 4224 | 44.1 ms (0.47) | 49.8 ms | **0.53** |
| 1152 | 8.2 ms (0.34) | 9.7 ms | 0.41 |

Fused kernels would mean custom CUDA or Triton kernels: neither is plain PyTorch, and Triton is a separate install on Windows.

## Numerics

The relative L2 error of each path against bf16, over steps 0, 3 and 7 of the 1024² image:
- **"Output"** is the block's output. It includes its input, which dominates it.
- **"Update"** is what the block adds to its input: the output minus the input. It is the stricter measure.

| Path | Output | Update | Update cosine |
|---|---:|---:|---:|
| FP8 (today) | 0.16% | 2.0–2.4% | 0.9997–0.9998 |
| INT8 weight-only (dequantized, bf16 matmul) | 0.14–0.16% | 1.9–2.1% | 0.9998 |
| INT8 W8A8 | 0.26–0.28% | 3.3–3.9% | 0.9993–0.9995 |

At 512² the update's error is 1.5–1.6% for FP8, 1.35–1.5% for INT8 weight-only and 2.7–3.9% for W8A8.
- INT8 weights per row are as accurate as FP8 per row.
- Quantizing the activations per token makes the error 1.6–1.7 times larger at 1024², and up to 2.6 times at 512² (step 0).
- This is a quality proxy for one block, not an image test.

## The 1024² step

Corrected December 7: the planner's simulation of a steady step (30 layers, 2 noise refiners, the context refiner's sync, the resident blocks, 3 slots, the copies and reads event by event, plus the step's fixed 0.08 s), with the laptop's profile (H2D from pinned RAM 5.33 GB/s, disk 2.39 GB/s), a 5.5 GiB VRAM budget, every weight in the RAM cache and the block time measured here. The 8-bit paths use the FP8 files' sizes (the same bytes as INT8: 8-bit weights and per-row scales), with no dequantization added: FP8's measured block includes it, INT8 has none. The planner times the noise refiners like a layer, a slight overestimate (they see 4096 tokens, not 4224).

| Path | Compute / block | Step, planner | Resident blocks |
|---|---:|---:|---:|
| bf16 | 94.7 ms | 3.12 s | 7 |
| FP8 | 101.1 ms | 3.32 s | 14 |
| INT8 c | 87.2 ms | 2.87 s | 14 |
| INT8 c′ lean | 72.7 ms | 2.41 s | 14 |
| INT8, fused kernels (estimate) | 49.8 ms | 1.67 s | 14 |

Every path is compute-bound at 1024², also with 8 GiB of RAM (8 to 16 blocks cached). The first version of this table took the longer of compute and transfer per block times 34 (bf16 3.22 s, FP8 3.44 s, INT8 2.97 s, lean 2.47 s, fused 1.69 s), and called bf16 and the 8-bit paths disk-bound from the disk; with the resident blocks and the cache, the planner finds none disk-bound at these budgets.

At 512² ([step-estimate-512.json](evidence/int8/step-estimate-512.json)) bf16 is transfer-bound: 1.71 s per step, 8 blocks resident. The 8-bit weights leave room for 17 resident blocks, so fewer are streamed and the 8-bit paths are compute-bound: FP8 1.06 s, INT8 0.77 s, lean 0.65 s. The first version said every path was transfer-bound at 512² and that INT8 gained nothing over FP8 there; it compared one block's compute with one block's copy and ignored the resident blocks.

## The verdict in eager PyTorch

This verdict is for eager PyTorch only. [Ready-made kernels](#ready-made-kernels) below revises it: compiled, the INT8 block meets the threshold.

- **The test fails its threshold.** An INT8 W8A8 block takes 0.92 of the bf16 block as specified, and 0.77 in the leaner eager form, against at most 0.5 required.
- **Fused kernels would not change the answer.** The estimate with them is 0.53, and even a free quantize gives 0.47. A quarter of the block, attention and the elementwise operations, stays bf16 whatever the Linears do.
- **In eager PyTorch, INT8 W8A8 is not worth building into the engine as the replacement for FP8 on Ampere.**

What the test does show:
- **Lean eager INT8 is faster than both bf16 and FP8 at 1024².** It takes 72.7 against 94.7 and 101.1 ms per block: an estimated 2.41 s per step against 3.12 and 3.32 (the planner's simulation).
  - It needs no custom kernels.
  - Its block error is 1.6–1.7 times FP8's at 1024².
  - Whether that error shows in images was not tested. Building it would mean an image-quality test first.
- **FP8 as it runs today is slower than bf16 on compute.** At 1024² from RAM its step is 6% longer than bf16's. It only pays where the weight transfer dominates: at small sizes, where its smaller blocks also leave room for more resident ones.

## Ready-made kernels

December 6, 2026, the same laptop, with ready-made kernels in place of eager PyTorch. The user approved the downloads (9.8 GB) and a separate venv (3.3 GB). Neither touches the project or its venv.

### stable-diffusion.cpp with GGUF weights

stable-diffusion.cpp (sd.cpp) runs Z-Image-Turbo from quantized GGUF files through ggml's CUDA kernels. The test asked whether those ready-made integer kernels make a whole image faster than ours. Evidence in [evidence/int8/sdcpp](evidence/int8/sdcpp/).

**The files.** Each came from an official source, its SHA-256 checked against the one published ([sha256.txt](evidence/int8/sdcpp/sha256.txt)):
- **The program:** release master-1203-da1c031 of github.com/leejet/stable-diffusion.cpp, the CUDA 12 Windows build with its CUDA runtime.
- **The transformer:** `z_image_turbo-Q6_K.gguf` (5.26 GB) from leejet/Z-Image-Turbo-GGUF. It is the largest quant that runs on 6 GB; Q8_0 (6.6 GB) does not fit.
- **The text encoder:** Qwen3-4B-Instruct-2507 Q4_K_M from unsloth, the one the project's wiki recommends.
- **The VAE:** `ae.safetensors` from Comfy-Org/Z-Image-Turbo. The docs point to FLUX.1-schnell's copy, which needs a sign-in to download; the Comfy-Org copy has the same size (335,304,388 bytes).

**The job:**
- the corpus prompt "hanfu", seed 42, 1024², 8 steps, Euler;
- `--cfg-scale 1.0`, which runs no unconditional pass, like our guidance 0;
- the flags the wiki recommends: `--offload-to-cpu` (the weights stay in RAM and go to the GPU as each part runs) and flash attention for the transformer (`--flash-attn off,diffusion=on`, the current form of `--diffusion-fa`);
- the exact commands: [sdrun.sh.txt](evidence/int8/sdcpp/sdrun.sh.txt).

What differs from our runtime:
- **The weights:** Q6_K for the transformer and Q4_K_M for the text encoder, against bf16 for both.
- **The scheduler:** sd.cpp's "discrete" in flow mode, against diffusers' FlowMatchEuler.
- **The random generator:** so the images differ, and there is no PSNR between them.

The log does not say which matrix kernels ran.

**Three runs, then one more with sd.cpp's own SageAttention** ([timing.txt](evidence/int8/sdcpp/timing.txt)):

| | sd.cpp Q6_K (3 runs) | sd.cpp + `--sage-attn` | Ours, bf16 exact |
|---|---:|---:|---:|
| Step, steps 2–8 | 2.87–2.97 s | 2.88–2.96 s | 2.7–3.3 s |
| Step 1 | 11.3–11.8 s | 12.0 s | 5.6 s |
| Denoise, 8 steps | 32.0–32.1 s | 32.3 s | about 28 s |
| Encode, decode | 2.7–2.9 s, 1.8 s | 2.6 s, 1.8 s | 3.1 s, 0.8 s (predicted) |
| Image (sd.cpp: its phases summed; ours: plan, runtime build, encode to decode) | 36.5–36.8 s | 36.7 s | 35.6 s |
| Whole process | 38.3–38.8 s | 38.6 s | 51.2 s |
| VRAM peak (nvidia-smi, whole device) | 4,408 MiB | 4,442 MiB | 4,426 MiB |

Notes on the table:
- **Ours** ran once, right after sd.cpp's third run, in the same thermal state. Its encode and decode times are the plan's predictions: its log gives the whole image and the steps. Its whole-process time includes starting Python and building the runtime, which the web UI does once.
- **The image rows have different boundaries** (corrected December 7). Our 35.6 s starts before the plan and the runtime build (`engine.py`, `started` before `plan` and `_runtime_for`); sd.cpp's 36.6 s is the sum of the phases its log reports. The whole-process times share a boundary: 38–39 s for sd.cpp, 51 s for us.
- **The GPU, in every run:** 1.1–2.0 GHz, 71–79 °C at the end, 85–99 W at most.
- **The images:** [run1.jpg](evidence/int8/sdcpp/run1.jpg) (sd.cpp) and [ours-bf16.jpg](evidence/int8/sdcpp/ours-bf16.jpg) are both coherent renderings of the prompt.

What the runs show:
- **Per image, sd.cpp roughly ties with our exact runtime,** within the timer differences above; over the whole process it is 12 s faster, mostly our Python start and runtime build.
- **Its denoise step is 10% shorter,** with lossy 6-bit weights.
- **Its first step is twice ours.** That step reads the 5 GB of weights from the file.
- **SageAttention changes nothing here.**
- **Its integer kernels do not halve a step.** The step stays near our bf16 compute (2.9 s here against 3.1 s for our bf16 step in the planner's simulation).

### torch.compile, torchao and SageAttention on the block

The block and the inputs are the same as above, and so is the timing: CUDA events, the median of 30 runs, step 3's inputs. Evidence in [evidence/int8/compile](evidence/int8/compile/).

**The venv.** `C:\dev\tools\ao-venv` holds torch 2.15.0+cu132 (the project's build), triton-windows 3.9.0.post30 (the version torch 2.15 asks for), torchao 0.18.0, diffusers 0.43.0 and SageAttention 1.0.6 (Triton kernels, no compiled wheel needed).
- **triton-windows and torchao both work.** The known AttrsDescriptor import error did not occur.
- **torchao's Int8DynamicActivationInt8Weight could not quantize the adaLN Linear.** That Linear has one input row, which `_int_mm` refuses: torchao calls it without padding. The adaLN Linear stays bf16 in torchao's column ([compiled-1.log](evidence/int8/compile/compiled-1.log)).
- **The run that counts is [compiled-3.json](evidence/int8/compile/compiled-3.json).** In [compiled-2.json](evidence/int8/compile/compiled-2.json), dynamo hit its default limit of 8 recompilations: the compiled paths share the block's forward code. Past that limit it silently ran the 4224-token paths in eager mode, and its 4224-token times are not valid. The tool now raises the limit.

| Tokens | bf16 eager | bf16 compiled | torchao W8A8 compiled | manual W8A8 compiled | bf16 + Sage, compiled | manual W8A8 + Sage, compiled |
|---:|---:|---:|---:|---:|---:|---:|
| 4224 | 94.9 ms | 82.3 ms | 43.4 ms | 43.1 ms | 77.1 ms | 39.4 ms |
| 1152 | 24.1 ms | 20.3 ms | 8.8 ms | 9.2 ms | 20.5 ms | 8.7 ms |

Ratios at 4224 tokens:

| Path | To compiled bf16 (the fair baseline) | To eager bf16 (the engine today) |
|---|---:|---:|
| bf16 compiled | 1 | 0.87 |
| torchao W8A8 | 0.53 | 0.46 |
| manual W8A8 | **0.52** | **0.45** |
| bf16 + Sage | 0.94 | 0.81 |
| manual W8A8 + Sage | 0.48 | **0.42** |

The fair Sage comparison is W8A8 + Sage against bf16 + Sage, both compiled: 39.4 / 77.1 = **0.51** (corrected December 7; the first version gave 0.48, against bf16 without Sage).

At 1152 tokens the ratios are 0.44–0.45 and 0.37–0.38, and with Sage 0.43 and 0.36.

- **Fused, INT8 reaches the estimate above.** Inductor fuses the quantize and the rescale into the neighbouring kernels: the block takes 43 ms, against 49.8 ms estimated for fused kernels.
- **torchao and the manual W8A8 give the same time and the same error.**
- **SageAttention (INT8 attention) takes off another 4 ms.**
- **Compiling costs time up front.** The first compile of a path took 28–62 s, and 34–72 s with Sage at 4224 tokens. Each new image size compiles again.

**Numerics.** Against eager bf16, the update's error is:
- compiled bf16 1.0–1.6%;
- compiled W8A8 4.6–5.4% (3.3–3.9% eager);
- bf16 + Sage 1.1–1.7%.

These figures measure distance from eager bf16's own rounding, so they say little about accuracy. Against a float32 block (the same bf16 weights, float32 arithmetic, [fp32ref.json](evidence/int8/compile/fp32ref.json)), the error of the update is:

| | 1024², steps 0/3/7 | 512² |
|---|---:|---:|
| bf16 eager | 3.7 / 2.6 / 2.7% | 3.8 / 2.8 / 2.9% |
| bf16 compiled | 3.7 / 2.6 / 2.7% | 3.8 / 2.9 / 2.9% |
| W8A8 eager | 4.8 / 3.6 / 3.9% | 3.7 / 3.6 / 3.6% |
| W8A8 compiled | 3.6 / 3.2 / 3.4% | 2.6 / 3.0 / 3.2% |

Compiled W8A8 is closer to the exact arithmetic than eager W8A8, probably because it keeps intermediate values in float32 where eager rounds them to bf16. It is not as close as bf16 (corrected December 7): at 1024² it errs 3.2 and 3.4% at steps 3 and 7, against 2.6 and 2.7% for bf16; only at step 0 are they equal. Every path got the exact inputs of one block, so these figures do not show how the error grows over 30 layers and 8 steps; only images can.

**The 1024² step**, from the planner's simulation as above (corrected December 7):

| Path | Step |
|---|---:|
| bf16 eager | 3.12 s |
| bf16 compiled | 2.71 s |
| bf16 + Sage, compiled | 2.55 s |
| W8A8 compiled | 1.46 s |
| W8A8 + Sage, compiled | 1.34 s |

The compiled W8A8 block, 43 ms, is still longer than its 34 ms transfer from RAM, and 14 of the 32 blocks stay resident at 5.5 GiB: the planner finds every path compute-bound.

## The verdict, with ready-made kernels

- **sd.cpp: not worth pursuing.** With 6-bit weights it roughly ties with our exact runtime per image (36.6 against 35.6 s at 1024², timed with different boundaries, 3 runs against 1). Its integer kernels do not make the step much shorter than our bf16.
- **torch.compile: the threshold is met.** A compiled W8A8 block takes 0.45 of the block the engine runs today, and 0.52 of a compiled bf16 block. With SageAttention on both sides: 0.51.
  - The gain comes from fusion: compiled bf16 alone is 0.87.
  - On Windows this needs triton-windows, which installs and works.
- **Worth a next step, before any engine work: a prototype in the runtime.**
  - The whole transformer, compiled, W8A8, in performance mode, with weights streamed as today.
  - It would measure the time per image, the compile time and the recompilations per size, and look at images against the exact profile.
- **The risks to check first:**
  - The runtime binds each block's parameters to streamed buffers before it runs. Under `torch.compile` that may cause recompilations.
  - The first image of each size waits about a minute for the compile.
  - The streamed copy must stay under the compute: 34 ms per block from RAM, against 43 ms of compute.
