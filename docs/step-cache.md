# Step cache: reusing the transformer's residual on chosen steps

> Wired in 0.2.0: see [performance.md](performance.md#profiles). The engine plans skip 7 for one image in the performance mode, and the planner prices its time, its reserve (`budget.step_cache_reserve`) and its loss. The study below is kept as it was written.

December 7, 2026, on the VAST (RTX 3060 12 GB, sm_86), branch `exp/step-cache`. A quality study for the performance mode: the option is in the runtime, but not wired into the engine, the planner or the UI. Evidence is in [evidence/step-cache](evidence/step-cache/).

**The idea.** It comes from "Skip a Step, Keep the Clip" (bennylabs, [paper](https://bennylabs.org/step-cache/paper/)), proposed on the project's Hugging Face thread. On chosen steps the whole stack of transformer layers is skipped, and the residual of the last full step is added back. The paper measured it on Wan 2.1 at 30 steps. Whether it holds on a model distilled to 8 steps was open:
- cache-dit reports 1.04–1.33× on Qwen-Image-Lightning at 4 steps;
- vLLM-Omni's guide advises against caching for models distilled under 10 steps.

In this runtime a skipped step saves both the computation and the reading of up to 30 blocks.

**The question.** Is a fixed schedule of skipped steps clearly better than the scheduler's own shorter schedule, which costs the same?

**The answer: go, for late steps.**

| Schedule | Mean over 24 items (PSNR, SSIM) | Its control, the same saving | Saving on the laptop (planner) |
|---|---|---|---|
| **skip step 7** | **33.66 dB, 0.973** | 7 steps: 27.09 dB, 0.913. Beaten on 24/24 items in PSNR, 23/24 in SSIM | 2.9 s at 1024², 1.6 s at 512² |
| **skip steps 5 and 7** | **28.54 dB, 0.925** | 6 steps: 23.52 dB, 0.863. Beaten on 24/24 and 23/24 | 5.7 s at 1024², 3.1 s at 512² |

For scale, on the same 24 items:
- the natural variation (the exact computation with another attention backend) is 32.95 dB, 0.964;
- today's FP8 performance pick is 23.35 dB, 0.869.

Skipping step 7 lands inside the natural variation. Skipping steps 5 and 7 is closer to exact than FP8. By eye both keep the exact image's composition and text, which the 7- and 6-step schedules change.

Steps 2–4 are not worth skipping. Neither are three skips: 4+6+7 blurs the details.

## Method

### The option

`ConsumerRuntime(step_cache=[...])`, or `runtime.set_step_cache(steps, noise_refiners=False)` between images ([zimage_consumer/runtime.py](../zimage_consumer/runtime.py)). It takes 1-based step numbers. Step 1 cannot be skipped, since there is no residual before it.

- **On a full step** the runtime keeps the stack's residual: R = (output of the last main layer) − (input of the first main layer). This is at the level of the unified sequence (image and caption tokens), after the refiners and before the final layer. R is kept in float32 on the GPU: 17 MB at 512², 65 MB at 1024². This memory is not yet in the planner's activation reserve.
- **On a skipped step** these parts run as usual:
  - the timestep embedder and the patch embedder;
  - the 2 noise refiners;
  - the context refiner, whose output is already reused exactly (`CachedRefiner`).

  The 30 main layers do not run. The first one returns its input + R, rounded to bf16, and the other 29 pass it on. Then the final layer runs with this step's own timestep.
- **With `noise_refiners=True`** the 2 noise refiners are skipped the same way, with their own residual.
- **The loader does not fetch the skipped blocks.** The transformer's pre-hook queues, for the next step, only the streamed blocks that the step will run (`_step_units`). Blocks that do not run are neither read from disk nor copied to the GPU. They are counted below.
- **Without a schedule nothing changes:**
  - the blocks are wrapped only the first time a schedule is set;
  - after that, with no schedule, the wrappers only call the blocks;
  - the default (`None`) installs nothing.
- **Groups of images** (docs/multi-image.md) refuse the option: it runs one image at a time.

### Measurements

[tools/step_cache_study.py](../tools/step_cache_study.py) builds one runtime and runs the items under every schedule. The images are compared with the 8-step references of the original pipeline (`runs/reference-group`, the same GPU) by [tools/quality.py](../tools/quality.py)'s PSNR and SSIM.

- **No time limits applied:** 11 GiB of VRAM and a 24 GiB RAM cache. Exact mode's bits do not depend on the budget.
- **Checks:**
  - the 24 full 8-step images of the study equal the references pixel for pixel;
  - the step cache's own images do not depend on the budget: see the warm/cold test.
- **Items:**
  - 8 for the screening: `hanfu`, `cat`, `neon_sign` and `chinese_poster`, at 512² and 1024², seed 42;
  - 24 for the finalists: the 12 corpus prompts at 512² and 1024², seed 42. These are the items of the existing FP8 runs (`runs/p4-fp8all`, `runs/p4-fp8dit`) and of the natural variation (`runs/p4-noflash`), whose images were reused.
- **Controls:** `num_inference_steps=7`, 6 and 5 with the pipeline's own sigmas, against the 8-step exact image. A schedule of k skips saves k steps of the main layers, as does a schedule of 8 − k steps (one or two noise refiner blocks aside, see Time).
- **LPIPS was not measured.** Neither `lpips` nor `torchvision` is installed in the environment. LPIPS needs torchvision and the AlexNet weights (about 240 MB), so it was skipped.

## 1. Residual drift (predictor)

One exact 8-step run per item (24 items), the residual kept in memory and reduced to numbers ([summary.json](evidence/step-cache/summary.json), `drift`). The velocity error is teacher-forced: the final layer gets this step's own stack input plus the residual of 1 (or 2) steps before. Its output is compared with the real velocity (relative L2). Means over the 24 items:

| Step | sigma | ‖R‖ / ‖input‖ | R change from step before | cosine | velocity error, reuse of step before | same, noise refiners skipped too | velocity error, reuse of 2 steps before |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 1.000 → 0.955 | 8.1 | – | – | – | – | – |
| 2 | 0.955 → 0.900 | 10.3 | 0.80 | 0.747 | 0.74 | 0.73 | – |
| 3 | 0.900 → 0.833 | 14.5 | 0.72 | 0.845 | 0.83 | 0.83 | 1.70 |
| 4 | 0.833 → 0.750 | 18.1 | 0.42 | 0.943 | 0.47 | 0.47 | 1.49 |
| 5 | 0.750 → 0.643 | 20.7 | 0.29 | 0.969 | 0.32 | 0.33 | 0.82 |
| 6 | 0.643 → 0.500 | 22.0 | 0.22 | 0.979 | 0.24 | 0.25 | 0.54 |
| 7 | 0.500 → 0.300 | 23.0 | 0.20 | 0.983 | 0.24 | 0.25 | 0.46 |
| 8 | 0.300 → 0.000 | 22.4 | 0.19 | 0.982 | 0.28 | 0.29 | 0.50 |

- **The stack is far from the identity.** Its output is 8 to 23 times its input, so the output of a skipped step is almost all old residual. A reused residual errs on the velocity by 24–83% per step. FP8's per-step error is about 6% ([w8a8-quality.md](w8a8-quality.md)), so a skipped step is 4 to 14 times worse.
- **The residual settles from step 4 on:** its change from the step before falls from 0.80 to 0.20, and the cosine rises from 0.75 to 0.98. That predicts the order the images show: steps 5–7 reuse well, steps 2–3 badly.
- **Reusing a residual two steps old doubles the error** (0.46–1.70). Two consecutive skips are therefore worse than two skips apart.
- **The noise refiners add almost nothing:** reusing their residual too raises the error by 0.01–0.02.
- **The proxy does not rank the late steps by itself.** Step 8's error is a little higher than step 7's, and its Euler step is the largest (0.3 of the 1.0 sigma range). Step 7 was the best skip in the images. The order of the images below is the measure.

## 2. Single skips against 7 steps

The 8 screening items ([summary.json](evidence/step-cache/summary.json), `quality`):

| Schedule | PSNR dB, SSIM (8 items) | 512² | 1024² | pixels > 16 | beats 7 steps (PSNR, SSIM) |
|---|---|---|---|---:|---|
| skip 2 | 18.55, 0.762 | 18.56, 0.748 | 18.53, 0.777 | 35.3% | 0/8, 0/8 |
| skip 3 | 23.20, 0.833 | 22.82, 0.826 | 23.58, 0.839 | 19.5% | 1/8, 0/8 |
| skip 4 | 27.04, 0.914 | 26.21, 0.900 | 27.87, 0.927 | 8.0% | 4/8, 3/8 |
| skip 5 | 30.51, 0.952 | 29.44, 0.941 | 31.58, 0.963 | 4.3% | 6/8, 6/8 |
| skip 6 | 32.69, 0.969 | 31.78, 0.964 | 33.59, 0.973 | 2.6% | 8/8, 7/8 |
| **skip 7** | **33.61, 0.973** | 32.61, 0.969 | 34.62, 0.977 | 1.9% | **8/8, 7/8** |
| skip 2, noise refiners too | 18.60, 0.764 | 18.62, 0.752 | 18.57, 0.776 | 35.2% | 0/8, 0/8 |
| skip 3, noise refiners too | 23.13, 0.831 | 22.77, 0.825 | 23.49, 0.837 | 20.0% | 1/8, 0/8 |
| skip 4, noise refiners too | 27.03, 0.914 | 26.22, 0.900 | 27.84, 0.927 | 8.0% | 4/8, 3/8 |
| skip 5, noise refiners too | 30.44, 0.951 | 29.38, 0.940 | 31.50, 0.961 | 4.4% | 6/8, 6/8 |
| skip 6, noise refiners too | 32.55, 0.967 | 31.64, 0.962 | 33.46, 0.972 | 2.7% | 8/8, 7/8 |
| skip 7, noise refiners too | 33.32, 0.971 | 32.34, 0.966 | 34.29, 0.975 | 2.0% | 8/8, 7/8 |
| *7 steps (the control)* | *27.09, 0.926* | *28.45, 0.945* | *25.74, 0.908* | *8.5%* | |
| *6 steps* | *22.93, 0.873* | *23.75, 0.884* | *22.10, 0.862* | *15.8%* | |
| *FP8 transformer + text encoder* | *23.76, 0.884* | *24.36, 0.894* | *23.16, 0.874* | *14.4%* | |

- **A late skip beats 7 steps clearly:** step 7 by 6.5 dB and 0.047 SSIM, step 6 by 5.6 dB.
- **Step 4 only ties with 7 steps.** It is better at 1024² and worse at 512². Steps 2 and 3 are far worse.
- **Skipping the noise refiners too costs 0.1–0.3 dB** and saves 2 more blocks per skipped step, about 0.19 s at 1024² on the laptop (below).

## 3. Pairs against 6 steps

All the pairs of steps 3–7 that the drift does not rule out, on the 8 screening items:

| Schedule | PSNR dB, SSIM (8 items) | 512² | 1024² | pixels > 16 | beats 6 steps (PSNR, SSIM) |
|---|---|---|---|---:|---|
| skip 3+5 | 22.38, 0.781 | 21.97, 0.772 | 22.80, 0.790 | 29.1% | 3/8, 2/8 |
| skip 3+6 | 22.56, 0.795 | 22.23, 0.788 | 22.89, 0.801 | 26.1% | 3/8, 2/8 |
| skip 4+5 | 22.79, 0.768 | 22.06, 0.744 | 23.52, 0.792 | 35.5% | 4/8, 1/8 |
| skip 4+6 | 25.84, 0.880 | 25.12, 0.865 | 26.55, 0.894 | 10.8% | 7/8, 4/8 |
| skip 4+7 | 25.79, 0.876 | 25.18, 0.861 | 26.41, 0.890 | 11.2% | 7/8, 3/8 |
| skip 5+6 | 25.39, 0.852 | 24.48, 0.830 | 26.31, 0.873 | 15.1% | 5/8, 3/8 |
| **skip 5+7** | **28.33, 0.917** | 27.51, 0.904 | 29.15, 0.930 | 6.7% | **8/8, 7/8** |
| skip 6+7 | 26.66, 0.884 | 25.99, 0.870 | 27.32, 0.897 | 12.9% | 8/8, 3/8 |
| *6 steps (the control)* | *22.93, 0.873* | *23.75, 0.884* | *22.10, 0.862* | *15.8%* | |

- **Steps 5 and 7 win clearly:** +5.4 dB and +0.044 SSIM over 6 steps, and in PSNR even over 7 steps.
- **Consecutive skips (4+5, 5+6, 6+7) lose to skips apart:** the second step reuses a residual two steps old.

## 4. The finalists on 24 items

The 12 prompts of the corpus at 512² and 1024², with the FP8 runs and the natural variation on the same items:

| Schedule | PSNR dB, SSIM (24 items) | 512² | 1024² | pixels > 16 | beats its N-step control (PSNR, SSIM) |
|---|---|---|---|---:|---|
| **skip 7** | **33.66, 0.973** | 32.86, 0.970 | 34.47, 0.976 | 2.5% | **24/24, 23/24** (7 steps) |
| skip 6 | 32.72, 0.966 | 31.77, 0.961 | 33.67, 0.971 | 3.5% | 24/24, 23/24 (7 steps) |
| skip 5 | 30.60, 0.949 | 29.57, 0.939 | 31.62, 0.958 | 5.4% | 22/24, 20/24 (7 steps) |
| *7 steps* | *27.09, 0.913* | *27.56, 0.919* | *26.61, 0.907* | *10.1%* | |
| **skip 5+7** | **28.54, 0.925** | 27.77, 0.915 | 29.30, 0.936 | 7.7% | **24/24, 23/24** (6 steps) |
| skip 5+7, noise refiners too | 28.36, 0.923 | 27.59, 0.912 | 29.13, 0.933 | 8.0% | 24/24, 23/24 (6 steps) |
| skip 6+7 | 26.79, 0.900 | 26.14, 0.889 | 27.45, 0.911 | 13.8% | 22/24, 13/24 (6 steps) |
| skip 4+6 | 26.49, 0.895 | 25.98, 0.886 | 27.00, 0.905 | 11.5% | 21/24, 16/24 (6 steps) |
| *6 steps* | *23.52, 0.863* | *23.79, 0.867* | *23.25, 0.859* | *17.1%* | |
| skip 4+6+7 | 24.05, 0.833 | 23.65, 0.822 | 24.45, 0.843 | 30.4% | 21/24, 12/24 (5 steps) |
| *5 steps* | *21.53, 0.822* | *21.48, 0.817* | *21.58, 0.828* | *22.8%* | |
| *FP8 transformer + text encoder (today's performance pick)* | *23.35, 0.869* | *23.95, 0.877* | *22.75, 0.861* | *15.9%* | |
| *FP8 transformer only* | *24.11, 0.873* | *24.57, 0.876* | *23.64, 0.869* | *15.2%* | |
| *Natural variation (another attention backend)* | *32.95, 0.964* | *33.48, 0.972* | *32.41, 0.956* | *3.7%* | |

Per item (PSNR dB, SSIM against the exact image):

| Item | skip 7 | 7 steps | skip 5+7 | 6 steps | skip 4+6+7 | 5 steps | FP8 (performance pick) |
|---|---:|---:|---:|---:|---:|---:|---:|
| anime-1024-s42 | 34.13, 0.981 | 26.36, 0.913 | 29.37, 0.956 | 23.29, 0.863 | 24.61, 0.904 | 20.89, 0.820 | 19.69, 0.792 |
| anime-512-s42 | 31.85, 0.967 | 19.20, 0.757 | 26.24, 0.914 | 18.28, 0.708 | 22.71, 0.846 | 17.51, 0.682 | 19.04, 0.763 |
| cat-1024-s42 | 35.03, 0.983 | 32.76, 0.976 | 30.40, 0.959 | 26.89, 0.943 | 24.81, 0.871 | 23.83, 0.899 | 26.85, 0.936 |
| cat-512-s42 | 34.09, 0.978 | 28.21, 0.931 | 29.72, 0.952 | 22.36, 0.857 | 24.18, 0.870 | 20.45, 0.814 | 23.00, 0.844 |
| chinese_poster-1024-s42 | 35.35, 0.990 | 23.05, 0.934 | 29.58, 0.968 | 19.31, 0.888 | 23.74, 0.900 | 18.67, 0.869 | 19.31, 0.888 |
| chinese_poster-512-s42 | 33.38, 0.988 | 27.80, 0.969 | 27.23, 0.953 | 24.66, 0.947 | 22.52, 0.862 | 19.44, 0.852 | 24.97, 0.944 |
| food-1024-s42 | 34.79, 0.982 | 28.46, 0.958 | 30.08, 0.958 | 26.79, 0.941 | 25.00, 0.890 | 24.20, 0.911 | 21.42, 0.903 |
| food-512-s42 | 33.31, 0.975 | 30.15, 0.967 | 28.47, 0.941 | 26.35, 0.937 | 24.72, 0.872 | 22.29, 0.875 | 26.94, 0.929 |
| hanfu-1024-s42 | 33.04, 0.974 | 24.91, 0.937 | 27.95, 0.928 | 22.33, 0.901 | 23.65, 0.811 | 20.76, 0.868 | 24.88, 0.917 |
| hanfu-512-s42 | 30.84, 0.966 | 29.91, 0.966 | 27.18, 0.923 | 24.18, 0.911 | 22.66, 0.787 | 24.43, 0.903 | 23.11, 0.901 |
| interior-1024-s42 | 35.09, 0.981 | 23.17, 0.845 | 29.18, 0.947 | 19.76, 0.760 | 24.59, 0.892 | 18.55, 0.719 | 20.32, 0.777 |
| interior-512-s42 | 33.10, 0.973 | 23.53, 0.872 | 27.64, 0.921 | 22.19, 0.817 | 24.14, 0.853 | 19.99, 0.755 | 23.48, 0.844 |
| landscape-1024-s42 | 33.44, 0.970 | 30.63, 0.958 | 29.29, 0.929 | 26.21, 0.914 | 24.83, 0.828 | 25.04, 0.887 | 24.74, 0.905 |
| landscape-512-s42 | 33.76, 0.969 | 30.90, 0.956 | 29.00, 0.924 | 24.20, 0.882 | 24.39, 0.816 | 22.59, 0.843 | 24.93, 0.890 |
| long_scene-1024-s42 | 29.22, 0.943 | 18.68, 0.717 | 22.73, 0.836 | 16.28, 0.615 | 18.87, 0.704 | 15.48, 0.574 | 17.39, 0.674 |
| long_scene-512-s42 | 27.30, 0.932 | 20.66, 0.806 | 20.84, 0.800 | 19.06, 0.747 | 18.17, 0.683 | 17.21, 0.661 | 18.61, 0.746 |
| macro-1024-s42 | 34.31, 0.980 | 28.40, 0.961 | 30.25, 0.943 | 24.62, 0.928 | 25.33, 0.821 | 22.97, 0.907 | 26.45, 0.942 |
| macro-512-s42 | 32.82, 0.973 | 29.07, 0.960 | 29.29, 0.932 | 23.10, 0.903 | 24.75, 0.831 | 21.88, 0.876 | 23.77, 0.920 |
| neon_sign-1024-s42 | 35.04, 0.962 | 22.25, 0.783 | 28.68, 0.863 | 19.87, 0.717 | 23.81, 0.633 | 19.11, 0.686 | 21.59, 0.755 |
| neon_sign-512-s42 | 32.14, 0.945 | 27.86, 0.913 | 25.91, 0.788 | 23.82, 0.819 | 22.59, 0.581 | 20.59, 0.717 | 26.36, 0.886 |
| portrait-1024-s42 | 35.58, 0.983 | 26.48, 0.920 | 30.87, 0.964 | 23.27, 0.876 | 25.86, 0.922 | 21.97, 0.852 | 26.50, 0.930 |
| portrait-512-s42 | 34.44, 0.978 | 28.85, 0.946 | 29.28, 0.948 | 25.38, 0.900 | 25.97, 0.907 | 22.65, 0.859 | 27.52, 0.923 |
| product-1024-s42 | 38.57, 0.991 | 34.18, 0.978 | 33.23, 0.978 | 30.35, 0.956 | 28.29, 0.947 | 27.48, 0.939 | 23.86, 0.906 |
| product-512-s42 | 37.28, 0.993 | 34.63, 0.987 | 32.49, 0.984 | 31.84, 0.977 | 26.96, 0.960 | 28.78, 0.961 | 25.72, 0.932 |

- **The screening held on the 16 new items.** The ranking of the finalists did not change, and their means moved by 0.65 dB at most (skip 7: 33.61 → 33.66 dB).
- **Skip 5+7 is closer to exact than FP8 on 23 of the 24 items, in PSNR and in SSIM.** The exception is `neon_sign-512`: 25.9 against 26.4 dB, SSIM 0.788 against 0.886. The hardest item for every schedule is `long_scene`, a busy market square: 22.7 dB at 1024², against 17.4 dB for FP8.
- **The triple 4+6+7 is not worth offering.** It beats 5 steps by 2.5 dB in PSNR, but only on 12/24 items in SSIM, and 30% of its pixels move by more than 16. By eye it keeps the exact image's layout but softens the fine detail: the hanfu headdress and the shop's interior blur ([triple-crops.jpg](evidence/step-cache/triple-crops.jpg)).

### By eye

- **Sheets:**
  - [overview.jpg](evidence/step-cache/overview.jpg): 9 items; columns exact, skip 7, skip 5+7, 7 steps, 6 steps, FP8;
  - [crops.jpg](evidence/step-cache/crops.jpg): the same columns at full resolution, on the neon shop, the poster's characters, the hanfu headdress and the cat's eyes;
  - [grid-skip-7.jpg](evidence/step-cache/grid-skip-7.jpg) and [grid-skip-5+7.jpg](evidence/step-cache/grid-skip-5+7.jpg): exact, candidate and their difference ×4.
- **Skip 7 is the exact image** at any size one looks at. The differences are at the level of single hairs and grains.
- **Skip 5+7 keeps the composition, the objects and the text.**
  - The neon shop has the same bench, the same clerk and the same interior.
  - The poster keeps the exact image's three lines of characters, its stray extra 中 included.
  - The headdress has the same structure, its filigree a little different.
  - The cat's eyes and whiskers are those of exact.
  - At 512² the neon shop's interior is darker and less sharp. That is the one item where FP8 is closer.
- **The shorter schedules change the composition, not only the details.**
  - With 7 and 6 steps, red stools and another counter appear in the neon shop (1024²).
  - With 6 steps (and with FP8) the 1024² poster loses the extra 中, and at 512² it gains a stray dot after 快乐.
  - The anime cyclist's pose changes with 7 steps.
- **No artefacts** with skip 7 or 5+7: no noise, banding, colour shift or broken text. All the text stays legible in every schedule.

## 5. Bytes not read, and time

### Bytes, measured

`hanfu-1024-s42` under the laptop's VRAM (`--vram 5.5`), without a RAM cache, so that every streamed block is read from disk at every step. There are 9 resident blocks, so 23 streamed per step: 22 main layers and one noise refiner (the other one is resident). Numbers from the runtime's I/O counters ([bytes.jsonl](evidence/step-cache/bytes.jsonl)):

| Image (warm prompt cache) | Disk and H2D bytes | Blocks streamed | Against 8 steps |
|---|---:|---:|---:|
| 8 steps | 71.02 GB | 187 | – |
| skip 4 | 63.06 GB | 165 | −7.96 GB, −22 blocks |
| skip 4, noise refiners too | 62.70 GB | 164 | −8.32 GB, −23 blocks |
| skip 3+5 | 55.10 GB | 143 | −15.92 GB, −44 blocks |
| 7 steps | 62.70 GB | 164 | −8.32 GB, −23 blocks |

- A skipped step reads none of the main layers it skips: 22 blocks of 362 MB (with the noise refiners, all 23 of a step).
- The step cache with noise refiners reads exactly what 7 steps read.

### Time, in the planner's model

No time was measured on the VAST. `planner` simulates steps 2 to 8 through the planner's streaming model (`budget.simulate`), with and without the skipped steps. It uses the laptop's profile (`logs/df11-laptop/profile.json`) and the planner's own plan for each budget: residents, RAM cache and slots ([planner-laptop.json](evidence/step-cache/planner-laptop.json)).

| Laptop, exact bf16 | Plan | Steps 2–8 | Saving per skipped step | With the noise refiners | Bytes not read per skipped step (disk) |
|---|---:|---:|---:|---:|---:|
| 512², 5.5 / 8 GiB (disk-bound) | 19.5 s | 12.1 s | 1.56 s | 1.63 s | 8.3 GB (2.9 GB) |
| 1024², 5.5 / 8 GiB | 29.8 s | 22.1 s | 2.86 s | 3.05 s | 8.7 GB (6.9 GB) |
| 1024², 5.5 / 4 GiB | 31.5 s | 22.1 s | 2.86 s | 3.05 s | 8.3 GB (6.9 GB) |
| 1024², 4.0 / 6 GiB | 31.2 s | 22.6 s | 2.92 s | 3.11 s | 10.5 GB (6.9 GB) |

- The saving is linear in the number of skipped steps (skip 5+7: 5.7 s at 1024², 3.1 s at 512²). The model does not see which step is skipped.
- **Skip 7** brings the 1024² image from 29.8 s to about 26.9 s (−10%), and the 512² image from 19.5 to 18.0 s.
- **Skip 5+7** brings them to about 24.0 s (−19%) and 16.4 s (−16%).
- **With the compiled INT8 transformer** of [w8a8-quality.md](w8a8-quality.md) a step is about 1.4 s, so a skipped step saves about that.
- **The model does not price the residual:** 65 MB of VRAM at 1024² (17 MB at 512²), and one float32 add per skipped step.
- **The planner is not changed.** To offer the option it would need:
  - steps × (step time) minus the skipped ones;
  - that VRAM in the activation reserve;
  - a loss price (below).

## 6. Warm against cold

Suggested by bennylabs: the same image in a cold process (empty prompt cache, empty RAM cache, the first image of the process) and in a warm one. `hanfu-1024-s42` at 5.5 GiB of VRAM with a 6 GiB RAM cache, in two processes in opposite orders ([warmcold-a.jsonl](evidence/step-cache/warmcold-a.jsonl), [warmcold-b.jsonl](evidence/step-cache/warmcold-b.jsonl)):

| Process | Images, in order | SHA-256 of the pixels |
|---|---|---|
| A | exact (cold: prompt cache miss, 34.7 GB from disk); exact (warm: 21.3 GB from disk); skip 4; skip 4 | exact `57d672fe…` twice; skip 4 `a2dd256e…` twice |
| B | skip 4 (cold: prompt cache miss, 32.5 GB from disk); skip 4 (warm: 19.2 GB); exact; exact | skip 4 `a2dd256e…` twice; exact `57d672fe…` twice |

- **Exact mode is identical cold and warm, in both processes.** That includes after step-cache images in the same process. It is the reference's `image.rgb8` (`57d672feb188e82e…`) bit for bit.
- **The step-cache image is identical cold and warm in both processes,** whether it is the first image of its process or follows exact images.
- The no-RAM-cache run of section 5 gives the same two hashes. The bits depend neither on where the weights come from nor on the budget.

## Verdict

- **Go for a performance-mode step cache with late skips.** Both schedules beat their shorter-schedule control on every item measured (24/24 in PSNR) and stay closer to exact than FP8:
  - **skip step 7** saves one step: 2.9 s at 1024² on the laptop, 1.6 s at 512². Its image is within the natural variation of exact (33.7 dB against 33.0 dB). This is the obvious first offer, nearly free in quality.
  - **skip steps 5 and 7** saves two steps: 5.7 s and 3.1 s. Its image is a close variant (28.5 dB, 0.925), with exact's composition and text, closer than FP8 (23.4 dB) on 23 of 24 items.
- **Not to offer:**
  - skips of steps 2–4: they lose to, or only tie with, the shorter schedule;
  - consecutive pairs (4+5, 5+6, 6+7);
  - the triple 4+6+7, which softens detail.
- **The noise refiners:** skipping them too saves 2 more blocks (0.19 s at 1024²) for 0.1–0.3 dB. Either is defensible. Offering the layers-only schedule keeps the 2 refiners as a safety margin at almost no cost.
- **For the planner**, by the loss scale of [performance.md](performance.md) (tiled decode at about 42 dB has loss 1, FP8 at about 24 dB has loss 4), a price could be:
  - **loss 1 for skip 7**, as close as the natural variation;
  - **loss 3 for skip 5+7.**

  Both could combine with FP8 or the compiled INT8 transformer. Their joint quality was not measured.
- **Not done:**
  - wiring into the engine, the planner (its time, reserve and loss) and the UI;
  - laptop timing;
  - LPIPS;
  - more seeds;
  - wide sizes;
  - the combination with FP8 or INT8.

## Files

- **Shared core file touched:** [zimage_consumer/runtime.py](../zimage_consumer/runtime.py) only. `streaming.py`, `budget.py` and `engine.py` are as in `experimental`. Every edit:
  1. new `StepCache`, `stack_residual`, `apply_residual`, `StepCachedBlock`, `install_step_cache`;
  2. `ConsumerRuntime.__init__`: `step_cache=None` argument, `self.step_cache = None`;
  3. new `set_step_cache` (wraps the blocks the first time, records the schedule in `options`) and `_step_units` (the streamed blocks a step runs);
  4. `_hook`: the timed resident block runs at `timing_step` (default 1, as before) instead of the literal step 1;
  5. `_transformer_pre_hook`: with a step cache, sets its step and queues `_step_units(next step)`. Without one, the old line runs unchanged;
  6. `_begin_transformer`: with a step cache, resets it and sets `timing_step` to the first step after step 1 that runs the timed block;
  7. `_end_transformer`: the timing is read only once `timing_step` was reached (the same condition as before when it is 1), and the transformer record gets `step_cache` with the number of stacks skipped;
  8. `generate_group`: refuses a step cache for groups of more than one image.
- **Tests:** [tests/test_step_cache.py](../tests/test_step_cache.py), 8 CPU tests:
  - without a schedule a small real `ZImageTransformer2DModel` gives the same bits, wrapped or not;
  - the residual logic on toy blocks and on that model (blocks not called, input + R, the residual replaced at each full step);
  - the noise-refiner option;
  - the prefetch with and without a schedule.

  All 228 tests of the suite pass.
- **Tool:** [tools/step_cache_study.py](../tools/step_cache_study.py) (`run`, `report`, `sheet`, `planner`).
- **On the VAST:** the runs (`a`, `pairs`, `b`, `bytes`, `warmcold-*`, `sheets`; 335 MB of PNGs) are kept in the worker's own directory, outside the shared run directory.
