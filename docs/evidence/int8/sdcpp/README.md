# stable-diffusion.cpp at 1024²: evidence

The laptop, December 6, 2026. What these files show is in [docs/int8.md](../../../int8.md#stable-diffusioncpp-with-gguf-weights).

| File | What it holds |
|---|---|
| [sha256.txt](sha256.txt) | The SHA-256 of the release zips (from GitHub's release metadata) and of the three model files (from Hugging Face's LFS metadata). The downloaded files matched every one. |
| [sdrun.sh.txt](sdrun.sh.txt) | The script that ran each job: the sd-cli command and the nvidia-smi sampling (every 250 ms). |
| run1.log, run2.log, run3.log, run-sage.log | sd.cpp's verbose logs, progress bars unrolled. |
| [timing.txt](timing.txt) | Per run: phases, per-step times, wall time, VRAM peak, clocks, temperature, power. |
| run1–3.jpg, run-sage.jpg, ours-bf16.jpg | 384-pixel thumbnails of the 1024² images. |
| [ours-bf16.log](ours-bf16.log) | Our runtime, bf16 exact, same prompt and seed, run right after run3. |

The downloads stay outside the repository, in `C:\dev\tools\sdcpp-test`: 9.8 GB (binaries 1.3 GB, zips 0.9 GB, models 7.6 GB).
