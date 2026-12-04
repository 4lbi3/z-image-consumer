"""Per-block GPU timing of DiT steps 0 and 1, synchronizing after each block.

Usage: profile_steps.py SNAPSHOT [SIZE]. Every weight is cached in RAM (22 GiB),
so the block times are compute plus the host-to-device copy of streamed blocks.
Used in Phase 3 to check that there is no Python overhead left to remove.
"""
import sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zimage_consumer.runtime import ConsumerRuntime

size = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
rt = ConsumerRuntime(sys.argv[1], ram_cache_gib=22, prompt_cache_entries=4)
pipe = rt.pipeline
state = {"step": -1, "marks": []}

def mark(label):
    torch.cuda.synchronize()
    state["marks"].append((state["step"], label, time.perf_counter()))

def t_pre(m, a):
    state["step"] += 1
    mark("transformer_start")
pipe.transformer.register_forward_pre_hook(t_pre)
# Registered after the runtime's pre-hook, so _begin_transformer has run.
pipe.transformer.register_forward_hook(lambda m, a, o: mark("transformer_end"))
for name, mods in (("nr", pipe.transformer.noise_refiner), ("cr", pipe.transformer.context_refiner),
                   ("l", pipe.transformer.layers)):
    for i, mod in enumerate(mods):
        mod.register_forward_pre_hook(lambda m, a, n=f"{name}{i}": mark(n + "<"))
        mod.register_forward_hook(lambda m, a, o, n=f"{name}{i}": mark(n + ">"))

prompt = "A red fox in fresh snow, morning light"
for run in range(2):
    state.update(step=-1, marks=[])
    with torch.inference_mode():
        pipe(prompt=prompt, height=size, width=size, num_inference_steps=8, guidance_scale=0.0,
             generator=torch.Generator("cuda").manual_seed(1))
    if run == 0:
        continue
    for step in (0, 1):
        marks = [m for m in state["marks"] if m[0] == step]
        start = marks[0][2]
        print(f"step {step}: total {marks[-1][2] - start:.3f} s")
        previous = start
        rows = []
        for _, label, t in marks[1:]:
            rows.append(f"{label}:{(t - previous) * 1000:.0f}")
            previous = t
        print("  " + " ".join(rows))
