"""The compiled-block prototype on the laptop: the gates of docs/compiled.md.

``stream``: the streamed path's correctness and overlap (gate 1). Real layers of the
transformer, with their own weights, run through the shared compiled block function
twice: resident (each layer in its own GPU buffer) and streamed through two slots by
the runtime's own ``StreamPhase`` (loader thread, copy stream, slot events), weights
from the pinned RAM cache or from the disk. Every layer gets the same real input
(``layers.15``'s input at step 3 of hanfu, 1024², from ``tools/int8_probe.py capture``).
Checks that the streamed outputs equal the resident ones bit for bit, and that no
graph is compiled after the first call. Traces, on the compute stream, when each
layer's weights were ready (after its slot's copy) and when its compute ended: the
gap between a layer's ready and the previous layer's end is transfer left exposed.

``images``: whole 8-step images with ``ConsumerRuntime`` (gate 2), with a
configuration from ``budget.plan``: the planner's performance pick, or a compiled
mode with the slots and cache the planner gives its weights. Each image is timed from
the pipeline call to the decoded image (text encode, transformer, decode; the runtime
built before), the same boundaries for every configuration.

    python tools/compiled_probe.py stream --mode bf16 --capture logs/int8/capture-1024.pt
    python tools/compiled_probe.py images --config compiled-w8a8 --items hanfu-1024-s42 --repeat 3
"""

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
# Models, logs and the machine profile: relative to the working directory (the main checkout).

from zimage_consumer import budget  # noqa: E402
from zimage_consumer.compiled import CompiledBlocks, policy_from  # noqa: E402

MiB = 2**20
GiB = 2**30
STEPS = 8


def gpu_state():
    fields = "clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return dict(zip(fields.split(","), (v.strip() for v in out.split(","))))


def device_used_mib():
    free, total = torch.cuda.mem_get_info()
    return (total - free) // MiB


# ---- gate 1: the streamed path ----------------------------------------------------------------

def build_layers(transformer_dir, layers, blocks):
    from diffusers.models.transformers.transformer_z_image import ZImageTransformerBlock
    from zimage_consumer.runtime import _empty_module
    from zimage_consumer.streaming import Unit
    from zimage_consumer.weights import index_directory
    config = json.loads((transformer_dir / "config.json").read_text(encoding="utf-8"))
    refs = index_directory(transformer_dir)
    modules = [_empty_module(lambda i=i: ZImageTransformerBlock(i, config["dim"], config["n_heads"],
                                                                config["n_kv_heads"], config["norm_eps"],
                                                                config["qk_norm"])) for i in layers]
    blocks.prepare(modules)
    units = [Unit(f"dit.layers.{i}", m, {name: refs[f"layers.{i}.{name}"] for name, _ in m.named_parameters()})
             for i, m in zip(layers, modules)]
    blocks.install(modules)
    return modules, units


def stream(args):
    from zimage_consumer.streaming import Engine, StreamPhase
    snapshot = Path(args.snapshot)
    transformer_dir = Path(args.int8_dir) / "transformer" if args.mode == "w8a8" else snapshot / "transformer"
    capture = torch.load(args.capture)
    inputs = capture["captured"][args.step]
    x, freqs, adaln = (inputs[k].cuda() for k in ("x", "freqs_cis", "adaln_input"))
    exact = inputs["output"].cuda()  # the runtime's exact bf16 output of layers.15 on this input
    blocks = CompiledBlocks(args.mode, sage=args.sage, real_rope=not args.complex_rope)
    layers = [int(v) for v in args.layers.split(",")]
    modules, units = build_layers(transformer_dir, layers, blocks)
    result = {"mode": args.mode, "sage": args.sage, "layers": layers, "tokens": x.shape[1], "step": args.step,
              "unit_MiB": round(units[0].weight_bytes / MiB, 1), "gpu_before": gpu_state()}

    def run(module):
        return module(x, None, freqs, adaln)

    with torch.inference_mode():
        # Resident: each layer in its own buffer; the reference outputs and the pure compute time.
        engine = Engine(max(u.host_bytes for u in units), io="direct", cache_plan=[u.name for u in units])
        buffers = [engine.load_resident(u) for u in units]
        started = time.perf_counter()
        resident = [run(m) for m in modules]
        torch.cuda.synchronize()
        result["first_call_s"] = round(time.perf_counter() - started, 2)
        result["compiles_first_round"] = blocks.compiles
        if 15 in layers:
            out = resident[layers.index(15)].float()
            ref = exact.float()
            result["layer15_vs_exact"] = {
                "rel_l2": round(((out - ref).norm() / ref.norm()).item(), 5),
                "update_rel_l2": round(((out - ref).norm() / (ref - x.float()).norm()).item(), 5)}
        for _ in range(3):  # warm
            [run(m) for m in modules]
        events = []
        for _ in range(args.rounds):
            for m in modules:
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                run(m)
                end.record()
                events.append((start, end))
        torch.cuda.synchronize()
        resident_ms = [s.elapsed_time(e) for s, e in events]
        result["resident"] = {"block_ms_median": round(statistics.median(resident_ms), 2),
                              "block_ms_min": round(min(resident_ms), 2)}
        for u in units:
            u.unbind()
        del buffers
        torch.cuda.empty_cache()

        for source in args.sources.split(","):
            if source == "disk":
                engine.set_cache_plan([])
            phase = StreamPhase(engine, units, slot_count=args.slots)
            torch.cuda.reset_peak_memory_stats()
            engine.stats = type(engine.stats)()
            compiles = blocks.compiles
            rounds = args.rounds + 1
            phase.extend(units * rounds)
            trace, equal = [], []
            started = time.perf_counter()
            for number in range(rounds):
                for i, (m, u) in enumerate(zip(modules, units)):
                    phase.acquire(u)
                    ready, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    ready.record()  # after the wait for the slot's copy: the weights are there
                    out = run(m)
                    end.record()
                    phase.release(u)
                    if number == 0:
                        equal.append(torch.equal(out.view(torch.int16), resident[i].view(torch.int16)))
                    elif number >= 1:
                        trace.append((ready, end))
                if number == 0:
                    torch.cuda.synchronize()
                    timed_from = time.perf_counter()
                    stats_from = engine.stats.as_dict()
            torch.cuda.synchronize()
            wall = time.perf_counter() - timed_from
            phase.close()
            stats = engine.stats.as_dict()
            compute = [r.elapsed_time(e) for r, e in trace]
            gaps = [trace[i - 1][1].elapsed_time(trace[i][0]) for i in range(1, len(trace))]
            count = len(trace)
            result[f"streamed_{source}"] = {
                "slots": args.slots, "outputs_equal_resident": all(equal), "layers_compared": len(equal),
                "compiles_while_streaming": blocks.compiles - compiles,
                "block_ms_median": round(statistics.median(compute), 2),
                "per_block_wall_ms": round(1000 * wall / count, 2),
                "exposed_gap_ms_median": round(statistics.median(gaps), 2),
                "exposed_gap_ms_total": round(sum(max(0.0, g) for g in gaps), 1),
                "exposed_share": round(sum(max(0.0, g) for g in gaps) / (1000 * wall), 3),
                "timed_blocks": count,
                "wait_seconds": round(stats["wait_seconds"] - stats_from["wait_seconds"], 3),
                "h2d_GBps": round((stats["h2d_bytes"] - stats_from["h2d_bytes"]) / 1e9 / wall, 2),
                "disk_bytes": stats["disk_bytes"] - stats_from["disk_bytes"],
                "peak_allocated_MiB": torch.cuda.max_memory_allocated() // MiB,
            }
        engine.close()
    result["compiled"] = blocks.report()
    result["gpu_after"] = gpu_state()
    text = json.dumps(result, indent=1)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8", newline="\n")


# ---- gate 2: images ---------------------------------------------------------------------------

CONFIGS = ("exact", "performance", "fp8-dit", "compiled-bf16", "compiled-w8a8", "compiled-w8a8-sage",
           "compiled-bf16-sage")


def plan_for(config, args, width, height, caption_tokens):
    """(plan, transformer_dir, text_encoder_dir, compiled blocks or None) of a configuration."""
    snapshot = Path(args.snapshot)
    inventory = budget.Inventory.from_snapshot(snapshot)
    machine = budget.Machine.load(args.machine)
    options = {"caption_tokens": caption_tokens, "prompt_cached": False}
    if config == "exact":
        plan = budget.plan(inventory, machine, width, height, args.vram, args.ram, **options)
    elif config == "performance":  # what the engine's planner picks (engine._plan_options, a fresh runtime)
        plan = budget.plan(inventory, machine, width, height, args.vram, args.ram, mode="performance",
                           fp8=budget.fp8_inventory(snapshot, Path(args.fp8_dir)),
                           lossless=budget.lossless_inventory(snapshot), first_image=True, **options)
    elif config == "fp8-dit":  # today's FP8 transformer, the rest as exact: for the visual comparison
        fp8 = budget.fp8_inventory(snapshot, Path(args.fp8_dir))
        plan = budget.plan(inventory.mixed(dit=fp8), machine, width, height, args.vram, args.ram, **options)
        plan["profile"] = {"dit": "fp8", "text": "bf16", "decode": "exact"}
    else:
        # The planner as it would price a compiled mode: the profile's block time scaled to
        # the compiled block measured at 1024² (gate 1), no dequantization; the bf16 mode may
        # take the compressed weights (decoded to the same bytes), as the exact mode does.
        mode = "w8a8" if "w8a8" in config else "bf16"
        block_ms = args.block_ms or {"bf16": 81.3, "w8a8": 42.0}[mode]
        scale = block_ms / 1000 / machine.block_seconds(budget.dit_tokens(1024, 1024, caption_tokens))
        import dataclasses
        machine = dataclasses.replace(machine, block_a=machine.block_a * scale, block_b=machine.block_b * scale,
                                      dequant_Bps=float("inf"))
        if mode == "w8a8":
            planned = inventory.mixed(dit=budget.Inventory.from_snapshot(
                snapshot, transformer_dir=Path(args.int8_dir) / "transformer"))
            plan = budget.plan(planned, machine, width, height, args.vram, args.ram, **options)
        else:
            plan = budget.plan(inventory, machine, width, height, args.vram, args.ram,
                               lossless=budget.lossless_inventory(snapshot), first_image=True, **options)
        weights = "lossless" if plan["profile"]["dit"] == "lossless" else mode
        plan["profile"] = {"dit": mode + "-compiled" + ("+sage" if "sage" in config else ""), "text": "bf16",
                           "decode": "exact", "weights": weights}
        plan["block_ms_planned"] = block_ms
    profile = plan["profile"]
    dirs = {"fp8": Path(args.fp8_dir), "w8a8-compiled": Path(args.int8_dir),
            "w8a8-compiled+sage": Path(args.int8_dir), "lossless": snapshot.parent / (snapshot.name + "-lossless")}
    key = "lossless" if profile.get("weights") == "lossless" else profile["dit"]
    transformer = dirs[key] / "transformer" if key in dirs else None
    text = Path(args.fp8_dir) / "text_encoder" if profile["text"] == "fp8" else None
    blocks = None
    if config.startswith("compiled"):
        policy, outlier_k, rotate = None, 0, 0
        if "w8a8" in config:  # a variant may keep some Linears in bf16 (docs/w8a8-quality.md)
            marker = json.loads((Path(args.int8_dir) / "transformer" / "CONVERSION_INT8.json").read_text(
                encoding="utf-8"))
            policy = policy_from(marker.get("policy"))
            outlier_k = (marker.get("policy") or {}).get("outliers", 0)
            rotate = (marker.get("policy") or {}).get("rotate", 0)
        blocks = CompiledBlocks("w8a8" if "w8a8" in config else "bf16", sage="sage" in config,
                                real_rope=not args.complex_rope, policy=policy,
                                outlier_k=outlier_k if "w8a8" in config else 0,
                                act_group=getattr(args, "act_group", 0) if "w8a8" in config else 0,
                                rotate=rotate, kitchen=bool(getattr(args, "kitchen", False)) and rotate > 0)
    return plan, transformer, text, blocks


def images(args):
    from PIL import Image
    from zimage_consumer.runtime import ConsumerRuntime, caption_tokens
    from transformers import Qwen2Tokenizer
    corpus = json.loads((REPO / "benchmarks" / "corpus.json").read_text(encoding="utf-8"))
    items = {item["id"]: item for item in corpus_items(corpus)}
    out_dir = Path(args.out_dir) / args.config
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = Qwen2Tokenizer.from_pretrained(Path(args.snapshot) / "tokenizer")
    first = items[args.items[0]]
    plan, transformer_dir, text_dir, blocks = plan_for(args.config, args, first["width"], first["height"],
                                                       caption_tokens(tokenizer, first["prompt"]))
    started = time.perf_counter()
    rt = ConsumerRuntime(args.snapshot, vram_budget_gib=args.vram, io="direct", ram_cache_gib=0.0,
                         cache_policy="planned", prompt_cache_entries=0, transformer_dir=transformer_dir,
                         text_encoder_dir=text_dir, vae_tiling=plan["profile"]["decode"],
                         context_bytes=budget.Machine.load(args.machine).context_bytes, compiled=blocks)
    rt.configure_cache(plan["runtime"]["ram_cache_gib"] * GiB, plan["runtime"]["dit_cache_blocks"])
    rt.configure_slots(plan["runtime"]["slots"])
    rt.pipeline.set_progress_bar_config(disable=True)
    if args.step_cache:  # docs/convrot-step-cache.md: skipped steps never reach the compiled blocks
        rt.set_step_cache([int(s) for s in args.step_cache.split(",")])
        # Its tensors stay on the GPU across blocks: the float32 residual (4 bytes per
        # channel) and the stack's bf16 input (2), plus the two float32 copies made when the
        # residual is computed (8). The runtime's activation reserve does not price them:
        # without this, an OOM at 1024² and 5.5 GiB on the first image.
        per_token, base = rt.reserve
        rt.reserve = (per_token + 3840 * 14 / MiB, base)
    build_s = time.perf_counter() - started
    records, seen = [], {}
    for repeat in range(args.repeat):
        for item_id in args.items:
            item = items[item_id]
            occurrence = seen[item_id] = seen.get(item_id, -1) + 1
            compiles = blocks.compiles if blocks else 0
            calls = blocks.calls if blocks else 0
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            peak = {"device_MiB": device_used_mib()}
            steps = []

            def on_step(pipe, step, timestep, tensors):
                torch.cuda.synchronize()
                steps.append(time.perf_counter())
                peak["device_MiB"] = max(peak["device_MiB"], device_used_mib())
                return tensors

            started = time.perf_counter()
            with torch.inference_mode():
                image = rt.pipeline(prompt=item["prompt"], height=item["height"], width=item["width"],
                                    num_inference_steps=STEPS, guidance_scale=0.0,
                                    generator=torch.Generator("cuda").manual_seed(item["seed"]),
                                    callback_on_step_end=on_step).images[0]
            torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            report = rt.take_report()
            name = f"{item_id}" + (f"-r{occurrence}" if occurrence else "")
            if occurrence == 0:
                (out_dir / item_id).mkdir(exist_ok=True)
                image.save(out_dir / item_id / "image.png")
            record = {"item": item_id, "occurrence": occurrence, "seconds": round(seconds, 2),
                      "step_seconds": [round(b - a, 3) for a, b in zip(steps, steps[1:])],
                      "compiles": (blocks.compiles - compiles) if blocks else 0,
                      "compiled_calls": (blocks.calls - calls) if blocks else 0,
                      "device_peak_MiB": peak["device_MiB"],
                      "torch_peak_allocated_MiB": torch.cuda.max_memory_allocated() // MiB,
                      "torch_peak_reserved_MiB": torch.cuda.max_memory_reserved() // MiB,
                      "context_MiB": rt.context_bytes // MiB,
                      "disk_bytes": report["io"]["disk_bytes"], "cache_fill_bytes": report["io"]["cache_fill_bytes"],
                      "h2d_bytes": report["io"]["h2d_bytes"], "phases": report["phases"],
                      "gpu": gpu_state(), "name": name}
            records.append(record)
            print(json.dumps({k: record[k] for k in ("item", "occurrence", "seconds", "compiles", "compiled_calls",
                                                      "device_peak_MiB",
                                                      "torch_peak_reserved_MiB", "disk_bytes")}), flush=True)
    result = {"config": args.config, "vram_gib": args.vram, "ram_gib": args.ram, "build_s": round(build_s, 2),
              "plan": {"profile": plan["profile"], "runtime": plan["runtime"], "layout": plan["layout"],
                       "seconds": plan["seconds"], "block_ms_planned": plan.get("block_ms_planned")},
              "compiled": blocks.report() if blocks else None,
              "step_cache": rt.step_cache.report() if rt.step_cache else None, "images": records,
              "torch": torch.__version__}
    rt.close()
    (out_dir / "run.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")


def corpus_items(corpus):
    """The corpus's items, ``<prompt>-<resolution>-s<seed>`` as the reference runs name them."""
    seeds = {name: list(corpus["seeds"]) + corpus["extra_seeds"].get(name, []) for name in corpus["prompts"]}
    for name, prompt in corpus["prompts"].items():
        for resolution, (width, height) in corpus["resolutions"].items():
            for seed in seeds[name]:
                yield {"id": f"{name}-{resolution}-s{seed}", "prompt": prompt, "width": width, "height": height,
                       "seed": seed}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--snapshot", default="models/Z-Image-Turbo")
    parser.add_argument("--int8-dir", default="models/Z-Image-Turbo-int8")
    parser.add_argument("--fp8-dir", default="models/Z-Image-Turbo-fp8")
    parser.add_argument("--complex-rope", action="store_true", help="diffusers' complex rotation (eager in inductor)")
    parser.add_argument("--kitchen", action="store_true",
                        help="a rotated file: comfy-kitchen's fused Linear (optional, docs/convrot.md)")
    parser.add_argument("--act-group", type=int, default=0,
                        help="W8A8 activation scales per token and per this many channels (docs/group-scales.md)")
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("stream")
    s.add_argument("--mode", choices=("bf16", "w8a8"), default="bf16")
    s.add_argument("--sage", action="store_true")
    s.add_argument("--capture", required=True)
    s.add_argument("--step", type=int, default=3)
    s.add_argument("--layers", default="12,13,14,15")
    s.add_argument("--slots", type=int, default=2)
    s.add_argument("--rounds", type=int, default=8)
    s.add_argument("--sources", default="ram,disk")
    s.add_argument("--out")
    i = sub.add_parser("images")
    i.add_argument("--config", choices=CONFIGS, required=True)
    i.add_argument("--items", nargs="+", required=True)
    i.add_argument("--repeat", type=int, default=1)
    i.add_argument("--block-ms", type=float, help="compiled block at 1024² for the plan (default: gate 1's)")
    i.add_argument("--machine", default="logs/df11-laptop/profile.json")
    i.add_argument("--vram", type=float, default=5.5)
    i.add_argument("--ram", type=float, default=8.0)
    i.add_argument("--out-dir", default="logs/compiled/images")
    i.add_argument("--step-cache", help="1-based steps that skip the main layers, e.g. 7 or 5,7 (docs/step-cache.md)")
    args = parser.parse_args()
    {"stream": stream, "images": images}[args.command](args)


if __name__ == "__main__":
    main()
