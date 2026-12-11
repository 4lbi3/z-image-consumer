"""W8A8 quality: which Linears to quantize and SmoothQuant (docs/w8a8-quality.md).

Measurements with the compiled blocks of ``zimage_consumer.compiled``, the weights
streamed in bf16 and smoothed and quantized on the GPU before every block
(``simulate``): any policy and smoothing, without a converted file.

``reference``: the exact runtime's images, and the transformer's inputs and outputs at
every step (``logs/w8a8q/ref/<item>.pt``).

``calibrate``: the per-channel maxima of every Linear group's input, over items that
are not evaluated (eager bf16), and the column maxima of the weights.

``sweep``: per configuration (a policy, ``compiled.parse_policy``, with ``outliers=K``
for the decomposed ``w2`` of docs/w2-outliers.md, and a smoothing ``alpha``), per item:
- teacher-forced: every step's transformer gets the exact run's inputs; the error is
  the relative L2 of its output (the velocity) against the exact output, per step;
- with ``--free``, the free-running image too, and its PSNR and SSIM against exact;
- with ``--probe``, each block also runs in bf16 on the same input: the error of the
  quantized block's update, per block.

    python tools/w8a8_quality.py reference --items hanfu-512-s42
    python tools/w8a8_quality.py calibrate --items portrait-512-s42 --out logs/w8a8q/calibration.pt
    python tools/w8a8_quality.py sweep --items hanfu-512-s42 --config all: --config q-only:linears=q

``time``: one block at the real shapes (random weights), compiled, per configuration:
the median of its calls, on the GPU alone (no streaming).

    python tools/w8a8_quality.py time --config all: --config "w2-32:linears=w2;outliers=32"
"""

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from compiled_probe import GiB, STEPS, corpus_items, gpu_state, plan_for  # noqa: E402
import quality  # noqa: E402
from zimage_consumer import budget  # noqa: E402
from zimage_consumer.compiled import (GROUPS, INT8_LINEARS, CompiledBlocks, make_block_function,  # noqa: E402
                                      outlier_channels, parse_policy, policy_from, quantize_rows,
                                      smoothing_scales, split_columns)
from zimage_consumer.weights import read_header  # noqa: E402

BLOCK_PREFIXES = ("layers.", "noise_refiner.", "context_refiner.")


def load_items():
    corpus = json.loads((REPO / "benchmarks" / "corpus.json").read_text(encoding="utf-8"))
    return {item["id"]: item for item in corpus_items(corpus)}


def runtime(args, config, item, blocks=None):
    from zimage_consumer.runtime import ConsumerRuntime, caption_tokens
    from transformers import Qwen2Tokenizer
    tokenizer = Qwen2Tokenizer.from_pretrained(Path(args.snapshot) / "tokenizer")
    plan, transformer_dir, text_dir, planned = plan_for(config, args, item["width"], item["height"],
                                                        caption_tokens(tokenizer, item["prompt"]))
    blocks = blocks if blocks is not None else planned
    rt = ConsumerRuntime(args.snapshot, vram_budget_gib=args.vram, io="direct", ram_cache_gib=0.0,
                         cache_policy="planned", prompt_cache_entries=0, transformer_dir=transformer_dir,
                         text_encoder_dir=text_dir, vae_tiling=plan["profile"]["decode"],
                         context_bytes=budget.Machine.load(args.machine).context_bytes, compiled=blocks)
    rt.configure_cache(plan["runtime"]["ram_cache_gib"] * GiB, plan["runtime"]["dit_cache_blocks"])
    rt.configure_slots(plan["runtime"]["slots"])
    rt.pipeline.set_progress_bar_config(disable=True)
    rt.blocks = blocks
    if blocks is not None and blocks.simulate:
        # The weights quantized before each call (and the probe's second run) need room
        # the planner does not price: fewer resident blocks. Timing is not measured here.
        per_token, base = rt.reserve
        rt.reserve = (per_token * (2 if blocks.probe else 1), base + args.sim_reserve_mib)
    return rt, plan


def generate(rt, item):
    with torch.inference_mode():
        return rt.pipeline(prompt=item["prompt"], height=item["height"], width=item["width"],
                           num_inference_steps=STEPS, guidance_scale=0.0,
                           generator=torch.Generator("cuda").manual_seed(item["seed"])).images[0]


def reference(args):
    items = load_items()
    out = Path(args.out_dir) / "ref"
    for item_id in args.items:
        item = items[item_id]
        rt, _ = runtime(args, "exact", item)
        record = {"inputs": [], "outputs": []}

        def pre(module, inputs):
            record["inputs"].append((inputs[0][0].detach().cpu(), inputs[1].detach().cpu(),
                                     [c.detach().cpu() for c in inputs[2]]))

        def post(module, inputs, output):
            record["outputs"].append(output[0][0].detach().float().cpu())

        rt.transformer.register_forward_pre_hook(pre)
        rt.transformer.register_forward_hook(post)
        image = generate(rt, item)
        rt.close()
        (out / item_id).mkdir(parents=True, exist_ok=True)
        image.save(out / item_id / "image.png")
        torch.save(record, out / f"{item_id}.pt")
        print(f"{item_id}: {len(record['outputs'])} steps", flush=True)


def weight_columns(snapshot):
    """Block name -> Linear -> column maxima (abs) of the bf16 weights."""
    columns = {}
    for shard in sorted((Path(snapshot) / "transformer").glob("*.safetensors")):
        with open(shard, "rb") as handle:
            for name, ref in read_header(shard).items():
                if not name.startswith(BLOCK_PREFIXES) or not name.endswith(".weight"):
                    continue
                prefix, index, inner = name.split(".", 2)
                inner = inner[:-len(".weight")]
                if inner not in INT8_LINEARS:
                    continue
                handle.seek(ref.offset)
                data = bytearray(handle.read(ref.nbytes))
                w = torch.frombuffer(data, dtype=torch.uint8).view(ref.dtype).reshape(ref.shape)
                columns.setdefault(f"{prefix}.{index}", {})[inner] = w.float().abs().amax(dim=0)
    return columns


def calibrate(args):
    items = load_items()
    blocks = CompiledBlocks("bf16", calibrate=True)
    rt, _ = runtime(args, "compiled-bf16", items[args.items[0]], blocks)
    for item_id in args.items:
        started = time.perf_counter()
        generate(rt, items[item_id])
        print(f"{item_id}: {time.perf_counter() - started:.1f} s, {len(blocks.amax)} blocks observed", flush=True)
    rt.close()
    act = {name: {g: v.cpu() for g, v in groups.items()} for name, groups in blocks.amax.items()}
    torch.save({"items": args.items, "act": act, "weight": weight_columns(args.snapshot)}, args.out)
    print(json.dumps({"blocks": len(act), "out": str(args.out)}))


def scales_for(calibration, alpha, groups=None):
    if alpha is None:
        return {}
    return {name: smoothing_scales({g: v for g, v in act.items() if groups is None or g in groups},
                                   calibration["weight"][name], alpha)
            for name, act in calibration["act"].items()}


def parse_config(text):
    """``NAME:POLICY[;alpha=A][;groups=qkv,ffn]``."""
    name, _, rest = text.partition(":")
    parts, alpha, groups = [], None, None
    for part in filter(None, rest.split(";")):
        if part.startswith("alpha="):
            alpha = float(part[6:])
        elif part.startswith("groups="):
            groups = part[7:].split(",")
        else:
            parts.append(part)
    return {"name": name, "policy": parse_policy(";".join(parts)), "alpha": alpha, "groups": groups}


def sweep(args):
    items = load_items()
    calibration = torch.load(args.calibration) if args.calibration else None
    refs = {item_id: torch.load(Path(args.out_dir) / "ref" / f"{item_id}.pt") for item_id in args.items}
    configs = [parse_config(c) for c in args.config]
    simulate = args.runtime == "sim"
    if not simulate and (len(configs) != 1 or args.probe):
        raise SystemExit("--runtime other than sim: one --config (its name only), no --probe")
    blocks = CompiledBlocks("w8a8", simulate=True, probe=args.probe) if simulate else None
    rt, plan = runtime(args, "compiled-bf16" if simulate else args.runtime, items[args.items[0]], blocks)
    blocks = rt.blocks
    state = {}

    def pre(module, inputs):
        if not state.get("force"):
            return None
        latent, t, caps = state["ref"]["inputs"][state["step"]]
        device = inputs[0][0].device
        return ([latent.to(device)], t.to(device), [c.to(device) for c in caps]) + tuple(inputs[3:])

    def post(module, inputs, output):
        if state.get("force"):
            expected = state["ref"]["outputs"][state["step"]]
            got = output[0][0].detach().float().cpu()
            state["errors"].append(((got - expected).norm() / expected.norm()).item())
        state["step"] += 1

    rt.transformer.register_forward_pre_hook(pre)
    rt.transformer.register_forward_hook(post)
    results_path = Path(args.out_dir) / args.results
    for config in configs:
        if config["alpha"] is not None and calibration is None:
            raise SystemExit("--calibration needed for alpha")
        if simulate:
            blocks.policy = policy_from(config["policy"])
            blocks.smoothing = scales_for(calibration, config["alpha"], config["groups"]) if calibration else {}
            blocks._device_scales = {}
            k = config["policy"].get("outliers")
            if k and calibration is None:
                raise SystemExit("--calibration needed for outliers")
            blocks.outliers = ({name: outlier_channels(act["w2"], k) for name, act in calibration["act"].items()}
                               if k else {})
            blocks._device_outliers = {}
            blocks.fake, blocks.fake_on = config["policy"].get("fake"), config["policy"].get("fake_on")
        for item_id in args.items:
            item = items[item_id]
            compiles = blocks.compiles if blocks else 0
            if blocks:
                blocks.probe, blocks.probes = args.probe, []
            state.update(force=True, ref=refs[item_id], step=0, errors=[])
            started = time.perf_counter()
            generate(rt, item)
            record = {"config": config["name"], "policy": config["policy"], "alpha": config["alpha"],
                      "groups": config["groups"], "item": item_id,
                      "velocity_error": [round(e, 5) for e in state["errors"]],
                      "velocity_error_mean": round(statistics.fmean(state["errors"]), 5),
                      "seconds_forced": round(time.perf_counter() - started, 1)}
            if args.probe:
                per_block = {}
                for name, tokens, error in blocks.probes:
                    per_block.setdefault(name, []).append(error.item())
                record["block_update_error"] = {name: round(statistics.fmean(v), 5) for name, v in per_block.items()}
                blocks.probe = False
            if args.free:
                state.update(force=False, step=0)
                image = generate(rt, item)
                directory = Path(args.out_dir) / "images" / config["name"] / item_id
                directory.mkdir(parents=True, exist_ok=True)
                image.save(directory / "image.png")
                exact = quality.load(Path(args.out_dir) / "ref" / item_id / "image.png")
                record["image"] = quality.measure(exact, quality.load(directory / "image.png"))
            record["compiles"] = blocks.compiles - compiles if blocks else 0
            record["runtime"] = args.runtime
            record["act_group"] = args.act_group
            record["gpu"] = gpu_state()
            print(json.dumps({k: record[k] for k in ("config", "item", "velocity_error_mean", "compiles")}
                             | ({"image": record["image"]} if "image" in record else {})), flush=True)
            with open(results_path, "a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(record) + "\n")
    rt.close()
    print(json.dumps({"compiled": blocks.report() if blocks else None, "plan_layout": plan["layout"]}))


def time_linears(args, tokens, dim, hidden, device):
    """Each Linear shape alone: bf16, W8A8 per token (``_int_mm``), W8A8 per token and
    group (the Triton kernel), with and without the input's quantization."""
    from zimage_consumer import compiled, group_gemm
    records = []
    for name, (n, k) in {"q/k/v/out": (dim, dim), "w1/w3": (hidden, dim), "w2": (dim, hidden)}.items():
        torch._dynamo.reset()  # the lambdas below share their code: no recompile limit, no eager fallback
        x = torch.randn(tokens, k, dtype=torch.bfloat16, device=device)
        w = torch.randn(n, k, dtype=torch.bfloat16, device=device) * 0.02
        q, scale = quantize_rows(w)
        xq_t = torch.randint(-127, 128, (tokens, k), dtype=torch.int8, device=device)
        xq, xs = group_gemm.quantize_groups(x)
        cases = {"bf16": torch.compile(lambda: torch.nn.functional.linear(x, w)),
                 "w8a8_token": torch.compile(lambda: compiled._linear_w8a8(x, q, scale)),
                 "w8a8_group": torch.compile(lambda: group_gemm.linear_w8a8_group(x, q, scale)),
                 "int_mm_only": lambda: torch._int_mm(xq_t, q.t()),
                 "group_mm_only": lambda: group_gemm.group_mm(xq, xs, q, scale)}
        for case, call in cases.items():
            with torch.inference_mode():
                for _ in range(5):
                    call()
                torch.cuda.synchronize()
                times = []
                for _ in range(args.calls):
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    call()
                    end.record()
                    end.synchronize()
                    times.append(start.elapsed_time(end))
            record = {"linear": name, "n": n, "k": k, "tokens": tokens, "case": case,
                      "ms_median": round(statistics.median(times), 3), "gpu": gpu_state()}
            records.append(record)
            print(json.dumps({key: record[key] for key in ("linear", "case", "ms_median")}), flush=True)
    return records


def time_blocks(args):
    """One block's compiled time per configuration, at the real shapes."""
    dim, hidden, heads, tokens, device = 3840, 10240, 30, args.tokens, "cuda"
    torch.manual_seed(0)
    x = torch.randn(1, tokens, dim, dtype=torch.bfloat16, device=device)
    angles = torch.randn(1, tokens, 64, device=device)
    freqs = torch.view_as_real(torch.polar(torch.ones_like(angles), angles))
    adaln = torch.randn(1, 256, dtype=torch.bfloat16, device=device)
    norms = [torch.ones(n, dtype=torch.bfloat16, device=device) for n in (dim, 128, 128, dim, dim, dim)]
    ada = [torch.randn(4 * dim, 256, dtype=torch.bfloat16, device=device) * 0.02,
           torch.zeros(4 * dim, dtype=torch.bfloat16, device=device)]
    shapes = {"attention.to_q": (dim, dim), "attention.to_k": (dim, dim), "attention.to_v": (dim, dim),
              "attention.to_out.0": (dim, dim), "feed_forward.w1": (hidden, dim), "feed_forward.w3": (hidden, dim),
              "feed_forward.w2": (dim, hidden)}
    weights = {n: torch.randn(*s, dtype=torch.bfloat16, device=device) * 0.02 for n, s in shapes.items()}
    functions = {}
    results = []
    if args.per_linear:
        results += time_linears(args, tokens, dim, hidden, device)
    for text in args.config:
        config = parse_config(text)
        key = (config["policy"].get("act_group", 0), config["policy"].get("rotate", 0),
               config["policy"].get("kitchen", False))
        if key not in functions:
            functions[key] = torch.compile(make_block_function(heads, 1e-5, 1e-5, "w8a8", real_rope=True,
                                                               act_group=key[0], rotate=key[1], kitchen=key[2]),
                                           dynamic=False)
        function = functions[key]
        policy, k = policy_from(config["policy"]), config["policy"].get("outliers")
        tensors, split = list(norms) + ada, [None, None]
        for linear in INT8_LINEARS:
            w = weights[linear]
            if policy("layers.0", linear) and linear == "feed_forward.w2" and k:
                index = torch.randperm(hidden, device=device)[:k].sort().values
                q, scale, outlier = split_columns(w, index)
                tensors += [q, scale]
                split = [index, outlier]
            elif policy("layers.0", linear):
                tensors += list(quantize_rows(w, chunk=2048))
            else:
                tensors += [w, None]
        tensors += split
        with torch.inference_mode():
            for _ in range(5):
                function(x, None, freqs, adaln, *tensors)
            torch.cuda.synchronize()
            times = []
            for _ in range(args.calls):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                function(x, None, freqs, adaln, *tensors)
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end))
        record = {"config": config["name"], "policy": config["policy"], "tokens": tokens,
                  "block_ms_median": round(statistics.median(times), 2), "block_ms_min": round(min(times), 2),
                  "gpu": gpu_state()}
        results.append(record)
        print(json.dumps({k: record[k] for k in ("config", "block_ms_median", "block_ms_min")}), flush=True)
    with open(Path(args.out_dir) / args.results, "a", encoding="utf-8", newline="\n") as handle:
        for record in results:
            handle.write(json.dumps(record) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--snapshot", default="models/Z-Image-Turbo")
    parser.add_argument("--int8-dir", default="models/Z-Image-Turbo-int8")
    parser.add_argument("--fp8-dir", default="models/Z-Image-Turbo-fp8")
    parser.add_argument("--machine", default="logs/df11-laptop/profile.json")
    parser.add_argument("--vram", type=float, default=5.5)
    parser.add_argument("--ram", type=float, default=10.0)
    parser.add_argument("--block-ms", type=float)
    parser.add_argument("--complex-rope", action="store_true")
    parser.add_argument("--out-dir", default="logs/w8a8q")
    parser.add_argument("--sim-reserve-mib", type=int, default=768)
    parser.add_argument("--act-group", type=int, default=0,
                        help="compiled-w8a8: activation scales per token and per this many channels")
    parser.add_argument("--kitchen", action="store_true",
                        help="compiled-w8a8 of a rotated file: comfy-kitchen's fused Linear (docs/convrot.md)")
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("reference")
    r.add_argument("--items", nargs="+", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--items", nargs="+", required=True)
    c.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("sweep")
    s.add_argument("--items", nargs="+", required=True)
    s.add_argument("--config", action="append", required=True, help="NAME:POLICY[;alpha=A][;groups=G,G]")
    s.add_argument("--calibration", type=Path)
    s.add_argument("--free", action="store_true")
    s.add_argument("--probe", action="store_true")
    s.add_argument("--results", default="sweep.jsonl")
    s.add_argument("--runtime", default="sim", choices=("sim", "fp8-dit", "compiled-w8a8"),
                   help="sim: bf16 weights quantized per call; fp8-dit: today's FP8 transformer; "
                        "compiled-w8a8: the converted file at --int8-dir")
    t = sub.add_parser("time")
    t.add_argument("--config", action="append", required=True)
    t.add_argument("--tokens", type=int, default=4224)
    t.add_argument("--calls", type=int, default=30)
    t.add_argument("--results", default="time.jsonl")
    t.add_argument("--per-linear", action="store_true", help="also each Linear shape alone")
    args = parser.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    {"reference": reference, "calibrate": calibrate, "sweep": sweep, "time": time_blocks}[args.command](args)


if __name__ == "__main__":
    main()
