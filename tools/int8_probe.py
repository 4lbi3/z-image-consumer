"""INT8 compute (W8A8) against bf16 and FP8 on one transformer block (docs/int8.md).

A micro-test outside the engine: nothing under ``zimage_consumer/`` changes and the
model files are only read.

``capture``: run one real image through the runtime (``ConsumerRuntime``, bf16
weights) and record the inputs and the output of one main block (``layers.N``) at
chosen steps, then stop before the decode.

``bench``: load that block from the bf16 snapshot and from the FP8 snapshot and time,
with CUDA events after a warmup, at each captured size:

- ``bf16``: the block as the runtime runs it (diffusers' module, bf16 weights);
- ``fp8``: as the runtime's FP8 profile does at every use: each e4m3 weight times its
  per-row scale into a bf16 work buffer (``Unit.bind``), then the bf16 block;
- ``int8``: W8A8. Every Linear has int8 weights with one scale per output row; its
  input is quantized per token (amax, divide, round, clamp), multiplied with
  ``torch._int_mm`` (int8 x int8 -> int32), rescaled by both scales, cast to bf16,
  plus the bias. Attention (SDPA), norms, RoPE and the elementwise operations stay
  bf16. ``_int_mm`` needs more than 16 rows: the adaLN input (one row) is padded to 32;
- ``int8_lean``: the same arithmetic and the same output bits, in fewer passes over
  memory (``Int8Linear``, ``lean``).

It also times each Linear shape alone (bf16 matmul, ``_int_mm`` alone, ``_int_mm`` with
the quantize and rescale), estimates the block with fused quantize and rescale kernels
(``fused_bytes``), and compares the block output of fp8, int8 weight-only (dequantized,
bf16 matmul) and int8 W8A8 with bf16's. Its bf16 output is checked bit for bit against
the runtime's, captured at the same step.

Usage:
  int8_probe.py capture SNAPSHOT OUT.pt --size 1024 [--layer 15] [--steps 0 3 7]
  int8_probe.py bench SNAPSHOT FP8_SNAPSHOT CAPTURE.pt [CAPTURE.pt ...] --profile PROFILE.json --out RESULT.json
  int8_probe.py compiled SNAPSHOT CAPTURE.pt [CAPTURE.pt ...] --out RESULT.json [--sage]
  int8_probe.py fp32ref SNAPSHOT CAPTURE.pt [CAPTURE.pt ...] --out RESULT.json

``compiled`` (a venv with triton-windows and torchao): bf16 eager, bf16 with
``torch.compile``, torchao's Int8DynamicActivationInt8Weight compiled, the manual W8A8
compiled, and with ``--sage`` bf16 and the lean W8A8 with SageAttention in place of SDPA.
"""

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

PROMPT_ID = "hanfu"  # benchmarks/corpus.json: 128 caption tokens, so 4224 tokens at 1024², 1152 at 512²
SEED = 42
STEPS = 8
BLOCKS_PER_STEP = 34  # 2 noise refiners + 2 context refiners + 30 layers


class Stop(Exception):
    pass


def gpu_state():
    fields = "clocks.sm,clocks.mem,clocks.max.sm,temperature.gpu,power.draw,pstate"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return dict(zip(fields.split(","), (v.strip() for v in out.split(","))))


# ---- capture ----------------------------------------------------------------------------------

def capture(args):
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo))
    from zimage_consumer.runtime import ConsumerRuntime
    prompt = json.loads((repo / "benchmarks" / "corpus.json").read_text(encoding="utf-8"))["prompts"][PROMPT_ID]
    rt = ConsumerRuntime(args.snapshot, vram_budget_gib=5.5, prompt_cache_entries=0)
    pipe = rt.pipeline
    state = {"step": -1, "captured": {}}
    wanted = sorted(set(args.steps))

    def step(module, inputs):
        state["step"] += 1

    def block_out(module, inputs, output):
        if state["step"] not in wanted:
            return
        x, mask, freqs, adaln = inputs[:4]
        assert mask is None and all(a is None for a in inputs[4:]), "a single image: no mask, no omni inputs"
        state["captured"][state["step"]] = {"x": x.cpu(), "freqs_cis": freqs.cpu(), "adaln_input": adaln.cpu(),
                                            "output": output.cpu()}
        if state["step"] == wanted[-1]:
            raise Stop()

    pipe.transformer.register_forward_pre_hook(step)
    pipe.transformer.layers[args.layer].register_forward_hook(block_out)
    started = time.monotonic()
    try:
        with torch.inference_mode():
            pipe(prompt=prompt, height=args.size, width=args.size, num_inference_steps=STEPS, guidance_scale=0.0,
                 generator=torch.Generator("cuda").manual_seed(SEED))
    except Stop:
        rt.abort()
    rt.close()
    torch.save({"layer": args.layer, "size": args.size, "prompt": PROMPT_ID, "seed": SEED, "steps": STEPS,
                "captured": state["captured"]}, args.out)
    tokens = next(iter(state["captured"].values()))["x"].shape[1]
    print(json.dumps({"capture": str(Path(args.out).name), "size": args.size, "tokens": tokens,
                      "steps": sorted(state["captured"]), "seconds": round(time.monotonic() - started, 1)}))


# ---- the block --------------------------------------------------------------------------------

def load_block(snapshot, layer):
    """``layers.N`` of the transformer: its tensors as the files hold them, read with plain
    reads from the safetensors header's offsets (opened read only)."""
    import struct
    dtypes = {"BF16": torch.bfloat16, "F8_E4M3": torch.float8_e4m3fn, "F32": torch.float32}
    directory = Path(snapshot) / "transformer"
    index = json.loads(next(directory.glob("*.index.json")).read_text())["weight_map"]
    prefix = f"layers.{layer}."
    tensors = {}
    for file in sorted({f for name, f in index.items() if name.startswith(prefix)}):
        with open(directory / file, "rb") as f:
            (length,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(length))
            for name, entry in header.items():
                if not name.startswith(prefix):
                    continue
                start, end = entry["data_offsets"]
                f.seek(8 + length + start)
                data = bytearray(f.read(end - start))
                tensors[name[len(prefix):]] = torch.frombuffer(data, dtype=dtypes[entry["dtype"]]).reshape(entry["shape"])
    return tensors


def build_block(config, layer, state):
    from diffusers.models.transformers.transformer_z_image import ZImageTransformerBlock
    with torch.device("cuda"):
        block = ZImageTransformerBlock(layer, config["dim"], config["n_heads"], config["n_kv_heads"],
                                       config["norm_eps"], config["qk_norm"]).to(torch.bfloat16)
    block.load_state_dict(state, strict=True)
    # Without gradients: otherwise the quantized copies keep their float32 temporaries alive.
    return block.eval().requires_grad_(False)


def linears(block):
    """(name, parent, attribute, module) of every Linear of the block."""
    found = []
    for name, module in block.named_modules():
        for attribute, child in module.named_children():
            if isinstance(child, torch.nn.Linear):
                found.append((f"{name}.{attribute}" if name else attribute, module, attribute, child))
    return found


def quantize_rows_int8(weight):
    w = weight.float()
    scale = (w.abs().amax(dim=1, keepdim=True) / 127).clamp(min=2.0 ** -30)
    q = (w / scale).round().clamp(-127, 127).to(torch.int8)
    return q, scale


def quantize_tokens_int8(x2):
    """Per token (row): amax, divide, round, clamp."""
    scale = (x2.abs().amax(dim=1, keepdim=True).float() / 127).clamp_(min=2.0 ** -30)
    q = (x2.float() / scale).round_().clamp_(-127, 127).to(torch.int8)
    return q, scale


def quantize_tokens_int8_lean(x2):
    """The same values in fewer passes over memory: the amax in one reduction, the division
    straight to float32, no clamp (|x / scale| <= 127 by construction of the scale)."""
    scale = (torch.linalg.vector_norm(x2, ord=float("inf"), dim=1, keepdim=True, dtype=torch.float32) / 127
             ).clamp_(min=2.0 ** -30)
    q = torch.div(x2, scale).round_().to(torch.int8)
    return q, scale


MIN_ROWS = 32  # torch._int_mm needs more than 16 rows


class Int8Linear(torch.nn.Module):
    """W8A8: int8 weights (one scale per output row), int8 activations (one scale per token).

    ``lean``: the same arithmetic with fewer passes over memory, still plain eager PyTorch:
    the quantized input is reused by the next Linear that gets the same tensor (q, k and v;
    w1 and w3), the quantize skips the clamp, the rescale converts and scales in one
    operation."""

    padded = set()
    # (input tensor, q, scale): the shared quantization. In this block a tensor given to two
    # Linears in a row is not changed in place between them (inference tensors have no
    # version counter to check it).
    last = (None, None, None)

    def __init__(self, linear, name, lean=False):
        super().__init__()
        q, scale = quantize_rows_int8(linear.weight)
        self.n, self.k = q.shape
        assert self.n % 8 == 0 and self.k % 8 == 0, (name, q.shape)
        self.weight_t = q.t()  # (k, n), column major, as _int_mm wants it
        self.weight_scale = scale.t().contiguous()  # (1, n) float32
        self.bias = linear.bias
        self.name = name
        self.lean = lean

    def forward(self, x):
        shape = x.shape
        x2 = x.reshape(-1, self.k)
        m = x2.shape[0]
        if m < MIN_ROWS:
            Int8Linear.padded.add((self.name, m))
            x2 = F.pad(x2, (0, 0, 0, MIN_ROWS - m))
        if not self.lean:
            q, scale = quantize_tokens_int8(x2)
            y = (torch._int_mm(q, self.weight_t).float() * scale * self.weight_scale).to(torch.bfloat16)
        else:
            source, q, scale = Int8Linear.last
            if source is not x:
                q, scale = quantize_tokens_int8_lean(x2)
                Int8Linear.last = (x, q, scale)
            y = torch.mul(torch._int_mm(q, self.weight_t), scale).mul_(self.weight_scale).to(torch.bfloat16)
        if m < MIN_ROWS:
            y = y[:m]
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*shape[:-1], self.n)


def int8_block(block, lean=False):
    import copy
    new = copy.deepcopy(block)
    for name, parent, attribute, linear in linears(new):
        setattr(parent, attribute, Int8Linear(linear, name, lean))  # also "0" of a Sequential or ModuleList
    return new


def int8_weight_only_block(block):
    import copy
    new = copy.deepcopy(block)
    for _, _, _, linear in linears(new):
        q, scale = quantize_rows_int8(linear.weight)
        linear.weight.data = (q.float() * scale).to(torch.bfloat16)
    return new


class Fp8Block:
    """The block with FP8 weights as the runtime's FP8 profile runs it: at every use, each
    e4m3 weight times its bf16 row scale, into a bf16 work buffer (``Unit.bind``)."""

    def __init__(self, block, fp8_state):
        import copy
        self.block = copy.deepcopy(block)
        self.entries = []
        for name, _, _, linear in linears(self.block):
            q = fp8_state[f"{name}.weight"].cuda()
            scale = fp8_state[f"{name}.weight.scale_fp8"].cuda()
            assert q.dtype == torch.float8_e4m3fn and scale.dtype == torch.bfloat16
            work = torch.empty(q.shape, dtype=torch.bfloat16, device="cuda")
            linear.weight = torch.nn.Parameter(work, requires_grad=False)
            self.entries.append((q, scale, work))
        self.weight_bytes = sum(q.nbytes + s.nbytes for q, s, _ in self.entries)

    def __call__(self, *args):
        for q, scale, work in self.entries:
            torch.mul(q.to(torch.bfloat16), scale, out=work)
        return self.block(*args)


# ---- timing -----------------------------------------------------------------------------------

def time_paths(paths, warmup=5, rounds=3, runs=10):
    """{name: [ms]}: the paths alternate by rounds, so clock drift falls on all of them."""
    times = {name: [] for name in paths}
    for fn in paths.values():
        for _ in range(warmup):
            fn()
    torch.cuda.synchronize()
    for _ in range(rounds):
        for name, fn in paths.items():
            events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(runs)]
            for start, end in events:
                start.record()
                fn()
                end.record()
            torch.cuda.synchronize()
            times[name] += [start.elapsed_time(end) for start, end in events]
    return times


def summary(ms):
    return {"median_ms": round(statistics.median(ms), 3), "min_ms": round(min(ms), 3), "max_ms": round(max(ms), 3),
            "runs": len(ms)}


def errors(output, reference, x):
    o, r, xin = output.float().flatten(), reference.float().flatten(), x.float().flatten()
    result = {}
    for label, a, b in (("output", o, r), ("update", o - xin, r - xin)):
        result[label] = {"rel_l2": (a - b).norm().item() / b.norm().item(),
                         "cosine": F.cosine_similarity(a, b, dim=0).item()}
    return result


def gemm_table(block, tokens):
    rows = []
    shapes = {}
    for name, _, _, linear in linears(block):
        m = 1 if "adaLN" in name else tokens
        key = (m, linear.in_features, linear.out_features)
        shapes.setdefault(key, []).append(name)
    for (m, k, n), names in shapes.items():
        rows_m = max(m, MIN_ROWS)
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k ** 0.5
        linear = torch.nn.Linear(k, n, bias=False, device="cuda", dtype=torch.bfloat16)
        linear.weight.data = weight
        int8 = Int8Linear(linear, names[0])
        lean = Int8Linear(linear, names[0], lean=True)

        def int8_lean():
            Int8Linear.last = (None, None, None)  # each call quantizes its input
            return lean(x)
        xq = torch.randint(-127, 128, (rows_m, k), dtype=torch.int8, device="cuda")
        out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
        paths = {"bf16": lambda: torch.matmul(x, weight.t(), out=out),
                 "int_mm": lambda: torch._int_mm(xq, int8.weight_t),
                 "int8_full": lambda: int8(x), "int8_lean": int8_lean}
        times = time_paths(paths, warmup=5, rounds=3, runs=10)
        row = {"m": m, "k": k, "n": n, "count": len(names), "linears": names}
        row.update({name: summary(ms)["median_ms"] for name, ms in times.items()})
        flops = 2 * m * k * n
        row["bf16_TFLOPS"] = round(flops / row["bf16"] / 1e9, 1)
        row["int_mm_TOPS"] = round(2 * rows_m * k * n / row["int_mm"] / 1e9, 1)
        rows.append(row)
        del x, weight, linear, int8, lean, xq, out
    total = {name: round(sum(r[name] * r["count"] for r in rows), 3)
             for name in ("bf16", "int_mm", "int8_full", "int8_lean")}
    return rows, total


def bandwidth():
    """Bytes per second of a device-to-device copy (read plus write), 256 MiB."""
    source = torch.empty(2**28, dtype=torch.uint8, device="cuda")
    target = torch.empty_like(source)
    times = time_paths({"copy": lambda: target.copy_(source)}, warmup=3, rounds=1, runs=20)["copy"]
    return 2 * source.nbytes / (statistics.median(times) / 1000)


def fused_bytes(tokens, dim, hidden):
    """What int8 adds to the block's memory traffic with fused kernels, at least: each distinct
    input of a Linear read twice (amax, quantize) and written once as int8 (5 bytes per element;
    q, k and v share one, w1 and w3 another), and each output written and read once more as
    int32 before the bf16 write (8 bytes per element)."""
    inputs = tokens * (3 * dim + hidden) * 5
    outputs = tokens * (5 * dim + 2 * hidden) * 8
    return inputs + outputs


def block_bytes(block, int8=None):
    """Bytes of the block's weights: bf16, or with the Linears as int8 plus float32 row scales."""
    total = 0
    for name, parameter in block.named_parameters():
        if int8 and name.endswith(".weight") and parameter.dim() == 2:
            total += parameter.numel() + parameter.shape[0] * 4
        else:
            total += parameter.nbytes
    return total


def bench(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    config = json.loads((Path(args.snapshot) / "transformer" / "config.json").read_text())
    profile = json.loads(Path(args.profile).read_text())
    captures = [torch.load(path, weights_only=True) for path in args.captures]
    layer = captures[0]["layer"]
    result = {"torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
              "capability": "sm_%d%d" % torch.cuda.get_device_capability(), "layer": f"layers.{layer}",
              "gpu_before": gpu_state()}
    bf16_state = load_block(args.snapshot, layer)
    fp8_state = load_block(args.fp8_snapshot, layer)
    block = build_block(config, layer, bf16_state)
    fp8 = Fp8Block(block, fp8_state)
    int8 = int8_block(block)
    int8_lean = int8_block(block, lean=True)
    int8_w = int8_weight_only_block(block)
    result["weights_MB"] = {"bf16": block_bytes(block) / 1e6, "fp8": (fp8.weight_bytes + sum(
        p.nbytes for n, p in block.named_parameters() if p.dim() < 2)) / 1e6, "int8": block_bytes(block, True) / 1e6}
    result["sizes"] = []
    with torch.inference_mode():
        result["bandwidth_Bps"] = bandwidth()
        # Numerics first, at every captured step; the weight-only copy is needed only here.
        for capture in captures:
            steps = capture["captured"]
            entry = {"size": capture["size"], "tokens": steps[next(iter(steps))]["x"].shape[1], "numerics": {},
                     "bf16_equals_runtime": {}, "int8_lean_equals_int8": {}}
            for s in steps:
                x, f, a = (steps[s][k].cuda() for k in ("x", "freqs_cis", "adaln_input"))
                reference = block(x, None, f, a)
                # bf16 here against the runtime's own output at the same step
                entry["bf16_equals_runtime"][s] = bool(torch.equal(reference.view(torch.int16),
                                                                   steps[s]["output"].cuda().view(torch.int16)))
                w8a8 = int8(x, None, f, a)
                entry["int8_lean_equals_int8"][s] = bool(torch.equal(w8a8, int8_lean(x, None, f, a)))
                Int8Linear.last = (None, None, None)
                entry["numerics"][s] = {"fp8": errors(fp8(x, None, f, a), reference, x),
                                        "int8_weight_only": errors(int8_w(x, None, f, a), reference, x),
                                        "int8_w8a8": errors(w8a8, reference, x)}
                del x, f, a, reference, w8a8
            result["sizes"].append(entry)
        del int8_w
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        for capture, entry in zip(captures, result["sizes"]):
            steps = capture["captured"]
            tokens = entry["tokens"]
            middle = sorted(steps)[len(steps) // 2]
            entry["timed_step"] = middle
            x, f, a = (steps[middle][k].cuda() for k in ("x", "freqs_cis", "adaln_input"))

            def lean():
                Int8Linear.last = (None, None, None)
                return int8_lean(x, None, f, a)
            times = time_paths({"bf16": lambda: block(x, None, f, a), "fp8": lambda: fp8(x, None, f, a),
                                "int8": lambda: int8(x, None, f, a), "int8_lean": lean},
                               warmup=5, rounds=3, runs=10)
            Int8Linear.last = (None, None, None)
            entry["block"] = {name: summary(ms) for name, ms in times.items()}
            entry["gpu_after_block"] = gpu_state()
            entry["peak_reserved_MiB"] = torch.cuda.max_memory_reserved() // 2**20
            del x, f, a
            torch.cuda.empty_cache()
            entry["gemm"], entry["gemm_total_ms"] = gemm_table(block, tokens)
            entry["gpu_after_gemm"] = gpu_state()
            torch.cuda.empty_cache()
            # Fused kernels, estimated: the bf16 block with its GEMMs replaced by _int_mm alone,
            # plus the least memory traffic quantize and rescale need, at the measured bandwidth.
            free = entry["block"]["bf16"]["median_ms"] - entry["gemm_total_ms"]["bf16"] + entry["gemm_total_ms"]["int_mm"]
            extra = fused_bytes(tokens, config["dim"], int(config["dim"] / 3 * 8))
            entry["int8_estimates_ms"] = {"quantize_and_rescale_free": round(free, 2),
                                          "fused_kernels": round(free + extra / result["bandwidth_Bps"] * 1000, 2),
                                          "fused_extra_MB": round(extra / 1e6, 1)}
            print(json.dumps({"tokens": tokens, "block": {k: v["median_ms"] for k, v in entry["block"].items()},
                              "gemm_total_ms": entry["gemm_total_ms"], "peak_reserved_MiB": entry["peak_reserved_MiB"]}),
                  flush=True)
    result["padded"] = sorted(Int8Linear.padded)
    # The step: the max of compute and transfer per block, times the blocks of a step.
    h2d, disk = profile["h2d_Bps"], profile["disk_Bps"]
    for entry in result["sizes"]:
        estimate = {}
        weights_mb = result["weights_MB"]
        for name, weights, ms in (("bf16", weights_mb["bf16"], entry["block"]["bf16"]["median_ms"]),
                                  ("fp8", weights_mb["fp8"], entry["block"]["fp8"]["median_ms"]),
                                  ("int8", weights_mb["int8"], entry["block"]["int8"]["median_ms"]),
                                  ("int8_lean", weights_mb["int8"], entry["block"]["int8_lean"]["median_ms"]),
                                  ("int8_fused_estimate", weights_mb["int8"], entry["int8_estimates_ms"]["fused_kernels"])):
            compute = ms / 1000
            from_ram, from_disk = weights * 1e6 / h2d, weights * 1e6 / disk
            estimate[name] = {"compute_s": round(compute, 4), "h2d_s": round(from_ram, 4), "disk_s": round(from_disk, 4),
                              "step_from_ram_s": round(max(compute, from_ram) * BLOCKS_PER_STEP, 2),
                              "step_from_disk_s": round(max(compute, from_disk) * BLOCKS_PER_STEP, 2)}
        entry["step_estimate"] = estimate
    result["gpu_after"] = gpu_state()
    result["profile"] = {"name": profile.get("name"), "h2d_Bps": h2d, "disk_Bps": disk,
                         "block_s_by_tokens": profile.get("measured", {}).get("block_s_by_tokens")}
    Path(args.out).write_text(json.dumps(result, indent=1, default=str) + "\n", encoding="utf-8", newline="\n")


def compiled(args):
    """bf16 and INT8 under ``torch.compile`` (inductor, Triton): needs triton-windows and
    torchao, so it runs from a separate venv (docs/int8.md, "Ready-made kernels")."""
    import copy
    import importlib.metadata as metadata
    torch.backends.cuda.matmul.allow_tf32 = False
    # Every compiled path shares the block's forward code: 6 paths at 2 sizes are 12 graphs, past
    # dynamo's default limit of 8, beyond which it silently runs the rest in eager mode.
    torch._dynamo.config.recompile_limit = 64
    torch._dynamo.config.accumulated_recompile_limit = 512
    config = json.loads((Path(args.snapshot) / "transformer" / "config.json").read_text())
    captures = [torch.load(path, weights_only=True) for path in args.captures]
    layer = captures[0]["layer"]
    versions = {}
    for package in ("torch", "triton-windows", "torchao", "diffusers", "sageattention"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    result = {"versions": versions, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
              "layer": f"layers.{layer}", "gpu_before": gpu_state(), "sizes": []}
    block = build_block(config, layer, load_block(args.snapshot, layer))
    paths = {"bf16_eager": block, "bf16_compiled": torch.compile(block)}
    try:
        from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_
        ao = copy.deepcopy(block)
        # Not the adaLN Linear: its single input row is below _int_mm's 17 (torchao does not pad).
        quantize_(ao, Int8DynamicActivationInt8WeightConfig(),
                  filter_fn=lambda module, name: isinstance(module, torch.nn.Linear) and "adaLN" not in name)
        paths["torchao_w8a8_compiled"] = torch.compile(ao)
    except Exception as error:  # recorded, the other columns still run
        result["torchao_error"] = f"{type(error).__name__}: {error}"
    paths["manual_w8a8_compiled"] = torch.compile(int8_block(block))
    if args.sage:
        from sageattention import sageattn
        native = F.scaled_dot_product_attention

        def sage(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kwargs):
            if attn_mask is not None or dropout_p or kwargs.get("enable_gqa"):
                return native(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal,
                              scale=scale, **kwargs)
            return sageattn(query, key, value, tensor_layout="HND", is_causal=is_causal, sm_scale=scale)

        def with_sage(compiled_block):
            """SageAttention in place of SDPA while it runs (diffusers calls torch's SDPA)."""
            def run(*inputs):
                F.scaled_dot_product_attention = sage
                try:
                    return compiled_block(*inputs)
                finally:
                    F.scaled_dot_product_attention = native
            return run
        paths["bf16_sage_compiled"] = with_sage(torch.compile(copy.deepcopy(block)))
        paths["manual_w8a8_sage_compiled"] = with_sage(torch.compile(int8_block(block)))
    with torch.inference_mode():
        for capture in captures:
            steps = capture["captured"]
            entry = {"size": capture["size"], "tokens": steps[next(iter(steps))]["x"].shape[1], "numerics": {},
                     "compile_s": {}, "errors": {}}
            middle = sorted(steps)[len(steps) // 2]
            x, f, a = (steps[middle][k].cuda() for k in ("x", "freqs_cis", "adaln_input"))
            working = {}
            for name, path in paths.items():
                started = time.monotonic()
                try:
                    path(x, None, f, a)
                    torch.cuda.synchronize()
                except Exception as error:
                    entry["errors"][name] = f"{type(error).__name__}: {str(error)[:500]}"
                    continue
                entry["compile_s"][name] = round(time.monotonic() - started, 1)
                working[name] = path

            def run(path):
                Int8Linear.last = (None, None, None)
                return path(x, None, f, a)
            times = time_paths({name: (lambda p=path: run(p)) for name, path in working.items()},
                               warmup=5, rounds=3, runs=10)
            entry["block"] = {name: summary(ms) for name, ms in times.items()}
            entry["gpu_after_block"] = gpu_state()
            for s in steps:
                xs, fs, as_ = (steps[s][k].cuda() for k in ("x", "freqs_cis", "adaln_input"))
                reference = block(xs, None, fs, as_)
                outputs = {name: run_at(path, xs, fs, as_) for name, path in working.items() if name != "bf16_eager"}
                # Against eager bf16 (what the engine runs), and against compiled bf16 (what compiling alone changes)
                entry["numerics"][s] = {name: errors(out, reference, xs) for name, out in outputs.items()}
                if "bf16_compiled" in outputs:
                    entry.setdefault("numerics_vs_bf16_compiled", {})[s] = {
                        name: errors(out, outputs["bf16_compiled"], xs) for name, out in outputs.items()
                        if name != "bf16_compiled"}
                del outputs
            bf16_eager, bf16_compiled = (entry["block"].get(k, {}).get("median_ms") for k in ("bf16_eager", "bf16_compiled"))
            entry["ratios"] = {name: {"to_bf16_compiled": round(v["median_ms"] / bf16_compiled, 3) if bf16_compiled else None,
                                      "to_bf16_eager": round(v["median_ms"] / bf16_eager, 3)}
                               for name, v in entry["block"].items()}
            result["sizes"].append(entry)
            print(json.dumps({"tokens": entry["tokens"], "block": {k: v["median_ms"] for k, v in entry["block"].items()},
                              "errors": entry["errors"]}), flush=True)
            del x, f, a
            torch.cuda.empty_cache()
    result["gpu_after"] = gpu_state()
    Path(args.out).write_text(json.dumps(result, indent=1, default=str) + "\n", encoding="utf-8", newline="\n")


def run_at(path, x, f, a):
    Int8Linear.last = (None, None, None)
    return path(x, None, f, a)


def fp32_reference(args):
    """The block's update against a float32 block (bf16 weights widened, float32 inputs): which
    of eager bf16, compiled bf16, eager W8A8 and compiled W8A8 is nearer the exact arithmetic."""
    import copy
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch._dynamo.config.recompile_limit = 64
    config = json.loads((Path(args.snapshot) / "transformer" / "config.json").read_text())
    captures = [torch.load(path, weights_only=True) for path in args.captures]
    layer = captures[0]["layer"]
    block = build_block(config, layer, load_block(args.snapshot, layer))
    exact = copy.deepcopy(block).float()
    paths = {"bf16_eager": block, "w8a8_eager": int8_block(block), "bf16_compiled": torch.compile(block),
             "w8a8_compiled": torch.compile(int8_block(block))}
    result = {"layer": f"layers.{layer}", "sizes": []}
    with torch.inference_mode():
        for capture in captures:
            steps = capture["captured"]
            entry = {"size": capture["size"], "tokens": steps[next(iter(steps))]["x"].shape[1], "vs_fp32": {}}
            for s in steps:
                x, f, a = (steps[s][k].cuda() for k in ("x", "freqs_cis", "adaln_input"))
                reference = exact(x.float(), None, f, a.float())
                entry["vs_fp32"][s] = {name: errors(path(x, None, f, a), reference, x) for name, path in paths.items()}
            result["sizes"].append(entry)
            print(json.dumps({"tokens": entry["tokens"], "update_rel_l2": {
                s: {k: round(v["update"]["rel_l2"], 4) for k, v in e.items()} for s, e in entry["vs_fp32"].items()}}),
                flush=True)
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("capture")
    c.add_argument("snapshot")
    c.add_argument("out")
    c.add_argument("--size", type=int, default=1024)
    c.add_argument("--layer", type=int, default=15)
    c.add_argument("--steps", type=int, nargs="+", default=[0, 3, 7])
    b = sub.add_parser("bench")
    b.add_argument("snapshot")
    b.add_argument("fp8_snapshot")
    b.add_argument("captures", nargs="+")
    b.add_argument("--profile", required=True)
    b.add_argument("--out", required=True)
    k = sub.add_parser("compiled")
    k.add_argument("snapshot")
    k.add_argument("captures", nargs="+")
    k.add_argument("--out", required=True)
    k.add_argument("--sage", action="store_true", help="also bf16 and INT8 with SageAttention in place of SDPA")
    r = sub.add_parser("fp32ref")
    r.add_argument("snapshot")
    r.add_argument("captures", nargs="+")
    r.add_argument("--out", required=True)
    args = parser.parse_args()
    {"capture": capture, "bench": bench, "compiled": compiled, "fp32ref": fp32_reference}[args.command](args)


if __name__ == "__main__":
    main()
