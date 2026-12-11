"""Measure this computer for the planner: writes a machine profile (JSON).

usage: calibrate.py SNAPSHOT PROFILE.json [--name NAME] [--quick] [--disk-dir DIR]

Without --disk-dir the disk is read on the installed transformer: bf16, else FP8, ConvRot or DF11.

What it measures, in about two minutes:

- the CUDA context (VRAM outside PyTorch's allocator) of this process alone: on Linux,
  where CUDA's count has every process, as the driver's count after the context less the
  count before it, on the same GPU; on Windows CUDA's count is this process's already;
- pinned host-to-device copies, and registering host memory with the driver;
- unbuffered reads of the weight files (the disk speed the runtime sees);
- the compute time of one transformer block at several sequence lengths, with
  random weights of the real shapes (time does not depend on the values);
- with Triton and the ConvRot weights (docs/convrot.md): ConvRot's compiled block at a
  few sequence lengths, random int8 weights of the real shapes, and its compiles, with
  an empty inductor cache and from the cache on disk (``--no-convrot`` skips it; the
  planner then uses ``budget.CONVROT_BLOCK_RATIO`` and the default compile times; so it
  does when the block fails to compile or run here: the error is printed and kept in the
  profile's ``measured.convrot_error``, and the rest of the measure goes on);
- the full-frame VAE decode at a few sizes that fit in VRAM;
- one real 512x512 image without caches, for what the pipeline adds around the
  phases and for the process RAM (``--quick`` skips it and keeps defaults; so does a
  snapshot without the bf16 transformer or text encoder, e.g. with DF11 only).

Nothing here touches the weights' bytes or the results: it only times.
"""

import argparse
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import zimage_consumer  # noqa: E402,F401  (pins Triton's FP fusion before torch loads Triton)
import torch  # noqa: E402

from zimage_consumer import budget  # noqa: E402
from zimage_consumer.budget import GiB, MiB  # noqa: E402
from zimage_consumer.streaming import PinnedBuffer, Reader, Stats  # noqa: E402
from zimage_consumer.weights import index_directory  # noqa: E402


def best_of(function, repeats=3):
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        started = time.perf_counter()
        function()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - started)
    return min(times)


def device_count_before_cuda():
    """The GPU CUDA will open and the driver's count of its memory in use, read before this
    process creates its CUDA context."""
    from zimage_consumer.engine import _uuid_before_cuda, device_used_bytes
    uuid = _uuid_before_cuda()
    return uuid, device_used_bytes(uuid)


def measure_context(before=(None, None), windows=sys.platform == "win32"):
    """Device total, this process's context and libraries (outside PyTorch's allocator),
    and how the context was told apart.

    Linux: ``cudaMemGetInfo`` counts every process, so what other programs hold while
    calibrating would be taken as this process's context (and the profile would keep
    it after they close). The driver's count after the context less the count before it,
    on the same GPU, is this process's alone. Windows (WDDM): CUDA's count does not see
    other processes and is used as it is."""
    torch.empty(1, device="cuda")
    free, total = torch.cuda.mem_get_info()
    reserved = torch.cuda.memory_reserved()
    in_use = total - free - reserved
    if windows:
        return total, in_use, "cudaMemGetInfo (WDDM: this process only)"
    from zimage_consumer.engine import device_used_bytes
    from zimage_consumer.provenance import gpu_uuid
    uuid_before, used_before = before
    uuid = gpu_uuid()
    used_after = device_used_bytes(uuid) if uuid else None
    if used_before is not None and used_after is not None and uuid_before == uuid:
        return total, max(0, used_after - used_before - reserved), "driver count after the context less before"
    print("warning: the driver's count could not be read for this GPU before and after the CUDA context; "
          "the context is what CUDA sees in use, other programs included: calibrate with nothing else on "
          "the GPU", flush=True)
    return total, in_use, "cudaMemGetInfo (other programs included)"


def measure_dequant(rows=10240, columns=3840):
    """FP8 profile: bf16 bytes per second written by the dequantization of the runtime
    (``Unit.bind``: ``q.to(bfloat16) * scale`` into the work buffer), on a matrix the
    size of a transformer feed-forward weight."""
    q = torch.randn(rows, columns, device="cuda").to(torch.float8_e4m3fn)
    scale = torch.rand(rows, 1, device="cuda").to(torch.bfloat16)
    out = torch.empty(rows, columns, device="cuda", dtype=torch.bfloat16)
    seconds = _best(lambda: torch.mul(q.to(torch.bfloat16), scale, out=out), repeat=5)
    del q, scale, out
    torch.cuda.empty_cache()
    return rows * columns * 2 / seconds


def measure_lossless(rows=3840, columns=10240):
    """Compressed weights (docs/compression.md): bf16 bytes per second written by the GPU
    decode of ``compress.py``, on a matrix the size of a transformer feed-forward weight
    with the spread of trained weights. None when the decoder does not compile here."""
    from zimage_consumer import compress
    try:
        compress.kernel()
    except compress.CodecUnavailable as error:
        print(f"compressed weights: {error}", flush=True)
        return None
    generator = torch.Generator().manual_seed(0)
    source = (torch.randn(rows, columns, generator=generator) * 0.02).to(torch.bfloat16)
    parts = compress.to_device(compress.encode(source))
    out = torch.empty(rows, columns, device="cuda", dtype=torch.bfloat16)
    seconds = _best(lambda: compress.decode_into(out, parts), repeat=5)
    if not torch.equal(out.cpu().view(torch.int16), source.view(torch.int16)):
        raise RuntimeError("the GPU decode differs from its source")
    del parts, out
    torch.cuda.empty_cache()
    return rows * columns * 2 / seconds


def measure_copies():
    size = GiB
    started = time.perf_counter()
    host = PinnedBuffer(size)
    pin = time.perf_counter() - started
    device = torch.empty(size, dtype=torch.uint8, device="cuda")
    seconds = best_of(lambda: device.copy_(host.tensor, non_blocking=True), 5)
    del device
    host.close()
    return size / seconds, pin


def measure_disk(directory, limit=4 * GiB):
    """Read transformer blocks the way the runtime does: unbuffered, into a pinned buffer.
    ``directory``: any installed transformer (the files' format does not change the disk)."""
    refs = index_directory(directory, packed=False)
    groups = {}
    for name, ref in refs.items():
        if name.startswith("layers."):
            groups.setdefault(".".join(name.split(".")[:2]), []).append(ref)
    if not groups:
        raise SystemExit(f"no transformer blocks to read for the disk's speed in {directory}: give an installed "
                         "transformer with --disk-dir (docs/models.md#calibration)")
    reader = Reader("direct")
    stats = Stats()
    # Blocks from the end of the model: the least likely to be in any OS cache.
    units = [_spans(groups[name]) for name in sorted(groups, key=lambda n: -int(n.split(".")[1]))]
    buffer = PinnedBuffer(max(s[2] + s[3] for unit in units for s in unit.spans))
    for spans in units:
        reader.read(spans, buffer.tensor, stats)
        if stats.disk_bytes >= limit:
            break
    reader.close()
    buffer.close()
    return stats.disk_bytes / stats.disk_seconds


class _Spans:
    def __init__(self, spans):
        self.spans = spans


def _spans(refs):
    """File spans of a group of tensors, as ``streaming.Unit`` computes them."""
    from zimage_consumer.streaming import FILE_ALIGN, MERGE_GAP
    by_file = {}
    for ref in refs:
        by_file.setdefault(ref.path, []).append((ref.offset, ref.offset + ref.nbytes))
    spans, host = [], 0
    for path, ranges in by_file.items():
        merged = []
        for low, high in sorted(ranges):
            if merged and low - merged[-1][1] <= MERGE_GAP:
                merged[-1][1] = max(merged[-1][1], high)
            else:
                merged.append([low, high])
        for low, high in merged:
            start = low // FILE_ALIGN * FILE_ALIGN
            length = -(-high // FILE_ALIGN) * FILE_ALIGN - start
            spans.append((path, start, length, host))
            host += length
    return _Spans(spans)


def measure_blocks(snapshot, token_counts):
    from diffusers.models.transformers.transformer_z_image import ZImageTransformerBlock
    config = json.loads((snapshot / "transformer" / "config.json").read_text(encoding="utf-8"))
    dim, heads = config["dim"], config["n_heads"]
    with torch.device("cuda"):
        block = ZImageTransformerBlock(0, dim, heads, config["n_kv_heads"], config["norm_eps"], config["qk_norm"])
    block = block.to(torch.bfloat16).eval()
    for parameter in block.parameters():
        torch.nn.init.normal_(parameter, std=0.02)
    adaln_width = block.adaLN_modulation[0].in_features
    times = {}
    with torch.inference_mode():
        for tokens in token_counts:
            try:
                x = torch.randn(1, tokens, dim, device="cuda", dtype=torch.bfloat16)
                angles = torch.rand(1, tokens, dim // heads // 2, device="cuda") * 6.28
                freqs = torch.polar(torch.ones_like(angles), angles)
                adaln = torch.randn(1, adaln_width, device="cuda", dtype=torch.bfloat16)
                block(x, None, freqs, adaln)  # warm up
                times[tokens] = best_of(lambda: block(x, None, freqs, adaln), 3)
                del x, angles, freqs, adaln
            except torch.OutOfMemoryError:
                break
            finally:
                torch.cuda.empty_cache()
    del block
    torch.cuda.empty_cache()
    return times


def measure_convrot(snapshot, token_counts, rotate=256):
    """ConvRot's compiled block (compiled.CompiledBlocks, W8A8 with rotations): seconds per
    token count, and the seconds of its one compile (one graph for every token count) with
    an empty inductor cache, at the first count, and from the cache on disk, at the others
    (in-process caches dropped with ``torch._dynamo.reset``). None without Triton. Uses
    its own empty inductor cache, removed after."""
    try:
        import triton  # noqa: F401
    except ImportError:
        return None
    import os
    import shutil
    import tempfile
    from diffusers.models.transformers.transformer_z_image import ZImageTransformerBlock
    from zimage_consumer.compiled import CompiledBlocks
    cache = tempfile.mkdtemp(prefix="zic-inductor-")
    previous = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache
    config = json.loads((snapshot / "transformer" / "config.json").read_text(encoding="utf-8"))
    dim, heads = config["dim"], config["n_heads"]
    try:
        with torch.device("cuda"):
            block = ZImageTransformerBlock(0, dim, heads, config["n_kv_heads"], config["norm_eps"], config["qk_norm"])
        block = block.to(torch.bfloat16).eval()
        for parameter in block.parameters():
            torch.nn.init.normal_(parameter, std=0.02)
        blocks = CompiledBlocks("w8a8", rotate=rotate)
        blocks.prepare([block])
        for name in ("attention.to_q", "attention.to_k", "attention.to_v", "attention.to_out.0",
                     "feed_forward.w1", "feed_forward.w3", "feed_forward.w2"):
            linear = block.get_submodule(name)
            n, k = linear.weight.shape
            linear._parameters["weight"] = torch.nn.Parameter(
                torch.randint(-127, 128, (n, k), dtype=torch.int8, device="cuda"), requires_grad=False)
            linear._parameters["weight_scale"] = torch.nn.Parameter(
                torch.full((n,), 1e-4, dtype=torch.float32, device="cuda"), requires_grad=False)
        blocks.install([block])
        adaln_width = block.adaLN_modulation[0].in_features
        times, cold, cached = {}, [], []
        with torch.inference_mode():
            for tokens in token_counts:
                try:
                    x = torch.randn(1, tokens, dim, device="cuda", dtype=torch.bfloat16)
                    angles = torch.rand(1, tokens, dim // heads // 2, device="cuda") * 6.28
                    freqs = torch.polar(torch.ones_like(angles), angles)
                    adaln = torch.randn(1, adaln_width, device="cuda", dtype=torch.bfloat16)
                    # One graph serves every token count: the first count compiles it with an
                    # empty cache; after each reset, a count compiles it again from the cache
                    # on disk (the graph stored at another count: a restarted server's case).
                    first = best_of(lambda: block(x, None, freqs, adaln), 1)
                    times[tokens] = best_of(lambda: block(x, None, freqs, adaln), 3)
                    (cached if cold else cold).append(first - times[tokens])
                    torch._dynamo.reset()  # the next call compiles again, from the cache on disk
                    del x, angles, freqs, adaln
                except torch.OutOfMemoryError:
                    break
                finally:
                    torch.cuda.empty_cache()
        del block
        torch.cuda.empty_cache()
    finally:
        if previous is None:
            os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)
        else:
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = previous
        shutil.rmtree(cache, ignore_errors=True)
    if not times:
        return None
    # Only one count fitted: no compile from the cache was measured (the default stays).
    unmeasured = budget.Machine.__dataclass_fields__["compile_cached_s"].default
    return {"block_s_by_tokens": times, "compile_s": statistics.median(cold),
            "compile_cached_s": statistics.median(cached) if cached else unmeasured}


def measure_decodes(snapshot, sizes):
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(snapshot / "vae", torch_dtype=torch.bfloat16)
    vae.encoder = None
    vae = vae.cuda().eval()
    times = {}
    with torch.inference_mode():
        for size in sizes:
            try:
                z = torch.randn(1, 16, size // 8, size // 8, device="cuda", dtype=torch.bfloat16)
                vae.decode(z)
                times[size * size] = best_of(lambda: vae.decode(z), 2)
                del z
            except torch.OutOfMemoryError:
                break
            finally:
                torch.cuda.empty_cache()
    del vae
    torch.cuda.empty_cache()
    return times


def _best(function, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        torch.cuda.synchronize()
        started = time.perf_counter()
        function()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - started)
    return best


def measure_decode_paths(size=1024 * MiB):
    """The transfers of the exact decode (decode.py): copies between VRAM and mapped
    host RAM, kernels reading and writing mapped host RAM, and a convolution whose
    cuDNN workspace is in host RAM (128 channels at 1024x1024: 512 MiB of workspace,
    allocated and pinned as in the decode)."""
    from zimage_consumer.decode import HostMemory
    from zimage_consumer.overflow import OverflowPool
    host = HostMemory()
    h = host.empty((size // 2,))
    d = torch.empty(size // 2, dtype=torch.bfloat16, device="cuda").normal_()
    move = 2 * size / (_best(lambda: h.copy_(d)) + _best(lambda: d.copy_(h)))
    read = size / _best(lambda: h.sum())
    write = size / _best(lambda: h.fill_(1.0))
    del h, d
    host.clear()
    conv = torch.nn.Conv2d(128, 128, 3, padding=1).to("cuda", torch.bfloat16)
    x = torch.randn(1, 128, 1024, 1024, device="cuda", dtype=torch.bfloat16)
    pool = OverflowPool()
    with torch.inference_mode():
        in_vram = _best(lambda: conv(x))
        # Device memory for the output (allocated first), the workspace beyond it.
        in_host = _best(lambda: pool.run(x.nbytes + 32 * MiB, lambda: conv(x)))
    workspace = 2 * x.nbytes
    del conv, x
    torch.cuda.empty_cache()
    return {"move_Bps": move, "read_Bps": read, "write_Bps": write,
            "scratch_s_per_GiB": max(0.0, in_host - in_vram) / (workspace / GiB),
            "scratch_probe": {"vram_s": in_vram, "host_s": in_host, "pool": pool.report()}}


def measure_decode_probes(snapshot, machine, size=1024, limits=(1200 * MiB, GiB)):
    """Two planned exact decodes (random latents: the time does not depend on the
    values). Copies and host writes in a decode are slower than alone, interleaved
    with the computation (2-2.5x on the VAST), and so is a convolution with its
    workspace in host RAM. The first probe (1024² in 1.2 GiB of VRAM) has copies and
    host writes only: their rates are scaled to match it. The second (1 GiB) adds one
    workspace in host RAM: the workspace rate is raised to match it."""
    from diffusers import AutoencoderKL
    from zimage_consumer.decode import PlannedDecode
    vae = AutoencoderKL.from_pretrained(snapshot / "vae", torch_dtype=torch.bfloat16)
    decoder = vae.decoder.to("cuda").eval()
    del vae
    z = torch.randn(1, 16, size // 8, size // 8, device="cuda", dtype=torch.bfloat16)
    planned = PlannedDecode(decoder)
    probes = []
    with torch.inference_mode():
        for limit in limits:
            planned(z, limit)  # cuDNN's plans for these shapes
            seconds = _best(lambda: planned(z, limit), repeat=2)
            probes.append({"limit_bytes": limit, "seconds": seconds, **planned.report()})
    del decoder, z, planned
    torch.cuda.empty_cache()

    def fixed(plan):
        return (machine.vae_seconds(size * size) + machine.decode_extra_s
                + machine.pin_s_per_GiB * plan["pinned_bytes"] / GiB + plan["host_read_bytes"] / machine.decode_read_Bps)

    def transfers(plan):
        return plan["moved_bytes"] / machine.decode_move_Bps + plan["host_write_bytes"] / machine.decode_write_Bps

    copies, scratch = probes
    factor = max(1.0, (copies["seconds"] - fixed(copies)) / transfers(copies)) if transfers(copies) else 1.0
    machine.decode_move_Bps /= factor
    machine.decode_write_Bps /= factor
    if scratch["scratch_bytes"]:
        rest = scratch["seconds"] - fixed(scratch) - transfers(scratch)
        machine.decode_scratch_s_per_GiB = max(machine.decode_scratch_s_per_GiB,
                                               rest / (scratch["scratch_bytes"] / GiB))
    return factor, probes


def fit_power(points):
    """y = a*x + b*x^2, least squares, b >= 0."""
    import numpy
    x = numpy.array([p for p, _ in points], dtype=float)
    y = numpy.array([v for _, v in points], dtype=float)
    (a, b), *_ = numpy.linalg.lstsq(numpy.stack([x, x * x], 1), y, rcond=None)
    if b < 0:
        a, b = float((x * y).sum() / (x * x).sum()), 0.0
    return float(a), float(b)


def fit_with_constant(points):
    import numpy
    x = numpy.array([p for p, _ in points], dtype=float)
    y = numpy.array([v for _, v in points], dtype=float)
    (c, a, b), *_ = numpy.linalg.lstsq(numpy.stack([numpy.ones_like(x), x, x * x], 1), y, rcond=None)
    return float(c), float(a), float(b)


def run_image(snapshot, workdir, vram_gib):
    """One 512x512 image through tools/capture.py, no caches: overheads and RAM."""
    workdir.mkdir(parents=True, exist_ok=True)  # runs/ is not in a fresh clone
    corpus = workdir / "calibration-corpus.json"
    corpus.write_text(json.dumps({"prompts": {"calibration": "a red bicycle leaning on a white wall"},
                                  "resolutions": {"512": [512, 512]}, "seeds": [1]}), encoding="utf-8")
    output = workdir / "calibration-run"
    if output.exists():
        import shutil
        shutil.rmtree(output)
    command = [sys.executable, str(Path(__file__).with_name("capture.py")), str(snapshot), str(corpus), str(output),
               "--runtime", "consumer", "--vram-budget-gib", str(vram_gib), "--vae-tiling", "exact"]
    subprocess.run(command, check=True)
    return [json.loads(p.read_text(encoding="utf-8")) for p in output.glob("*/manifest.json")]


def full_probe_missing(snapshot):
    """The bf16 components the real image needs and the snapshot lacks: it runs
    tools/capture.py's runtime in the exact mode on the snapshot's own weights, and its
    planner's inventory reads them too. [] when it can run."""
    from zimage_consumer.models import bf16_component
    return [name for name in ("transformer", "text_encoder") if bf16_component(snapshot, name) is None]


class ConvRotProbeFailed(Exception):
    """ConvRot's compiled block failed to compile or run here (Triton imports)."""


DISK_KINDS = ("bf16", "fp8", "convrot", "lossless")  # the model manager's order (downloads._calibration_weights)


def disk_directory(snapshot, convrot_dir=None):
    """The installed transformer whose files are read for the disk's speed when
    ``--disk-dir`` is not given: the snapshot's bf16 one, or else the FP8, ConvRot or
    compressed (DF11) copy beside it, as the model manager picks it. ``(kind, directory)``,
    or None when no transformer is complete (0.2.0's external re-review, finding 6: with
    DF11 alone the bf16 directory was read, and had no blocks)."""
    from zimage_consumer.models import planner_weights
    found = planner_weights(snapshot, convrot_dir=convrot_dir).dit
    return next(((kind, found[kind]) for kind in DISK_KINDS if kind in found), None)


def measure_into(machine, snapshot, convrot_dir, measured=None):
    """ConvRot's block and compiles into ``machine`` when Triton and its weights are there.

    The probe is optional: when its block fails to compile or run (Triton imports, but
    its compiler or a kernel fails), ``machine`` keeps ConvRot's defaults
    (``budget.CONVROT_BLOCK_RATIO`` and the default compile times), the error goes into
    ``measured["convrot_error"]``, and ``ConvRotProbeFailed`` is raised for the caller to
    report (the general measure goes on: 0.2.0's external re-review, finding 5)."""
    from zimage_consumer.models import int8_component
    if measured is None:
        measured = machine.measured
    if int8_component(Path(convrot_dir) / "transformer", rotate=256, snapshot=snapshot) is None:
        print("ConvRot: weights not installed, not measured (the planner uses "
              f"{budget.CONVROT_BLOCK_RATIO} of the bf16 block)", flush=True)
        return False
    try:
        result = measure_convrot(snapshot, [1056, 2080, 4128])
    except Exception as error:
        from zimage_consumer.engine import error_line
        message = error_line(error)
        measured.pop("convrot", None)
        measured["convrot_error"] = message
        try:
            torch._dynamo.reset()  # nothing half-compiled stays for the measures after it
        except Exception:
            pass
        torch.cuda.empty_cache()
        raise ConvRotProbeFailed(message) from error
    if result is None:
        print("ConvRot: Triton not installed, not measured", flush=True)
        return False
    blocks = result["block_s_by_tokens"]
    machine.convrot_block_a, machine.convrot_block_b = fit_power(list(blocks.items()))
    machine.compile_s, machine.compile_cached_s = result["compile_s"], result["compile_cached_s"]
    measured.pop("convrot_error", None)
    measured["convrot"] = result
    print("ConvRot block: " + ", ".join(f"{t} tokens {s * 1000:.0f} ms" for t, s in blocks.items())
          + f"; a compile {result['compile_s']:.1f} s, {result['compile_cached_s']:.1f} s from the cache on disk",
          flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--name", default=platform.node())
    parser.add_argument("--quick", action="store_true", help="skip the real image")
    parser.add_argument("--workdir", type=Path, default=Path("runs"))
    parser.add_argument("--disk-dir", type=Path,
                        help="the transformer whose files are read for the disk's speed (default: SNAPSHOT/transformer; "
                             "any installed format, docs/models.md)")
    parser.add_argument("--convrot-dir", type=Path,
                        help="ConvRot's weights (default: SNAPSHOT-convrot): with them and Triton, its compiled "
                             "block is measured")
    parser.add_argument("--no-convrot", action="store_true", help="do not measure ConvRot's compiled block")
    parser.add_argument("--convrot-only", action="store_true",
                        help="measure only ConvRot's compiled block and update PROFILE (which must exist)")
    parser.add_argument("--lossless-only", action="store_true",
                        help="measure only the decode of the compressed weights and update PROFILE (which must exist)")
    args = parser.parse_args()
    convrot_dir = args.convrot_dir or Path(str(args.snapshot) + "-convrot")
    if args.convrot_only:
        machine = budget.Machine.load(args.profile)
        try:
            measured = measure_into(machine, args.snapshot, convrot_dir)
        except ConvRotProbeFailed as error:  # the profile is left as it was
            raise SystemExit(f"ConvRot's compiled block failed here, not measured: {error}") from None
        if not measured:
            raise SystemExit("ConvRot's compiled block was not measured (Triton, or its weights, missing)")
        machine.save(args.profile)
        return
    if args.lossless_only:
        machine = budget.Machine.load(args.profile)
        lossless = measure_lossless()
        if lossless is None:
            raise SystemExit("the GPU decoder of the compressed weights does not compile here")
        machine.decode_Bps = lossless
        machine.measured["lossless_decode_Bps"] = lossless
        machine.save(args.profile)
        print(f"compressed weights: GPU decode {lossless / 1e9:.0f} GB/s of bf16, saved in {args.profile}", flush=True)
        return

    missing = [] if args.quick else full_probe_missing(args.snapshot)
    if missing:  # e.g. the compressed transformer only (docs/models.md#calibration)
        print(f"the real image needs the bf16 {' and '.join(missing)}, not installed: measuring without it "
              "(--quick; the process RAM and the per-step overheads keep their defaults)", flush=True)
        args.quick = True
    disk = None
    if args.disk_dir is None:  # said before any measure, as the docs promise (docs/models.md#calibration)
        disk = disk_directory(args.snapshot, convrot_dir)
        if disk is None:
            raise SystemExit(f"no transformer is installed beside {args.snapshot} (bf16, FP8, ConvRot or DF11) to "
                             "read for the disk's speed: install one, or give its directory with --disk-dir")

    before =device_count_before_cuda() if sys.platform != "win32" else (None, None)  # before CUDA starts
    machine = budget.Machine(name=args.name)
    total, context, method = measure_context(before)
    measured = {"device": torch.cuda.get_device_name(0), "platform": platform.platform(), "torch": torch.__version__,
                "context_method": method}
    machine.device_total, machine.context_bytes = total, context
    print(f"device {measured['device']}: {total / GiB:.2f} GiB, CUDA context {context / MiB:.0f} MiB", flush=True)

    machine.h2d_Bps, pin = measure_copies()
    machine.pin_s_per_GiB = pin
    machine.dequant_Bps = measure_dequant()
    print(f"FP8 dequantization {machine.dequant_Bps / 1e9:.0f} GB/s of bf16", flush=True)
    lossless = measure_lossless()
    if lossless is not None:
        machine.decode_Bps = lossless
        print(f"compressed weights: GPU decode {lossless / 1e9:.0f} GB/s of bf16", flush=True)
    print(f"host to device {machine.h2d_Bps / 1e9:.1f} GB/s, pinning {pin:.2f} s/GiB", flush=True)

    if args.disk_dir is not None:
        disk_kind, disk_dir = "given", args.disk_dir
    else:
        disk_kind, disk_dir = disk
    measured["disk_weights"] = disk_kind
    machine.disk_Bps = measure_disk(disk_dir)
    print(f"disk (unbuffered, the {disk_kind} transformer's files) {machine.disk_Bps / 1e9:.2f} GB/s", flush=True)

    tokens = [1056, 2080, 4128, 6176, 9344, 12416, 16512]
    blocks = measure_blocks(args.snapshot, tokens)
    machine.block_a, machine.block_b = fit_power(list(blocks.items()))
    print("transformer block: " + ", ".join(f"{t} tokens {s * 1000:.0f} ms" for t, s in blocks.items()), flush=True)
    if not args.no_convrot:
        try:
            measure_into(machine, args.snapshot, convrot_dir, measured)
        except ConvRotProbeFailed as error:
            # Optional: the profile is still written, or the server would stay in setup
            # mode with healthy weights (0.2.0's external re-review, finding 5).
            print(f"ConvRot: its compiled block failed here, not measured ({error}); the profile keeps "
                  f"ConvRot's defaults ({budget.CONVROT_BLOCK_RATIO} of the bf16 block, the default compile "
                  "times), and the measure goes on", flush=True)

    # Only sizes far from the VRAM limit: close to it cuDNN falls back to another
    # algorithm and the time is no longer the full-frame decode's.
    free = torch.cuda.mem_get_info()[0]
    sizes = [s for s in (512, 768, 1024, 1280) if 3200 * s * s < 0.6 * free]  # bytes per pixel of the decode
    decodes = measure_decodes(args.snapshot, sizes)
    if len(decodes) >= 3:
        machine.vae_c, machine.vae_a, machine.vae_b = fit_with_constant([(p / 1e6, s) for p, s in decodes.items()])
    elif len(decodes) == 2:  # a small card: no room for 1024² as diffusers runs it
        machine.vae_c = 0.0
        machine.vae_a, machine.vae_b = fit_power([(p / 1e6, s) for p, s in decodes.items()])
    print("VAE decode: " + ", ".join(f"{int(p ** 0.5)}² {s:.2f} s" for p, s in decodes.items()), flush=True)
    measured.update({"block_s_by_tokens": blocks, "decode_s_by_pixels": decodes})

    paths = measure_decode_paths()
    machine.decode_move_Bps, machine.decode_read_Bps = paths["move_Bps"], paths["read_Bps"]
    machine.decode_write_Bps, machine.decode_scratch_s_per_GiB = paths["write_Bps"], paths["scratch_s_per_GiB"]
    factor, probes = measure_decode_probes(args.snapshot, machine)
    measured["decode_paths"] = paths
    measured["decode_probes"] = {"factor": factor, "probes": probes}
    print(f"exact decode transfers: copies {paths['move_Bps'] / 1e9:.1f} GB/s, kernels reading host RAM "
          f"{paths['read_Bps'] / 1e9:.1f} GB/s, writing {paths['write_Bps'] / 1e9:.1f} GB/s, "
          f"workspace in host RAM {paths['scratch_s_per_GiB']:.1f} s/GiB; exact decodes 1024² in 1.2 and 1 GiB "
          f"of VRAM {probes[0]['seconds']:.1f} and {probes[1]['seconds']:.1f} s: copies and host writes "
          f"{factor:.1f}x slower inside the decode, workspace in host RAM "
          f"{machine.decode_scratch_s_per_GiB:.1f} s/GiB", flush=True)

    if not args.quick:
        torch.cuda.empty_cache()
        vram = min(5.5, (total - 256 * MiB) / GiB)
        manifest = run_image(args.snapshot, args.workdir, round(vram, 2))[0]
        report = manifest["runtime_report"]
        rest = manifest["memory"]["process_peak_rss_GiB"] * GiB
        machine.base_rss = int(rest)
        # What the pipeline adds around the phases. The per-step costs (embedders,
        # scheduler, clocks ramping up at the first step) show only in a compute-bound
        # step; without caches a 512x512 step is disk-bound, so they keep their
        # defaults (measured on the VAST, the same GPU family) unless this one is not.
        inventory = budget.Inventory.from_snapshot(args.snapshot)
        transformer = next(p for p in report["phases"] if p["phase"] == "transformer")
        caption = transformer["tokens"] - (512 // 16) ** 2
        predicted = budget.evaluate(inventory, machine, 512, 512, round(vram, 2), 0, 0, caption_tokens=caption)
        steps = manifest["step_seconds"]
        seconds = manifest["seconds"]
        if predicted["bound"] == "compute":
            extra = statistics.median(steps[1:]) - predicted["seconds"]["step"] + machine.step_extra_s
            machine.step_extra_s = max(0.0, extra)
        # The disk as the runtime reads it: every unit of a whole image (about 80 GB).
        io = report["io"]
        if io["disk_seconds"] > 5:
            machine.disk_Bps = io["disk_bytes"] / io["disk_seconds"]
        machine.other_s = max(0.0, seconds["total"] - seconds["encode"] - seconds["denoise"] - seconds["decode"]
                              - predicted["seconds"]["load"])
        measured["image"] = {"seconds": seconds, "step_seconds": steps, "memory": manifest["memory"],
                             "io": report["io"]}
        print(f"512x512 image: {seconds['total']:.1f} s, peak RAM {rest / GiB:.2f} GiB, "
              f"disk while streaming {machine.disk_Bps / 1e9:.2f} GB/s", flush=True)

    machine.measured = measured
    args.profile.parent.mkdir(parents=True, exist_ok=True)
    machine.save(args.profile)
    print(f"profile written to {args.profile}")


if __name__ == "__main__":
    main()
