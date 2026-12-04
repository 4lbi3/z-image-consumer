"""Measure this computer for the planner: writes a machine profile (JSON).

usage: calibrate.py SNAPSHOT PROFILE.json [--name NAME] [--quick]

What it measures, in about two minutes:

- the CUDA context (VRAM outside PyTorch's allocator);
- pinned host-to-device copies, and registering host memory with the driver;
- unbuffered reads of the weight files (the disk speed the runtime sees);
- the compute time of one transformer block at several sequence lengths, with
  random weights of the real shapes (time does not depend on the values);
- the full-frame VAE decode at a few sizes that fit in VRAM;
- one real 512x512 image without caches, for what the pipeline adds around the
  phases and for the process RAM (``--quick`` skips it and keeps defaults).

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

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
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


def measure_context():
    torch.empty(1, device="cuda")
    free, total = torch.cuda.mem_get_info()
    return total, total - free - torch.cuda.memory_reserved()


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


def measure_disk(snapshot, limit=4 * GiB):
    """Read transformer blocks the way the runtime does: unbuffered, into a pinned buffer."""
    refs = index_directory(snapshot / "transformer")
    groups = {}
    for name, ref in refs.items():
        if name.startswith("layers."):
            groups.setdefault(".".join(name.split(".")[:2]), []).append(ref)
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


def measure_overflow(snapshot, machine, size=1024, limit=800 * MiB):
    """Exact decode with little VRAM: seconds per GiB that goes to mapped host RAM.

    The probe (1024x1024 under 0.8 GiB) puts about 2.2 GiB in host RAM; on the VAST
    its cost per GiB is the typical one of the 1536 and 2048 decodes."""
    from diffusers import AutoencoderKL
    from zimage_consumer.overflow import OverflowPool
    vae = AutoencoderKL.from_pretrained(snapshot / "vae", torch_dtype=torch.bfloat16)
    vae.encoder = None
    vae = vae.cuda().eval()
    z = torch.randn(1, 16, size // 8, size // 8, device="cuda", dtype=torch.bfloat16)
    pool = OverflowPool()
    with torch.inference_mode():
        torch.cuda.synchronize()
        started = time.perf_counter()
        pool.run(limit, lambda: vae.decode(z).sample)
        seconds = time.perf_counter() - started
    del vae, z
    torch.cuda.empty_cache()
    host = budget.decode_host_bytes(size, size, limit, machine)
    return seconds, (seconds - machine.vae_seconds(size * size)) / (host / GiB), pool.report()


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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--name", default=platform.node())
    parser.add_argument("--quick", action="store_true", help="skip the real image")
    parser.add_argument("--workdir", type=Path, default=Path("runs"))
    args = parser.parse_args()

    machine = budget.Machine(name=args.name)
    measured = {"device": torch.cuda.get_device_name(0), "platform": platform.platform(), "torch": torch.__version__}
    total, context = measure_context()
    machine.device_total, machine.context_bytes = total, context
    print(f"device {measured['device']}: {total / GiB:.2f} GiB, CUDA context {context / MiB:.0f} MiB", flush=True)

    machine.h2d_Bps, pin = measure_copies()
    machine.pin_s_per_GiB = pin
    print(f"host to device {machine.h2d_Bps / 1e9:.1f} GB/s, pinning {pin:.2f} s/GiB", flush=True)

    machine.disk_Bps = measure_disk(args.snapshot)
    print(f"disk (unbuffered) {machine.disk_Bps / 1e9:.2f} GB/s", flush=True)

    tokens = [1056, 2080, 4128, 6176, 9344, 12416, 16512]
    blocks = measure_blocks(args.snapshot, tokens)
    machine.block_a, machine.block_b = fit_power(list(blocks.items()))
    print("transformer block: " + ", ".join(f"{t} tokens {s * 1000:.0f} ms" for t, s in blocks.items()), flush=True)

    # Only sizes far from the VRAM limit: close to it cuDNN falls back to another
    # algorithm and the time is no longer the full-frame decode's.
    free = torch.cuda.mem_get_info()[0]
    sizes = [s for s in (512, 768, 1024, 1280) if machine.decode_bytes_per_pixel * s * s < 0.6 * free]
    decodes = measure_decodes(args.snapshot, sizes)
    if len(decodes) >= 3:
        machine.vae_c, machine.vae_a, machine.vae_b = fit_with_constant([(p / 1e6, s) for p, s in decodes.items()])
    print("VAE decode: " + ", ".join(f"{int(p ** 0.5)}² {s:.2f} s" for p, s in decodes.items()), flush=True)
    measured.update({"block_s_by_tokens": blocks, "decode_s_by_pixels": decodes})

    seconds, machine.overflow_s_per_GiB, report = measure_overflow(args.snapshot, machine)
    measured["overflow_probe"] = {"seconds": seconds, **report}
    print(f"exact decode 1024² in 0.8 GiB of VRAM: {seconds:.1f} s, "
          f"{machine.overflow_s_per_GiB:.1f} s per GiB in host RAM", flush=True)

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
