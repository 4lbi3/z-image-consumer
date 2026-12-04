"""Hardware microbenchmarks for the Z-Image-Turbo memory plan.

Measures, on the current GPU, the quantities the streaming planner depends on:
host-to-device bandwidth (pinned and pageable), its overlap with compute on another
stream, bfloat16 GEMM throughput on the real DiT shapes, the SDPA backends PyTorch
can use for the DiT attention, and optionally raw disk read throughput. Prints one
JSON document.
"""

import argparse
import json
import mmap
import os
import platform
import time

import torch
import torch.nn.functional as F

DIM, FFN, HEADS, HEAD_DIM = 3840, 10240, 30, 128
BLOCK_BYTES = 361_800_000  # one modulated DiT block in bfloat16


def cuda_time(fn, repeat, warmup=2):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeat):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / 1000 / repeat


def bench_copies(results):
    device_buffer = torch.empty(BLOCK_BYTES, dtype=torch.uint8, device="cuda")
    pinned = torch.empty(BLOCK_BYTES, dtype=torch.uint8, pin_memory=True)
    pageable = torch.empty(BLOCK_BYTES, dtype=torch.uint8)
    pageable.fill_(1)
    pinned.fill_(1)
    out = {}
    out["h2d_pinned_GBps"] = BLOCK_BYTES / cuda_time(lambda: device_buffer.copy_(pinned, non_blocking=True), 10) / 1e9
    out["h2d_pageable_GBps"] = BLOCK_BYTES / cuda_time(lambda: device_buffer.copy_(pageable), 5) / 1e9
    out["d2h_pinned_GBps"] = BLOCK_BYTES / cuda_time(lambda: pinned.copy_(device_buffer, non_blocking=True), 10) / 1e9

    # Overlap: FFN-sized GEMMs on the default stream while blocks are copied on a side stream.
    a = torch.randn(4224, DIM, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(FFN, DIM, dtype=torch.bfloat16, device="cuda")
    gemm = lambda: torch.nn.functional.linear(a, w)
    alone = cuda_time(gemm, 50)
    copy_stream = torch.cuda.Stream()
    copies = 6
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.cuda.stream(copy_stream):
        for _ in range(copies):
            device_buffer.copy_(pinned, non_blocking=True)
    n = 0
    while not copy_stream.query():
        gemm()
        torch.cuda.current_stream().synchronize()
        n += 1
    copy_stream.synchronize()
    elapsed = time.perf_counter() - t0
    out["overlap_h2d_GBps"] = copies * BLOCK_BYTES / elapsed / 1e9
    out["overlap_gemm_slowdown"] = (elapsed / max(n, 1)) / alone if n else None
    results["copies"] = out


def bench_gemm(results):
    out = {}
    for tokens in (4224, 1088):
        for name, (k, n) in {"qkvo": (DIM, DIM), "w1_w3": (DIM, FFN), "w2": (FFN, DIM)}.items():
            x = torch.randn(tokens, k, dtype=torch.bfloat16, device="cuda")
            w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
            seconds = cuda_time(lambda: F.linear(x, w), 30)
            out[f"{tokens}_{name}_TFLOPS"] = 2 * tokens * k * n / seconds / 1e12
    results["gemm_bf16"] = out


def bench_sdpa(results):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    out = {}
    for tokens in (4224, 1088):
        q, k, v = (torch.randn(1, HEADS, tokens, HEAD_DIM, dtype=torch.bfloat16, device="cuda") for _ in range(3))
        flops = 4 * tokens * tokens * HEAD_DIM * HEADS
        for backend in (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH):
            try:
                with sdpa_kernel(backend):
                    seconds = cuda_time(lambda: F.scaled_dot_product_attention(q, k, v), 10)
                out[f"{tokens}_{backend.name}_ms"] = round(seconds * 1000, 3)
                out[f"{tokens}_{backend.name}_TFLOPS"] = flops / seconds / 1e12
            except RuntimeError as error:
                out[f"{tokens}_{backend.name}"] = f"unavailable: {str(error).splitlines()[0][:120]}"
    results["sdpa"] = out


def bench_disk(results, path, megabytes):
    """Sequential read with O_DIRECT (bypasses the page cache) and buffered."""
    size = min(os.path.getsize(path), megabytes << 20)
    chunk = 64 << 20
    out = {"file": path, "bytes": size}
    if hasattr(os, "O_DIRECT"):
        buffer = mmap.mmap(-1, chunk)
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        try:
            t0, done = time.perf_counter(), 0
            while done < size:
                read = os.preadv(fd, [buffer], done)
                if read <= 0:
                    break
                done += read
            out["direct_GBps"] = done / (time.perf_counter() - t0) / 1e9
        finally:
            os.close(fd)
    t0, done = time.perf_counter(), 0
    with open(path, "rb", buffering=0) as handle:
        buffer = bytearray(chunk)
        view = memoryview(buffer)
        while done < size:
            read = handle.readinto(view)
            if not read:
                break
            done += read
    out["buffered_GBps"] = done / (time.perf_counter() - t0) / 1e9
    results["disk"] = out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--disk-file")
    parser.add_argument("--disk-megabytes", type=int, default=8192)
    parser.add_argument("--skip", nargs="*", default=[])
    args = parser.parse_args()
    properties = torch.cuda.get_device_properties(0)
    results = {
        "device": properties.name, "sm_count": properties.multi_processor_count,
        "total_memory_MiB": properties.total_memory >> 20, "torch": torch.__version__,
        "cuda": torch.version.cuda, "platform": platform.platform(),
        "flash_available": torch.backends.cuda.is_flash_attention_available(),
    }
    for name, bench in (("copies", bench_copies), ("gemm", bench_gemm), ("sdpa", bench_sdpa)):
        if name not in args.skip:
            bench(results)
    if args.disk_file:
        bench_disk(results, args.disk_file, args.disk_megabytes)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
