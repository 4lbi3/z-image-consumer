"""ConvRot's compiled blocks, compiled when the performance mode is installed (docs/models.md#the-compile).

The first ConvRot image of a process compiles the blocks' one graph (docs/performance.md),
about 8–10 s on the laptop, or loads it from the inductor's cache on disk in 1–2 s. Run
here, at install time, the compile leaves that cache and ``graphs.json`` ready, so the
user's very first image only loads it.

It makes the graph a real image makes: one 512x512 performance-mode image through the
engine, with ConvRot forced, in this process (the server runs it as a subprocess with the
GPU to itself). Then it calls the compiled graph at the token counts of every size the page
offers, each with the shortest and the longest caption, and of the extreme custom sizes:
none may compile another graph. The image is not saved.

``python -m zimage_consumer.precompile SNAPSHOT PROFILE [--force]`` prints one JSON object
per line: ``{"phase": ...}`` as it goes (``estimate_s`` with the plan), then
``{"done": true, ...}``. Exit status 0 when the graph is compiled and serves every count,
2 when it cannot run here (ConvRot or Triton missing), 3 when a count compiled another
graph.
"""

import argparse
import json
from pathlib import Path
import sys
import time

GRAPHS = "graphs.json"  # in the compile directory: the graphs compiled, with PyTorch's and Triton's versions
PROMPT = "a lighthouse on a cliff at dawn, photograph"
SIZE = 512  # the cheapest image that runs the compiled blocks
# The custom sizes' extremes (engine.MIN_SIDE, MAX_SIDE): the fewest image tokens, and the
# narrowest and widest frames.
EXTREMES = ((256, 256), (256, 2048), (2048, 256))
CAPTIONS = (32, 512)  # the shortest and the longest caption, padded
CHECK_SECONDS = 5.0  # the token counts' check, added to the plan for the estimate
# The image's budgets at most (GiB), less when the machine has less free: the graph is the
# same under any budget, and the server beside it keeps its own process's memory.
VRAM_GIB, RAM_GIB = 4.0, 6.0


def versions():
    """The PyTorch and Triton versions installed now, as ``graphs.json`` records them."""
    from . import triton_setup
    found = triton_setup.triton_version()
    return triton_setup.torch_version(), found[1] if found else None


def cached_graphs(compile_dir):
    """The graphs ``graphs.json`` lists for the PyTorch and Triton installed now (an empty
    set when it is missing, unreadable, or from other versions)."""
    from . import budget
    try:
        record = json.loads((Path(compile_dir) / GRAPHS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    if (record.get("torch"), record.get("triton")) != versions():
        return set()
    # Only this version's graph: the token counts 0.2.0 compiled before its prompt fix
    # (integers) were other graphs, which the dynamic one does not find in the cache.
    return {key for key in record.get("graphs", []) if key == budget.COMPILED_GRAPH}


def recorded_call(compile_dir):
    """The compiled call ``graphs.json`` records (``CompiledBlocks.spec``: what the blocks'
    first call was given), when it lists the graph for the PyTorch and Triton installed
    now; None otherwise. The server's warm-up builds its inputs from it."""
    from . import budget
    if budget.COMPILED_GRAPH not in cached_graphs(compile_dir):
        return None
    try:
        call = json.loads((Path(compile_dir) / GRAPHS).read_text(encoding="utf-8")).get("call")
    except (OSError, ValueError):
        return None
    return call if isinstance(call, dict) and isinstance(call.get("inputs"), list) else None


def state(compile_dir):
    """What the page shows: ``compiled`` when the cache serves the performance mode with
    the PyTorch and Triton installed now, ``stale`` when it was compiled for other versions
    (an upgrade), ``missing`` otherwise."""
    from . import budget
    if budget.COMPILED_GRAPH in cached_graphs(compile_dir):
        return "compiled"
    return "stale" if (Path(compile_dir) / GRAPHS).is_file() else "missing"


def token_counts(sizes, captions=CAPTIONS):
    """The block's token counts for each (width, height): the noise refiners' (image
    tokens) and the main layers' (image and caption), padded as diffusers pads them."""
    from . import budget
    counts = set()
    for width, height in sizes:
        counts.add(budget.dit_tokens(width, height, 0))
        counts.update(budget.dit_tokens(width, height, caption) for caption in captions)
    return sorted(counts)


def preset_sizes():
    from .server import SIZES
    return [(width, height) for _, width, height in SIZES]


def run(snapshot, profile, emit, force=False):
    """Compile (or load) the graph with one image, then check every count. Returns the exit status."""
    import torch
    from . import budget
    from .engine import Engine, Request
    started = time.monotonic()
    emit({"phase": "start"})
    engine = Engine(snapshot, profile)
    if engine.convrot is None:
        emit({"error": "ConvRot's transformer is not installed"})
        return 2
    if not engine.triton_ready():
        emit({"error": "Triton is not checked with this PyTorch (Models: Triton)"})
        return 2
    sizes = preset_sizes() + list(EXTREMES)
    counts = token_counts(sizes)
    # Done already only when the warm-up's call is recorded too: a graph compiled by an
    # earlier build has none, and this image records it (the next start warms up).
    if not force and budget.COMPILED_GRAPH in engine.compiled_cached() and recorded_call(engine.compile_dir):
        emit({"done": True, "already": True, "seconds": round(time.monotonic() - started, 1)})
        return 0
    engine.allowed = {**engine.allowed, "dit": {"convrot"}}  # the graph is ConvRot's: no other transformer
    defaults = engine.defaults()
    request = Request(PROMPT, SIZE, SIZE, seed=0, vram_gib=min(VRAM_GIB, defaults["vram_gib"]),
                      ram_gib=min(RAM_GIB, defaults["ram_gib"]), mode="performance")
    plan = engine.plan(request)
    if plan["profile"]["dit"] != "convrot":
        emit({"error": f"the planner did not choose ConvRot here ({plan['profile']['dit']})"})
        return 2
    emit({"phase": "compile", "estimate_s": round(time.monotonic() - started + plan["seconds"]["total"]
                                                  + CHECK_SECONDS, 1),
          "planned_compile": sorted(plan.get("compile", ()))})
    blocks = engine.compiled_blocks()
    blocks.keep_inputs = True
    result = engine.generate(request, progress=lambda event: event.get("phase") in ("load", "encode", "decode")
                             and emit({"phase": event["phase"]}))
    blocks.keep_inputs = False
    image_s = result.seconds["total"]
    # The inputs kept are views of the runtime's buffers: copied, so that the runtime's
    # memory is freed before the largest counts run.
    blocks.copy_kept_inputs()
    engine.drop_runtime()
    emit({"phase": "check", "counts": len(counts)})
    checked = time.monotonic()
    compiled = blocks.check_tokens(counts)
    blocks.last_inputs = None
    torch.cuda.empty_cache()
    report = {"done": compiled == 0, "seconds": round(time.monotonic() - started, 1), "image_s": image_s,
              "compile_s": round(blocks.seconds, 2), "graphs": blocks.compiles - compiled,
              "check_s": round(time.monotonic() - checked, 1), "counts": len(counts), "check_compiled": compiled,
              "sizes": [f"{w}x{h}" for w, h in sizes]}
    if compiled:
        report["error"] = (f"{compiled} other graph(s) compiled at the sizes' token counts: the planner prices "
                           "one graph only")
    emit(report)
    return 0 if compiled == 0 else 3


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m zimage_consumer.precompile", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--force", action="store_true", help="compile even when the cache lists the graph")
    args = parser.parse_args(argv)
    return run(args.snapshot, args.profile, lambda event: print(json.dumps(event), flush=True), force=args.force)


if __name__ == "__main__":
    sys.exit(main())
