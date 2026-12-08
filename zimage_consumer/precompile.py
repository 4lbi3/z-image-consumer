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
graph or the record could not be written.

``graphs.json`` says the compile is finished (``validated``) only once every count is
checked: the image itself records the graph and its call first, and a run stopped, out of
memory or failed during the check leaves the record unchecked, which ``state`` reports as
``stale`` (the Models panel offers Compile now, and ``models compile`` runs again).
"""

import argparse
import json
import os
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


def inductor_dir(compile_dir):
    """The inductor's cache directory of this process: ``TORCHINDUCTOR_CACHE_DIR`` (the
    engine sets it, to the user's own or to ``inductor`` in the compile directory, and the
    compile's subprocess inherits it), else the engine's default."""
    return Path(os.environ.get("TORCHINDUCTOR_CACHE_DIR") or Path(compile_dir) / "inductor")


def _same_path(a, b):
    return os.path.normcase(os.path.abspath(str(a))) == os.path.normcase(os.path.abspath(str(b)))


# The inductor cache's entries a compiled graph is loaded from: the FX graph and the
# AOTAutograd caches (one file each for the blocks' graph; the generated code and the
# Triton kernels sit beside them under names they hold).
CACHE_ENTRIES = ("fxgraph", "aotautograd")


def cache_entries(directory):
    """The FX graph and AOTAutograd cache files under ``directory``, relative and sorted
    (an empty list when there are none)."""
    directory = Path(directory)
    found = []
    for kind in CACHE_ENTRIES:
        top = directory / kind
        if not top.is_dir():
            continue
        for root, _, files in os.walk(top):
            found.extend(Path(root, name).relative_to(directory).as_posix() for name in files)
    return sorted(found)


def device():
    """The GPU this process compiles for (name and compute capability), when CUDA is
    already initialised here; None otherwise (nothing here initialises it: the model
    manager's page reads the record without touching the GPU)."""
    torch = sys.modules.get("torch")
    try:
        if torch is None or not torch.cuda.is_initialized():
            return None
        major, minor = torch.cuda.get_device_capability(0)
        return f"{torch.cuda.get_device_name(0)} sm_{major}{minor}"
    except Exception:
        return None


def environment(compile_dir):
    """What a record must match besides the versions: the inductor's cache directory, the
    entries in it, and the GPU (``device``)."""
    directory = inductor_dir(compile_dir)
    return {"inductor": str(directory), "entries": cache_entries(directory), "device": device()}


def read_record(compile_dir):
    """``graphs.json`` as a dict whose fields have their types; None when it is missing,
    unreadable or malformed (an array, ``graphs`` not a list, ...): such a record is
    stale, never an error (the Models panel reads it at every poll)."""
    try:
        record = json.loads((Path(compile_dir) / GRAPHS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict):
        return None
    if not isinstance(record.get("graphs"), list):
        return None
    entries = record.get("entries")
    if entries is not None and not (isinstance(entries, list) and all(isinstance(e, str) for e in entries)):
        return None
    return record


def _why_not_cached(record, compile_dir):
    """Why ``record``'s graphs are not served by this process's inductor cache (None:
    they are). The inductor keys its cache on the PyTorch and Triton versions and on the
    GPU: another one compiles again. The cache's directory is the one recorded, and the
    entries recorded are still in it (an emptied or other directory compiles again)."""
    if record is None:
        return "the record is unreadable or malformed"
    if (record.get("torch"), record.get("triton")) != versions():
        return "PyTorch or Triton changed since the compile"
    if record.get("inductor") is None or record.get("entries") is None:
        return "the record does not say where the inductor's cache is (an earlier build)"
    directory = inductor_dir(compile_dir)
    if not _same_path(record["inductor"], directory):
        return "the inductor's cache directory changed since the compile"
    if any(not (directory / entry).is_file() for entry in record["entries"]):
        return "the inductor's cache was cleared since the compile"
    now = device()
    if record.get("device") is not None and now is not None and record["device"] != now:
        return "the GPU changed since the compile"
    return None


def cached_graphs(compile_dir):
    """The graphs ``graphs.json`` lists that the inductor's cache serves here: for the
    PyTorch, Triton and GPU of this process, in its cache directory (an empty set when
    the record is missing, malformed, or for something else: ``_why_not_cached``)."""
    from . import budget
    record = read_record(compile_dir)
    if _why_not_cached(record, compile_dir) is not None:
        return set()
    # Only this version's graph: the token counts 0.2.0 compiled before its prompt fix
    # (integers) were other graphs, which the dynamic one does not find in the cache.
    return {key for key in record["graphs"] if key == budget.COMPILED_GRAPH}


def _call_of(record):
    call = record.get("call") if record is not None else None
    return call if isinstance(call, dict) and isinstance(call.get("inputs"), list) else None


def recorded_call(compile_dir):
    """The compiled call ``graphs.json`` records (``CompiledBlocks.spec``: what the blocks'
    first call was given), when it lists the graph the cache serves here
    (``cached_graphs``); None otherwise. The server's warm-up builds its inputs from it."""
    from . import budget
    if budget.COMPILED_GRAPH not in cached_graphs(compile_dir):
        return None
    return _call_of(read_record(compile_dir))


def validated(record):
    """Whether ``record`` says the compile's check passed (``run``: every size's token
    counts served by the one graph)."""
    return isinstance(record, dict) and isinstance(record.get("validated"), dict)


def state_reason(compile_dir):
    """``(state, reason)``: ``compiled`` when the install-time compile ran to its end for
    the graph the cache serves here, with the call the warm-up needs; ``missing`` without
    a record; ``stale`` otherwise (the Models panel offers Compile now): another PyTorch,
    Triton, GPU or cache directory, a record from an earlier build without the warm-up's
    call, a compile that failed, was stopped or was never checked (a graph an image
    compiled on its own), or a malformed record. ``reason`` says which (None: compiled)."""
    from . import budget
    if not (Path(compile_dir) / GRAPHS).is_file():
        return "missing", "not compiled yet"
    record = read_record(compile_dir)
    why = _why_not_cached(record, compile_dir)
    if why is None and budget.COMPILED_GRAPH not in record["graphs"]:
        why = "the record lists no graph of this build"
    if why is None and _call_of(record) is None:
        why = "the record has no call for the warm-up (an earlier build)"
    if why is None and not validated(record):
        why = "the compile's check of every size did not finish"
    return ("compiled", None) if why is None else ("stale", why)


def state(compile_dir):
    """What the page shows: ``compiled``, ``stale`` or ``missing`` (``state_reason``)."""
    return state_reason(compile_dir)[0]


def write_record(compile_dir, record):
    """``graphs.json`` written whole (a temporary file replaced), with this process's
    ``environment``. Returns whether it was written."""
    try:
        directory = Path(compile_dir)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / GRAPHS
        temporary = path.with_name(path.name + ".tmp")
        now = environment(directory)
        if now["device"] is None:  # CUDA not initialised here: the GPU recorded stays
            now["device"] = record.get("device")
        temporary.write_text(json.dumps({**record, **now}), encoding="utf-8")
        os.replace(temporary, path)
        return True
    except OSError:
        return False


def set_validated(compile_dir, check=None):
    """The record marked as checked (``check``: what the check covered), or, with None,
    its mark removed: before a compile runs, so that one stopped or failed halfway is not
    taken for a finished one. Returns whether the record was written."""
    record = read_record(compile_dir)
    if record is None:
        return False
    record = {k: v for k, v in record.items() if k != "validated"}
    if check is not None:
        record["validated"] = dict(check)
    return write_record(compile_dir, record)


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
    # Done already only when an earlier compile ran to its end for the graph the cache
    # serves here, and recorded the warm-up's call (``state``): a graph compiled by an
    # earlier build has no call, and one an image compiled, or a compile stopped or
    # failed during its check, was never checked.
    if torch.cuda.is_available():
        torch.cuda.init()  # so that the record's GPU is compared with this one (``device``)
    if not force and state(engine.compile_dir) == "compiled":
        emit({"done": True, "already": True, "seconds": round(time.monotonic() - started, 1)})
        return 0
    # Not finished until the check passes: a run stopped or failed from here on leaves
    # the record unchecked (``stale``), whatever an earlier run left.
    set_validated(engine.compile_dir, None)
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
    elif recorded_call(engine.compile_dir) is None:
        # The image did not record the graph and its call for this cache (a write that
        # failed, a call that could not be described): not a finished compile.
        report.update({"done": False, "error": "the image recorded no compiled call for the warm-up (graphs.json)"})
    elif not set_validated(engine.compile_dir, {"counts": len(counts), "sizes": len(sizes),
                                                "seconds": report["seconds"]}):
        report.update({"done": False, "error": "the compile's record (graphs.json) could not be written"})
    emit(report)
    return 0 if report["done"] else 3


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
