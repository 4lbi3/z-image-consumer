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
2 when it cannot run here (ConvRot or Triton missing), 3 when the image compiled no graph
or more than one, left no entry in the inductor's cache, a count compiled another graph or
the record could not be written, 4 when another process is compiling (``record_lock``).

``graphs.json`` says the compile is finished (``validated``) only once every count is
checked: the image itself records the graph and its call first, and a run stopped, out of
memory or failed during the check leaves the record unchecked, which ``state`` reports as
``stale`` (the Models panel offers Compile now, and ``models compile`` runs again). The mark
names the graph's files in the inductor's cache (``graph_entries``): a compile that left
none (``TORCH_COMPILE_DISABLE``, the cache disabled) is not finished.

The record names the graph's files by the cache keys the compiled blocks' own compile
looked them up under (``CompiledBlocks.cache_keys``), never by what else the cache
directory holds: a file of another graph, written there by another program sharing
``TORCHINDUCTOR_CACHE_DIR``, does not stand for the blocks' graph. A record that names no
file of the graph is unknown: stale, and its graph priced as a cold compile (0.2.0's
external review 6).

One writer at a time, across processes: the compile holds ``record_lock`` from its first
read of the record to its mark, and an image's update of the record takes it too.
"""

import argparse
import contextlib
import functools
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time

from . import models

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
LOCK = ".graphs.lock"  # in the compile directory: one writer of graphs.json at a time (record_lock)
# Seconds an image waits for the record's lock: a compile in another process holds it for
# its whole run and records the graph itself, so the image leaves the record to it.
RECORD_WAIT = 2.0
BUSY_WAIT = 10.0  # ... and a compile, for another one (an image's update takes milliseconds)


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
    """The GPU this process compiles for (name and compute capability): CUDA's own when
    it is initialised here, else what nvidia-smi says of the device CUDA will call 0
    (``_device_before_cuda``: nothing here initialises CUDA, the model manager's page reads
    the record without touching the GPU). None when neither can tell: then no record is
    trusted (``load``), and the compile's subprocess, which initialises CUDA, decides."""
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_initialized():
            major, minor = torch.cuda.get_device_capability(0)
            return f"{torch.cuda.get_device_name(0)} sm_{major}{minor}"
    except Exception:
        return None
    return _device_before_cuda()


@functools.lru_cache(maxsize=1)
def _device_before_cuda():
    """``device`` without a CUDA context, from nvidia-smi: the GPU ``CUDA_VISIBLE_DEVICES``
    names first (by UUID, or by index when ``CUDA_DEVICE_ORDER=PCI_BUS_ID`` numbers them as
    nvidia-smi does), or the only kind of GPU there is. None when it cannot be told which
    (no nvidia-smi, no GPU visible, several kinds of GPU in an order nvidia-smi does not
    share). Asked once per process: the GPUs a process sees do not change."""
    import subprocess
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    first = visible.split(",")[0].strip() if visible is not None else None
    if first == "" or (first is not None and first.startswith("-")):
        return None  # no GPU visible to CUDA
    try:
        done = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,compute_cap", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=10)
        rows = [[cell.strip() for cell in line.split(",")] for line in done.stdout.strip().splitlines()]
        gpus = [(index, uuid, f"{name} sm_{cap.replace('.', '')}") for index, uuid, name, cap in rows]
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    if done.returncode != 0 or not gpus:
        return None
    if first is not None and first.startswith("GPU-"):
        named = [gpu for _, uuid, gpu in gpus if uuid == first]
    elif first is not None and first.isdigit() and os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID":
        named = [gpu for index, _, gpu in gpus if index == first]
    else:
        named = sorted({gpu for _, _, gpu in gpus})
    return named[0] if len(named) == 1 else None


def environment(compile_dir, keys=()):
    """What a record must match besides the versions: the inductor's cache directory, the
    cache ``keys`` the compiled blocks' graph was looked up under
    (``CompiledBlocks.cache_keys``), the graph's files in the cache (``graph_entries``:
    those of the keys only) and the GPU (``device``)."""
    directory = inductor_dir(compile_dir)
    keys = sorted({key for key in keys if isinstance(key, str) and key})
    return {"inductor": str(directory), "keys": keys, "entries": graph_entries(directory, keys), "device": device()}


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
    for field in ("entries", "keys"):
        value = record.get(field)
        if value is not None and not (isinstance(value, list) and all(isinstance(e, str) for e in value)):
            return None
    return record


_held = threading.RLock()  # the record's lock within this process (record_lock)
_depth = {}  # compile directory -> how many times this process's holder entered it


@contextlib.contextmanager
def record_lock(compile_dir, timeout=models.LOCK_TIMEOUT):
    """One writer of ``graphs.json`` at a time: a lock file beside it (``models.file_lock``,
    as ``.zic-models.json`` has) for other processes, and a lock for the other threads of
    this one; the thread that holds it enters it again (the compile's own image records
    its graph inside the compile). TimeoutError (an OSError) after ``timeout`` seconds.
    The server's lock on the GPU is its process's alone: a ``models compile`` on the
    command line and an image of the server wrote the record at once (0.2.0's external
    review 5)."""
    directory = Path(compile_dir)
    key = os.path.normcase(os.path.abspath(str(directory)))
    if not _held.acquire(timeout=timeout):
        raise TimeoutError(f"{directory / GRAPHS}: held by another thread for {timeout} s")
    try:
        if _depth.get(key):
            _depth[key] += 1
            try:
                yield
            finally:
                _depth[key] -= 1
        else:
            directory.mkdir(parents=True, exist_ok=True)
            with models.file_lock(directory / LOCK, timeout=timeout):
                _depth[key] = 1
                try:
                    yield
                finally:
                    _depth.pop(key, None)
    finally:
        _held.release()


def load(compile_dir):
    """``(record, why)``: ``graphs.json`` read once, and trusted only on positive evidence
    that the inductor's cache serves its graph to this process. ``record`` is the dict
    when every check passes (``why`` None), None otherwise (``why`` says which failed: a
    missing, unreadable or malformed record among them). Every reader of the record takes
    it from here, and checks what else it needs (the call, the mark) in that same dict:
    the planner's price (``cached_graphs``), the warm-up (``recorded_call``), the Models
    panel and the command line (``state_reason``), the compile's mark (``mark``) and an
    image's update (``Engine._record_compiled``). Read twice, the call of one record was
    taken with the other's provenance (0.2.0's external review 6).

    The evidence: this PyTorch and Triton (the inductor keys its cache on them), this
    build's graph listed, the cache directory the one recorded, the graph's own cache keys
    named with files of those keys and no other (``_attributed``), still on the disk, for
    this GPU (``device``: a process that cannot tell which GPU it has trusts no record)."""
    from . import budget
    if not (Path(compile_dir) / GRAPHS).is_file():
        return None, "not compiled yet"
    record = read_record(compile_dir)
    if record is None:
        return None, "the record is unreadable or malformed"
    if (record.get("torch"), record.get("triton")) != versions():
        return None, "PyTorch or Triton changed since the compile"
    # Only this version's graph: the token counts 0.2.0 compiled before its prompt fix
    # (integers) were other graphs, which the dynamic one does not find in the cache.
    if budget.COMPILED_GRAPH not in record["graphs"]:
        return None, "the record lists no graph of this build"
    if record.get("inductor") is None or record.get("entries") is None or record.get("keys") is None:
        return None, "the record does not name the compiled graph's files in the inductor's cache (an earlier build)"
    directory = inductor_dir(compile_dir)
    if not _same_path(record["inductor"], directory):
        return None, "the inductor's cache directory changed since the compile"
    if any(not (directory / entry).is_file() for entry in record["entries"]):
        return None, "the inductor's cache was cleared since the compile"
    if not record["entries"]:  # nothing on the disk serves a graph: the next process compiles it
        return None, "the inductor's cache held no compiled graph when the record was written"
    if not _attributed(record["entries"], record["keys"]):
        return None, "the record names cache files that are not its graph's own"
    now = device()
    if now is None:
        return None, "this process cannot tell which GPU it compiles for"
    if record.get("device") != now:
        return None, "the GPU changed since the compile"
    return record, None


def cached_graphs(compile_dir):
    """The graphs ``graphs.json`` lists that the inductor's cache serves here (``load``):
    this build's graph, or an empty set (the planner prices it cold)."""
    from . import budget
    return {budget.COMPILED_GRAPH} if load(compile_dir)[0] is not None else set()


def _call_of(record):
    call = record.get("call") if record is not None else None
    return call if isinstance(call, dict) and isinstance(call.get("inputs"), list) else None


def recorded_call(compile_dir):
    """The compiled call ``graphs.json`` records (``CompiledBlocks.spec``: what the blocks'
    first call was given), from a record ``load`` trusts; None otherwise. The server's
    warm-up builds its inputs from it."""
    return _call_of(load(compile_dir)[0])


def validated(record):
    """Whether ``record`` says the compile's check passed (``run``: every size's token
    counts served by the one graph)."""
    return isinstance(record, dict) and isinstance(record.get("validated"), dict)


def _attributed(entries, keys):
    """Whether every one of ``entries`` is a file of one of the cache ``keys`` (the graph's
    own), and there is at least one of each."""
    prefixes = _prefixes(keys)
    return bool(entries) and bool(prefixes) and all(entry.startswith(prefixes) for entry in entries)


def _graph_in_cache(entries, record):
    """Whether ``entries`` (the mark's: the graph's files in the inductor's cache) name at
    least one file, all of them among the record's entries (``load`` found those on the
    disk)."""
    return (isinstance(entries, list) and bool(entries) and all(isinstance(e, str) for e in entries)
            and set(entries) <= set(record.get("entries") or ()))


def state_reason(compile_dir):
    """``(state, reason)``: ``compiled`` when the install-time compile ran to its end for
    the graph the cache serves here (``load``), with the call the warm-up needs;
    ``missing`` without a record; ``stale`` otherwise (the Models panel offers Compile
    now): another PyTorch, Triton, GPU or cache directory, a record from an earlier build,
    a compile that failed, was stopped or was never checked (a graph an image compiled on
    its own), or a malformed record. ``reason`` says which (None: compiled)."""
    record, why = load(compile_dir)
    if why == "not compiled yet":
        return "missing", why
    if why is None and _call_of(record) is None:
        why = "the record has no call for the warm-up (an earlier build)"
    if why is None and not validated(record):
        why = "the compile's check of every size did not finish"
    if why is None and not _graph_in_cache(record["validated"].get("entries"), record):
        why = "the compile named no file of its graph in the inductor's cache (an earlier build), or it is gone"
    return ("compiled", None) if why is None else ("stale", why)


def state(compile_dir):
    """What the page shows: ``compiled``, ``stale`` or ``missing`` (``state_reason``)."""
    return state_reason(compile_dir)[0]


def _write(compile_dir, record):
    """``graphs.json`` replaced whole by ``record``, through a temporary file of this
    process and thread (``models.write_json``: two writers never share one). The caller
    holds ``record_lock``. Returns whether it was written."""
    try:
        directory = Path(compile_dir)
        directory.mkdir(parents=True, exist_ok=True)
        models.write_json(directory / GRAPHS, record)
        return True
    except OSError:
        return False


def write_record(compile_dir, record, keys=()):
    """``graphs.json`` written whole, with this process's ``environment`` for the graph's
    cache ``keys`` (an image's record: the graph it compiled or loaded here), under
    ``record_lock``. Returns whether it was written."""
    try:
        with record_lock(compile_dir):
            now = environment(Path(compile_dir), keys)
            if now["device"] is None:  # CUDA not initialised here: the GPU recorded stays
                now["device"] = record.get("device")
            return _write(compile_dir, {**record, **now})
    except OSError:
        return False


def set_validated(compile_dir, check=None):
    """With None: the record's mark removed, before a compile runs, so that one stopped or
    failed halfway is not taken for a finished one. Nothing else changes: the record keeps
    the GPU, cache directory and entries it was written with until the new image writes
    its own (they were replaced with this process's, and a graph compiled for another
    directory passed for this one's: 0.2.0's external review 5). With ``check``: ``mark``.
    Returns whether the record was written."""
    if check is not None:
        return mark(compile_dir, check) is None
    try:
        with record_lock(compile_dir):
            record = read_record(compile_dir)
            if record is None:
                return False
            if "validated" not in record:
                return True
            return _write(compile_dir, {k: v for k, v in record.items() if k != "validated"})
    except OSError:
        return False


def mark(compile_dir, check, call=None):
    """The record marked as checked (``check``: what the check covered; its ``entries``,
    the graph's files in the inductor's cache), under ``record_lock``, only while the record
    on the disk is still the compile's: for this PyTorch, Triton, GPU and cache, listing
    the graph and the compile image's ``call``, its entries among the record's. Another
    process may have written it since the image (0.2.0's external review 5). Returns why
    it was not marked (None: marked)."""
    try:
        with record_lock(compile_dir):
            record, why = load(compile_dir)
            if why is None:
                why = ("the record has no call for the warm-up" if _call_of(record) is None
                       else "the record's call is not this compile's (another process wrote it since)"
                       if call is not None and _call_of(record) != call
                       else "the record does not list the graph's files in the inductor's cache"
                       if not _graph_in_cache(check.get("entries"), record) else None)
            if why is not None:
                return why
            if not _write(compile_dir, {**record, "validated": dict(check)}):
                return "graphs.json could not be written"
            return None
    except OSError as error:
        return f"graphs.json could not be locked: {error}"


# The inductor's caches log the key of each graph they look up (INFO): the graph's files
# are ``aotautograd/KEY`` and ``fxgraph/KEY[1:3]/KEY`` in the cache directory.
CACHE_LOGGERS = ("torch._functorch._aot_autograd.autograd_cache", "torch._inductor.codecache")


class _CacheKeys(logging.Filter):
    """Collects the keys of the caches' "hit for key K" and "miss for key K" lines, and
    lets through only what the logger let through before (``level``)."""

    def __init__(self, keys, level):
        super().__init__()
        self.keys, self.level = keys, level

    def filter(self, record):
        try:
            message = record.getMessage()
        except Exception:
            return True
        if "cache" in message and " for key " in message:
            self.keys.append(message.rsplit(" for key ", 1)[1].strip())
        return record.levelno >= self.level


@contextlib.contextmanager
def cache_keys():
    """The cache keys the graphs compiled or loaded meanwhile were looked up under (a
    list, filled as it goes)."""
    keys, restore = [], []
    for name in CACHE_LOGGERS:
        logger = logging.getLogger(name)
        found = _CacheKeys(keys, logger.getEffectiveLevel())
        restore.append((logger, logger.level, found))
        logger.addFilter(found)
        logger.setLevel(min(found.level, logging.INFO))
    try:
        yield keys
    finally:
        for logger, level, found in restore:
            logger.removeFilter(found)
            logger.setLevel(level)


def _prefixes(keys):
    """Where the files of the cache ``keys`` are, in the inductor's cache directory."""
    keys = [key for key in keys if isinstance(key, str) and key]
    return tuple(f"aotautograd/{key}/" for key in keys) + tuple(f"fxgraph/{key[1:3]}/{key}/" for key in keys)


def graph_entries(directory, keys):
    """The graph's files in the inductor's cache ``directory``: those of the cache
    ``keys`` it was looked up under (``cache_keys``), and only those. An empty list when
    there are none: the cache is disabled, the graph was never compiled
    (``TORCH_COMPILE_DISABLE``), or its keys were not logged. The files new in the
    directory since the image started were taken instead then, and a graph of another
    program sharing the directory certified the compile (0.2.0's external review 6)."""
    prefixes = _prefixes(keys)
    if not prefixes:
        return []
    return [entry for entry in cache_entries(directory) if entry.startswith(prefixes)]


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


def run(snapshot, profile, emit, force=False, compile_dir=None):
    """Compile (or load) the graph with one image, then check every count, holding the
    record's lock throughout (``record_lock``). ``compile_dir``: the engine's own by
    default (beside the models). Returns the exit status."""
    import torch
    from .engine import Engine
    started = time.monotonic()
    emit({"phase": "start"})
    engine = Engine(snapshot, profile) if compile_dir is None else Engine(snapshot, profile, compile_dir=compile_dir)
    if engine.convrot is None:
        emit({"error": "ConvRot's transformer is not installed"})
        return 2
    if not engine.triton_ready():
        emit({"error": "Triton is not checked with this PyTorch (Models: Triton)"})
        return 2
    if torch.cuda.is_available():
        torch.cuda.init()  # so that the record's GPU is compared with this one (``device``)
    with contextlib.ExitStack() as held:
        try:
            held.enter_context(record_lock(engine.compile_dir, timeout=BUSY_WAIT))
        except TimeoutError:
            emit({"error": "another z-image-consumer is compiling ConvRot's blocks (graphs.json is locked): "
                           "try again when it is done"})
            return 4
        return _compile(engine, emit, force, started)


def _compile(engine, emit, force, started):
    """``run``'s transaction, under the record's lock."""
    import torch
    from .engine import Request
    sizes = preset_sizes() + list(EXTREMES)
    counts = token_counts(sizes)
    # Done already only when an earlier compile ran to its end for the graph the cache
    # serves here, and recorded the warm-up's call (``state``): a graph compiled by an
    # earlier build has no call, and one an image compiled, or a compile stopped or
    # failed during its check, was never checked.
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
    directory = inductor_dir(engine.compile_dir)
    graphs_before, keys_before = blocks.compiles, len(blocks.cache_keys)
    result = engine.generate(request, progress=lambda event: event.get("phase") in ("load", "encode", "decode")
                             and emit({"phase": event["phase"]}))
    blocks.keep_inputs = False
    image_s = result.seconds["total"]
    # The graph the image compiled, or loaded from the cache: one, with its files in the
    # cache. With torch.compile disabled the image runs eagerly and compiles none; with
    # the cache disabled the graph is compiled again by every process (0.2.0's external
    # review 5: both passed for a finished compile).
    # Its files: those of the keys the blocks' own compile looked the graph up under
    # (``CompiledBlocks.cache_keys``), nothing else in the directory.
    image_graphs = blocks.compiles - graphs_before
    entries = graph_entries(directory, blocks.cache_keys[keys_before:])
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
              "compile_s": round(blocks.seconds, 2), "graphs": image_graphs,
              "check_s": round(time.monotonic() - checked, 1), "counts": len(counts), "check_compiled": compiled,
              "sizes": [f"{w}x{h}" for w, h in sizes], "entries": len(entries)}
    if compiled:
        report["error"] = (f"{compiled} other graph(s) compiled at the sizes' token counts: the planner prices "
                           "one graph only")
    elif image_graphs != 1:
        report.update({"done": False, "error": (
            f"the image compiled {image_graphs} graphs, not one: "
            + ("torch.compile did not run (TORCH_COMPILE_DISABLE?)" if image_graphs == 0
               else "the planner prices one graph only"))})
    elif not entries:
        report.update({"done": False, "error": "the graph left no file of its own in the inductor's cache (the cache "
                                               "disabled?): every process would compile it again"})
    elif recorded_call(engine.compile_dir) is None:
        # The image did not record the graph and its call for this cache (a write that
        # failed, a call that could not be described): not a finished compile.
        report.update({"done": False, "error": "the image recorded no compiled call for the warm-up (graphs.json)"})
    else:
        why = mark(engine.compile_dir, {"counts": len(counts), "sizes": len(sizes), "seconds": report["seconds"],
                                        "entries": entries}, call=blocks.spec or None)
        if why is not None:
            report.update({"done": False, "error": f"the compile's record (graphs.json) was not marked: {why}"})
    emit(report)
    return 0 if report["done"] else 3


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m zimage_consumer.precompile", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--force", action="store_true", help="compile even when the cache lists the graph")
    parser.add_argument("--compile-dir", type=Path,
                        help="the record and the inductor's cache elsewhere than beside the models (checks)")
    args = parser.parse_args(argv)
    return run(args.snapshot, args.profile, lambda event: print(json.dumps(event), flush=True), force=args.force,
               compile_dir=args.compile_dir)


if __name__ == "__main__":
    # Run as ``python -m``, this file is ``__main__``: a second copy of the module beside the
    # ``zimage_consumer.precompile`` the engine imports, with a record lock of its own. The
    # compile's image then waited for the compile's lock and left the record unwritten
    # (found on the VAST): the package's own module runs it.
    from zimage_consumer.precompile import main as package_main
    sys.exit(package_main())
