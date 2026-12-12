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
external review 6). So is a record read by a process whose inductor caches are off, or
whose compiler settings differ from the record's (``caches_off``, ``compile_config``), and
one whose call the warm-up could not make (``call_problem``): 0.2.0's external review 7.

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
    """One place on the disk: links followed. The model manager resolves the models
    directory and the engine does not, so with ``models`` a link the same cache had two
    names, and the compile's record was never trusted."""
    return os.path.normcase(os.path.realpath(str(a))) == os.path.normcase(os.path.realpath(str(b)))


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
    from .downloads import run_helper
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    first = visible.split(",")[0].strip() if visible is not None else None
    if first == "" or (first is not None and first.startswith("-")):
        return None  # no GPU visible to CUDA
    try:
        # As every process the model manager starts: a process tree that does not outlive
        # it (downloads.run_helper; a slow query outlived a manager killed meanwhile:
        # 0.2.0's external review 7).
        status, out = run_helper(["nvidia-smi", "--query-gpu=index,uuid,name,compute_cap", "--format=csv,noheader"],
                                 timeout=10)
        rows = [[cell.strip() for cell in line.split(",")] for line in out.strip().splitlines()]
        gpus = [(index, uuid, f"{name} sm_{cap.replace('.', '')}") for index, uuid, name, cap in rows]
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    if status != 0 or not gpus:
        return None
    if first is not None and first.startswith("GPU-"):
        named = [gpu for _, uuid, gpu in gpus if uuid == first]
    elif first is not None and first.isdigit() and os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID":
        named = [gpu for index, _, gpu in gpus if index == first]
    else:
        named = sorted({gpu for _, _, gpu in gpus})
    return named[0] if len(named) == 1 else None


# The compiler's settings that PyTorch reads from the environment (inductor, dynamo,
# torch.compile): they enter the inductor's cache keys, or decide whether it compiles or
# looks in its caches at all. The cache's directory is compared on its own (``inductor``).
CONFIG_PREFIXES = ("TORCHINDUCTOR_", "TORCHDYNAMO_", "TORCH_COMPILE_")
CONFIG_OWN = ("TORCHINDUCTOR_CACHE_DIR",)


def compile_config():
    """The compiler's settings this process was given in its environment
    (``CONFIG_PREFIXES``), as a record keeps them: a graph compiled under other ones is
    looked up under other keys, or not looked up."""
    return {name: value for name, value in sorted(os.environ.items())
            if name.startswith(CONFIG_PREFIXES) and name not in CONFIG_OWN}


def _env_flag(names, default):
    """A flag of PyTorch's configuration as it reads it from the environment
    (``torch.utils._config_module``): the first of ``names`` set decides, "1" true, "0"
    false, any other value by its truth as a string (so "false" is true)."""
    for name in names:
        value = os.environ.get(name)
        if value is not None:
            return value != "0" and bool(value)
    return default


def caches_off():
    """Why the inductor's caches cannot serve a compiled graph to this process, or None
    when they can: torch.compile disabled, every cache disabled, or the FX graph or the
    AOTAutograd cache off. As PyTorch reads its settings from the environment, and as it
    holds them now once its configuration is loaded here (a program may set them)."""
    # Each reason names every variable that sets it, as PyTorch reads them: the one set
    # is among them (or a program changed the configuration itself).
    disabled = "torch.compile is disabled (TORCH_COMPILE_DISABLE)"
    no_caches = ("the inductor's caches are disabled (TORCHINDUCTOR_FORCE_DISABLE_CACHES or "
                 "TORCH_COMPILE_FORCE_DISABLE_CACHES)")
    no_fx = "the FX graph cache is off (TORCHINDUCTOR_FX_GRAPH_CACHE or TORCHINDUCTOR_FX_GRAPH_CACHE_DEFAULT)"
    no_autograd = "the AOTAutograd cache is off (TORCHINDUCTOR_AUTOGRAD_CACHE)"
    flags = {disabled: os.environ.get("TORCH_COMPILE_DISABLE", "0") == "1",
             no_caches: _env_flag(("TORCHINDUCTOR_FORCE_DISABLE_CACHES", "TORCH_COMPILE_FORCE_DISABLE_CACHES"), False),
             no_fx: not _env_flag(("TORCHINDUCTOR_FX_GRAPH_CACHE", "TORCHINDUCTOR_FX_GRAPH_CACHE_DEFAULT"), True),
             no_autograd: not _env_flag(("TORCHINDUCTOR_AUTOGRAD_CACHE",), True)}
    loaded = {"torch._dynamo.config": ("disable", disabled, True),
              "torch.compiler.config": ("force_disable_caches", no_caches, True),
              "torch._inductor.config": ("fx_graph_cache", no_fx, False),
              "torch._functorch.config": ("enable_autograd_cache", no_autograd, False)}
    for module, (name, why, off_when) in loaded.items():
        config = sys.modules.get(module)
        if config is None:
            continue
        try:
            flags[why] = flags[why] or bool(getattr(config, name)) == off_when
        except Exception:  # a configuration that cannot be read: not evidence that they serve
            flags[why] = True
    return next((why for why, off in flags.items() if off), None)


def environment(compile_dir, keys=()):
    """What a record must match besides the versions: the inductor's cache directory, the
    cache ``keys`` the compiled blocks' graph was looked up under
    (``CompiledBlocks.cache_keys``), the graph's files in the cache (``graph_entries``:
    those of the keys only), the GPU (``device``) and the compiler's settings
    (``compile_config``)."""
    directory = inductor_dir(compile_dir)
    keys = sorted({key for key in keys if isinstance(key, str) and key})
    return {"inductor": str(directory), "keys": keys, "entries": graph_entries(directory, keys), "device": device(),
            "config": compile_config()}


def read_record(compile_dir):
    """``graphs.json`` as a dict whose fields have their types; None when it is missing,
    unreadable or malformed (an array, ``graphs`` not a list, ...): such a record is
    stale, never an error (the Models panel reads it at every poll)."""
    try:  # again while Windows refuses it to a reader during a writer's replace
        record = json.loads(models._retry_sharing(lambda: (Path(compile_dir) / GRAPHS).read_text(encoding="utf-8")))
    except (OSError, ValueError, RecursionError):  # RecursionError: JSON nested too deep to parse
        return None
    if not isinstance(record, dict):
        return None
    if not isinstance(record.get("graphs"), list):
        return None
    for field in ("entries", "keys"):
        value = record.get(field)
        if value is not None and not (isinstance(value, list) and all(isinstance(e, str) for e in value)):
            return None
    config = record.get("config")
    if config is not None and not (isinstance(config, dict)
                                   and all(isinstance(k, str) and isinstance(v, str) for k, v in config.items())):
        return None
    return record


# The call the warm-up makes (``CompiledBlocks.warm``): the one the engine's blocks make
# (``Engine.compiled_blocks``: W8A8, one dynamic graph, ``budget.COMPILED_GRAPH``), with
# the block function's inputs: the activations (x, the attention mask, the rotary
# frequencies, the modulation's input), then the block's tensors (``CompiledBlocks.tensors``:
# the 6 norms, the modulation's weight and bias, each of the 7 Linears' weight and scale,
# the outliers' index and weights).
CALL_MODE, CALL_DYNAMIC = "w8a8", True
CALL_INPUTS = 4 + 6 + 2 + 2 * 7 + 2
# The inputs that are never None in a modulated block's call: x, the frequencies, the
# modulation's input, the norms, the modulation's weight and bias, the Linears' weights
# (the outliers' pair is None without outliers, the mask without padding).
CALL_REQUIRED = (0, 2, 3, *range(4, 12), *range(12, 26, 2))
# Each Linear's (weight, scale): an int8 weight (W8A8) or a float32 one (simulated) with
# its scale, or a bf16 weight (a Linear the policy left in bf16) without one
# (``compiled._linear``); any other pair fails in the warm-up's call.
CALL_LINEARS = tuple(range(12, 26, 2))
CALL_OUTLIERS = (26, 27)
CALL_TOKENS = (32, 32768)  # compiled.MIN_ROWS, MAX_TOKENS: the token range the graph is marked for
CALL_DTYPES = {"bfloat16", "float16", "float32", "float64", "int8", "uint8", "int16", "int32", "int64", "bool",
               "float8_e4m3fn", "float8_e5m2"}


def _number(value, integer=False):
    kinds = int if integer else (int, float)
    return isinstance(value, kinds) and not isinstance(value, bool)


def _tensor_spec(spec):
    """Whether ``spec`` is a tensor as ``compiled.describe_input`` describes one of an
    image's call, which ``compiled.make_input`` can build: sizes and strides not negative,
    a dtype, on the GPU, not requiring a gradient (inference)."""
    if not isinstance(spec, dict):
        return False
    shape, stride = spec.get("shape"), spec.get("stride")
    return (isinstance(shape, list) and all(_number(n, True) and n >= 0 for n in shape)
            and isinstance(stride, list) and len(stride) == len(shape)
            and all(_number(n, True) and n >= 0 for n in stride)
            and spec.get("dtype") in CALL_DTYPES and spec.get("device") == "cuda"
            and all(isinstance(spec.get(flag), bool) for flag in ("parameter", "requires_grad", "inference"))
            and spec["requires_grad"] is False)


def call_problem(call):
    """Why ``call`` is not a call the warm-up can make (None: it is): the engine's blocks'
    mode and token handling, the block's constants, and the block function's inputs: each
    a tensor the warm-up can build or None where a modulated block's call may have None,
    x and the frequencies with the same token count, in the graph's range. Checked by
    ``load``, once for every reader: a record whose call the warm-up refused showed
    Compiled (0.2.0's external review 7).

    Total over JSON values: any error while checking (a dtype of ``[]``, which no set
    holds) is the record's, a call not trusted, never an error of its reader (0.2.0's
    external review 8: the reader raised TypeError). What it checks is the layout, not
    the block's contract: a hand-edited call with other constants (31 heads) is trusted."""
    try:
        return _call_problem(call)
    except Exception as error:
        return f"the record is malformed ({type(error).__name__} while it was checked)"


def _call_problem(call):
    if not isinstance(call, dict):
        return "it is not an object"
    if call.get("mode") != CALL_MODE or call.get("dynamic") is not CALL_DYNAMIC:
        return f"it is not the engine's ({CALL_MODE}, one dynamic graph)"
    if not (_number(call.get("heads"), True) and call["heads"] > 0
            and _number(call.get("eps")) and _number(call.get("qk_eps"))):
        return "the block's constants are missing"
    inputs = call.get("inputs")
    if not isinstance(inputs, list) or len(inputs) != CALL_INPUTS:
        return f"it does not have the block function's {CALL_INPUTS} inputs"
    if not all(spec is None or _tensor_spec(spec) for spec in inputs):
        return "an input is not a tensor the warm-up can build"
    if any(inputs[i] is None for i in CALL_REQUIRED):
        return "an input a modulated block always has is missing"
    for i in CALL_LINEARS:
        scaled = inputs[i]["dtype"] in ("int8", "float32")
        if inputs[i + 1] is not None and not scaled or inputs[i + 1] is None and inputs[i]["dtype"] != "bfloat16":
            return "a Linear's weight and scale do not go together"
    if (inputs[CALL_OUTLIERS[0]] is None) != (inputs[CALL_OUTLIERS[1]] is None):
        return "the outliers' index and weights do not come together"
    x, freqs = inputs[0], inputs[2]
    if len(x["shape"]) != 3 or len(freqs["shape"]) < 2 or freqs["shape"][1] != x["shape"][1]:
        return "x and the frequencies do not have one token count"
    if not CALL_TOKENS[0] <= x["shape"][1] <= CALL_TOKENS[1]:
        return f"its token count is outside the graph's range ({CALL_TOKENS[0]} to {CALL_TOKENS[1]})"
    return None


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
    build's graph listed, the inductor's caches on in this process (``caches_off``) with
    the compiler's settings the record was written under (``compile_config``: other ones
    look the graph up under other keys), the cache directory the one recorded, the graph's
    own cache keys named with files of those keys and no other (``_attributed``), still on
    the disk, for this GPU (``device``: a process that cannot tell which GPU it has trusts
    no record), and a call the warm-up can make, when the record has one
    (``call_problem``). With the caches disabled, a finished compile still answered
    "already" (0.2.0's external review 7)."""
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
    if record.get("config") is None:
        return None, "the record does not name the compiler's settings (an earlier build)"
    off = caches_off()
    if off is not None:
        return None, f"{off} in this process"
    now = compile_config()
    if record["config"] != now:
        changed = sorted(name for name in {*record["config"], *now} if record["config"].get(name) != now.get(name))
        return None, f"the compiler's settings changed since the compile ({', '.join(changed)})"
    if record.get("call") is not None:  # without one: the graph served, no warm-up (state_reason)
        problem = call_problem(record["call"])
        if problem is not None:
            return None, f"the record's call for the warm-up is malformed: {problem}"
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
    """The call of a record ``load`` trusts (it checked it: ``call_problem``); None
    without one."""
    return record.get("call") if record is not None else None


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
    ``record_lock``. Returns whether it was written. Not by a process whose inductor
    caches are off (``caches_off``): what it would write serves no process, and it replaced
    a record that served the others (0.2.0's external review 7)."""
    if caches_off() is not None:
        return False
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
    """Collects the keys of the caches' "hit for key K" and "miss for key K" lines logged
    by the thread ``thread`` (a filter runs in the thread that logs), and lets through only
    what the logger let through before (``level``)."""

    def __init__(self, keys, level, thread):
        super().__init__()
        self.keys, self.level, self.thread = keys, level, thread

    def filter(self, record):
        if threading.get_ident() == self.thread:
            try:
                message = record.getMessage()
            except Exception:
                return True
            if "cache" in message and " for key " in message:
                self.keys.append(message.rsplit(" for key ", 1)[1].strip())
        return record.levelno >= self.level


@contextlib.contextmanager
def cache_keys():
    """The cache keys the graphs compiled or loaded meanwhile by this thread were looked up
    under (a list, filled as it goes). The loggers are the process's: a lookup by another
    thread of the process (a program compiling other code beside the engine) was taken for
    this compile's, and could certify a graph that is not its own (0.2.0's external review
    7). Inductor looks its caches up in the thread that compiles; were it ever to log a key
    from another one, the compile would name no file and fail, not certify another's."""
    keys, restore = [], []
    thread = threading.get_ident()
    for name in CACHE_LOGGERS:
        logger = logging.getLogger(name)
        found = _CacheKeys(keys, logger.getEffectiveLevel(), thread)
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
    # A process whose inductor caches are off leaves nothing on the disk for the others:
    # refused before the record is touched, saying why (it compiled a whole image, then
    # said its call was not recorded: 0.2.0's external review 7).
    off = caches_off()
    if off is not None:
        emit({"done": False, "error": f"{off} in this process: the compiled graph would not be kept for the next "
                                      "one (unset that and compile again)"})
        return 3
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
