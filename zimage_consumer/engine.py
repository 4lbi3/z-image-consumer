"""Images on demand from a long-lived process: the planner chooses, the runtime runs.

The command line (``python -m zimage_consumer generate``) and the local web UI
(``python -m zimage_consumer serve``) both go through ``Engine``. For each request
it does what ``tools/capture.py`` does for each corpus item, without recording
tensors:

1. ``budget.plan`` chooses the configuration for the VRAM and RAM budgets (and,
   in the performance mode, the profile: FP8 weights, tiled decode; in both modes,
   the bf16 weights or their compressed copy when it is there, exact either way);
2. the runtime is built, or rebuilt when the profile needs other weights, and
   given the plan's RAM cache and VRAM budget;
3. the unmodified diffusers ``ZImagePipeline`` runs on it with the original's
   settings (bf16, 8 steps, guidance 0, a CUDA generator seeded per image).

Several images of the same size and budgets can run as a group
(``generate_group``, docs/multi-image.md): each streamed weight block is read once
per step for all of them, and every image is still the one it would be alone.

In the exact mode the image is bit for bit the original pipeline's on the same
GPU, whatever the budgets. ``Result.pixels_sha256`` is the SHA-256 of the RGB
bytes, the ``image.rgb8`` signature of ``tools/capture.py``: it can be compared
with any recorded run, whatever metadata the PNG carries.
"""

from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time

import numpy as np
import torch

from . import USER_INDUCTOR_CACHE as _USER_INDUCTOR_CACHE, budget, img2img, models
from .precompile import versions

STEPS = 8  # see tools/capture.py: the eight sigmas of the original schedule
GUIDANCE = 0.0
SIZE_MULTIPLE = 16  # the pipeline's VAE scale factor times the patch size
MIN_SIDE, MAX_SIDE = 256, 2048
PNG_KEY = "z-image-consumer"
# The inductor's cache directory the user chose, if any. PyTorch writes its default into
# the variable the first time it is asked (even by ``has_triton``), so it is read when the
# package is first imported (``zimage_consumer.USER_INDUCTOR_CACHE``), before anything
# compiles: otherwise the engine puts it beside the models.
USER_INDUCTOR_CACHE = _USER_INDUCTOR_CACHE
BF16 = {"dit": "bf16", "text": "bf16"}


class Cancelled(Exception):
    """The image was stopped between two denoising steps."""


def decoder_failure(error):
    """What a failure of the compressed weights' decoder check (``compress.kernel``) is,
    from the error and the errors it came from (``__cause__``, ``__context__``):
    "memory" when one of them is the GPU out of memory (``torch.OutOfMemoryError``, or the
    driver's "out of memory" as a RuntimeError: PyTorch loads the decoder's module lazily),
    else None when one is a CUDA error (the context is no longer usable: raised, even
    wrapped by ``compress._compile`` in ``CodecUnavailable``), else "decoder" for a
    decoder that does not work here (``compress.CodecUnavailable``), else None (raised)."""
    from .compress import CodecUnavailable
    chain, seen = [], set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        chain.append(error)
        error = error.__cause__ or error.__context__
    if any(isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower() for e in chain):
        return "memory"
    if any(not isinstance(e, CodecUnavailable) and str(e).startswith("CUDA error") for e in chain):
        return None
    return "decoder" if isinstance(chain[0], CodecUnavailable) else None


def error_line(error, limit=300):
    """An error in one line for the page: its type and its first line, with the error it
    wraps when it says only that another was raised (dynamo's ``BackendCompilerFailed``:
    "backend='backend' raised:", the cause on the next line). Found in 0.2.0's re-review's
    GPU check: ConvRot's failure showed as that first line alone, without its cause."""
    def line(e):
        text = str(e).strip()
        return f"{type(e).__name__}: {text.splitlines()[0] if text else ''}".rstrip(": ")

    shown = line(error)
    inner = getattr(error, "inner_exception", None) or error.__cause__
    if isinstance(inner, BaseException) and (str(error).strip().splitlines() or [""])[0].endswith(":"):
        shown = f"{type(error).__name__}: {line(inner)}"
    return shown[:limit]


def generator(seed):
    """The CUDA generator of one image, seeded with its own seed (a group has one per image)."""
    return torch.Generator("cuda").manual_seed(seed)


@dataclass
class Request:
    prompt: str
    width: int = 1024
    height: int = 1024
    seed: int = 42
    vram_gib: float = 5.5
    ram_gib: float = 9.0
    mode: str = "exact"
    # Image to image (docs/img2img.md): a PIL image of width x height (``img2img.prepare``);
    # without one the strength is not used.
    image: object = field(default=None, repr=False)
    strength: float = img2img.STRENGTH
    # The SHA-256 of the input image's pixels, taken by ``check``. With it and no ``image``,
    # an image to image request whose pixels are not here: one to plan ("" before they were
    # ever made), or one that has run (``released``).
    image_sha256: str = None

    @property
    def from_image(self):
        return self.image is not None or self.image_sha256 is not None

    @property
    def steps(self):
        """The denoising steps that run."""
        return img2img.steps_of(self.strength, STEPS) if self.from_image else STEPS

    def image_key(self):
        """What the VAE encoder's output depends on: the input image's pixels and size."""
        return (self._digest(), self.width, self.height) if self.from_image else None

    def _digest(self):
        return pixels_sha256(self.image) if self.image_sha256 is None else self.image_sha256

    def released(self):
        """This request as it is now, without the input image's pixels: what a result and a
        finished job keep."""
        return replace(self, image=None)

    def public(self):
        """The request as data: of the input image, the SHA-256 of its pixels."""
        data = {name: getattr(self, name) for name in self.__dataclass_fields__
                if name not in ("image", "strength", "image_sha256")}
        if self.from_image:
            data.update(strength=self.strength, image_sha256=self._digest())
        return data

    def check(self):
        """The request as the pipeline accepts it; raises ValueError otherwise."""
        if not isinstance(self.prompt, str):
            raise ValueError("the prompt must be text")
        if not self.prompt.strip():
            raise ValueError("the prompt is empty")
        for name in ("width", "height"):
            value = getattr(self, name)
            if not MIN_SIDE <= value <= MAX_SIDE or value % SIZE_MULTIPLE:
                raise ValueError(f"{name} must be a multiple of {SIZE_MULTIPLE} from {MIN_SIDE} to {MAX_SIDE}, "
                                 f"not {value}")
        if not isinstance(self.mode, str) or self.mode not in ("exact", "performance"):
            raise ValueError(f"mode must be exact or performance, not {self.mode}")
        if not 0 <= self.seed < 2**63:
            raise ValueError("the seed must be from 0 to 2^63 - 1")
        for name in ("vram_gib", "ram_gib"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
                    or value <= 0:
                raise ValueError(f"{name} must be a positive number, not {value!r}")
        if isinstance(self.strength, bool) or not isinstance(self.strength, (int, float)) \
                or not 0 < self.strength <= 1:
            raise ValueError(f"the strength must be above 0 and at most 1, not {self.strength!r}")
        if self.image is not None and (getattr(self.image, "size", None) != (self.width, self.height)
                                       or self.image.mode != "RGB"):
            raise ValueError("the input image must be RGB, of the size of the result")
        if self.from_image and self.steps < 1:
            raise ValueError(f"the strength {self.strength!r} runs no step")
        if self.image is not None:
            self.image_sha256 = pixels_sha256(self.image)
        return self

    @classmethod
    def from_dict(cls, data):
        """From JSON. The seed may be a decimal string: a JSON number above 2^53 is not
        exact in JavaScript, so the page sends it as text. Fractions are refused."""
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        known = {name: data[name] for name in cls.__dataclass_fields__ if name in data and name != "image_sha256"}
        for name in ("width", "height", "seed"):
            if name in known:
                value = known[name]
                if isinstance(value, bool) or isinstance(value, float) and not value.is_integer():
                    raise ValueError(f"{name} must be a whole number, not {value!r}")
                if isinstance(value, str) and not value.strip().isdigit():
                    raise ValueError(f"{name} must be a whole number, not {value!r}")
                known[name] = int(value.strip() if isinstance(value, str) else value)
        for name in ("vram_gib", "ram_gib"):
            if name in known:
                if isinstance(known[name], bool):
                    raise ValueError(f"{name} must be a number, not {known[name]!r}")
                known[name] = float(known[name])
        return cls(**known).check()


@dataclass
class Result:
    request: Request
    image: object  # PIL.Image
    plan: dict
    seconds: dict  # measured: load (runtime built or rebuilt), encode, denoise, decode, total
    pixels_sha256: str
    exact: bool
    memory: dict = field(default_factory=dict)
    created: str = ""

    def metadata(self):
        return {"request": self.request.public(), "profile": self.plan["profile"], "exact": self.exact,
                "pixels_sha256": self.pixels_sha256, "seconds": self.seconds,
                "predicted_seconds": self.plan["seconds"]["total"], "memory": self.memory,
                "steps": self.request.steps, "guidance_scale": GUIDANCE, "created": self.created}

    def save(self, directory):
        """Save the PNG with the request and the result in a text chunk; returns its path."""
        from PIL.PngImagePlugin import PngInfo
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        stamp = self.created.replace("-", "").replace(":", "").replace("T", "-")[:15]
        path = directory / f"{stamp}-{self.request.seed}.png"
        suffix = 1
        while path.exists():
            suffix += 1
            path = directory / f"{stamp}-{self.request.seed}-{suffix}.png"
        info = PngInfo()
        info.add_text(PNG_KEY, json.dumps(self.metadata()))
        info.add_text("parameters", self.request.prompt)
        # Written whole under another name, then renamed: a full disk leaves no partial PNG.
        partial = path.with_name(f".{path.name}.part")
        try:
            self.image.save(partial, format="PNG", pnginfo=info)
            os.replace(partial, path)
        finally:
            partial.unlink(missing_ok=True)
        return path


def read_metadata(path):
    """The metadata ``Result.save`` wrote in a PNG, or None."""
    from PIL import Image
    with Image.open(path) as image:
        text = image.text.get(PNG_KEY) if hasattr(image, "text") else None
    return json.loads(text) if text else None


def pixels_sha256(image):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(image)).tobytes()).hexdigest()


def device_used_bytes(uuid):
    """Device memory in use, every process included, as the driver counts it (nvidia-smi);
    None when it cannot be read."""
    import subprocess
    try:
        done = subprocess.run(["nvidia-smi", "--id", uuid, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=10)
        return int(done.stdout.strip().splitlines()[0]) * 2**20 if done.returncode == 0 else None
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


class DeviceView:
    """What other programs hold on the GPU, where CUDA cannot tell.

    On Linux ``cudaMemGetInfo`` counts every process, and ``Engine`` subtracts this
    process's part. On Windows (WDDM) it does not: it always shows the same ~1 GiB in use
    with or without other programs (measured on the laptop: another process holding 1 GiB
    left it unchanged), while the driver's own count (nvidia-smi) has them. So on Windows
    the device's count is read before and after this process creates its CUDA context;
    the difference is this process's base, and later the others are what is in use less
    that base and PyTorch's reservation. Kernels loaded later count as others: the
    estimate errs on the side of a smaller budget. Both counts must be of the same GPU:
    when the device read before the context is not the one CUDA opened (another order of
    the devices), the base is taken as 0, so this process's own context counts as others,
    on the same safe side, rather than another GPU's memory as this process's."""

    def __init__(self, windows=None):
        import sys
        self.windows = sys.platform == "win32" if windows is None else windows
        self.uuid = None
        self.base = None
        if not self.windows:
            return
        from .provenance import gpu_uuid
        before_uuid = _uuid_before_cuda()
        before = device_used_bytes(before_uuid)
        torch.cuda.init()
        torch.cuda.mem_get_info()  # the context exists from here
        self.uuid = gpu_uuid()
        after = device_used_bytes(self.uuid) if self.uuid else None
        if after is None:
            return
        if before is not None and before_uuid == self.uuid:
            self.base = max(0, after - before - torch.cuda.memory_reserved())
        else:
            self.base = 0

    def others_bytes(self):
        """Bytes other programs hold now; None where CUDA's own count is right (Linux)."""
        if not self.windows or self.base is None:
            return None
        used = device_used_bytes(self.uuid)
        if used is None:
            return None
        return max(0, used - torch.cuda.memory_reserved() - self.base)


def _uuid_before_cuda():
    """The UUID of the device CUDA will call 0, without creating a context: the first one
    nvidia-smi lists in PCI bus order, as ``CUDA_DEVICE_ORDER=PCI_BUS_ID`` would number them,
    or the one ``CUDA_VISIBLE_DEVICES`` names first."""
    import subprocess
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    if visible.startswith("GPU-"):
        return visible
    try:
        done = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=10)
        rows = [line.split(", ") for line in done.stdout.strip().splitlines()]
        index = int(visible) if visible.isdigit() else 0
        return next(uuid for i, uuid in rows if int(i) == index)
    except (OSError, ValueError, StopIteration, subprocess.SubprocessError):
        return "0"


class Engine:
    """One runtime, one image at a time; plans may be asked for from any thread."""

    lossless = None  # the compressed weights' inventory (budget.lossless_inventory), when offered
    lossless_pending = None  # installed, their decoder not checked here yet (prepare_decoders)
    lossless_refused = None  # why the compressed weights cannot be used here
    _codec_ok = False  # their GPU decoder compiled and checked in this process
    allowed = None  # {"dit": kinds, "text": kinds} installed (refresh_weights); None: not gated
    convrot = None  # the ConvRot inventory, when installed (refresh_weights)
    blocks = None  # compiled.CompiledBlocks of the process (compiled_blocks)
    compiled_keys = frozenset()  # budget.compile_keys compiled in this process
    triton_restart = False  # Triton checked, but this process started without it
    convrot_error = None  # ConvRot's compile failed in this process: not offered again
    warm_state = {"state": "off"}  # warm_compiled's: off, warming, warm or failed
    start_rss = None  # bytes: the process with its CUDA context and no runtime (_baseline_rss)
    credit = 0  # bytes above the start that runtimes brought and the calibration counts (held_extra)
    built = None  # the runtime's build: the RSS and the credit before it, its growth (_grow)

    def __init__(self, snapshot, machine, fp8_dir=None, prompt_cache_entries=16, prompt_cache_dir=None,
                 io="direct", lossless_dir=None, lossless=True, convrot_dir=None, compile_dir=None):
        from transformers import Qwen2Tokenizer
        from .runtime import enable_expandable_segments
        enable_expandable_segments()  # as ConsumerRuntime does, before anything touches the GPU
        self.snapshot = Path(snapshot)
        self.machine_path = Path(machine)
        self.machine = budget.Machine.load(self.machine_path)
        self.fp8_dir = Path(fp8_dir) if fp8_dir else Path(str(self.snapshot) + "-fp8")
        # Compressed weights (tools/convert_lossless.py): offered when complete and when
        # the GPU decoder compiles (checked before any image: prepare_decoders).
        self.lossless_dir = Path(lossless_dir) if lossless_dir else Path(str(self.snapshot) + "-lossless")
        self.lossless_wanted = lossless
        # ConvRot's int8 transformer (docs/convrot.md, tools/import_comfy_int8.py), run by
        # compiled blocks: offered in the performance mode once Triton is checked.
        self.convrot_dir = Path(convrot_dir) if convrot_dir else Path(str(self.snapshot) + "-convrot")
        self.convrot = None
        self.blocks = None  # compiled.CompiledBlocks: one for the process, so a graph compiles once
        self.compiled_keys = set()
        # The inductor's cache on disk, beside the models: a graph compiled by an earlier
        # process loads from it in seconds (``compiled_cached``, priced compile_cached_s).
        self.compile_dir = Path(compile_dir) if compile_dir else self.snapshot.parent / ".zic-compile"
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = USER_INDUCTOR_CACHE or str(self.compile_dir / "inductor")
        self.refresh_weights()
        self.tokenizer = Qwen2Tokenizer.from_pretrained(self.snapshot / "tokenizer")
        self.prompt_cache = (prompt_cache_entries, prompt_cache_dir)
        self.io = io
        self.runtime = None
        self.loaded = None  # {"dit": ..., "text": ...} of the runtime's weights
        self.cached_now = set()  # the runtime's RAM cache after the last image
        self.encoded = OrderedDict()  # prompts in the runtime's prompt cache, most recent last
        self.lock = threading.Lock()  # held while an image runs
        self.busy = False
        self.device_view = DeviceView()  # before anything else touches the GPU
        self.start_rss = self._baseline_rss(cuda=True)
        self.prepare_decoders()  # nothing else runs on the GPU yet

    # ---- weights --------------------------------------------------------------------

    def reload_machine(self):
        """Read the machine profile again (a measure from the page writes a new one)."""
        if self.machine_path.is_file():
            self.machine = budget.Machine.load(self.machine_path)
            if getattr(self, "start_rss", None) is not None:  # the credit stays within the new profile's runtime
                self.credit = min(self.credit, self._credit_cap())

    def refresh_weights(self):
        """Read which weights are installed (docs/models.md): at start, and after a
        download. The planner chooses only among these (``allowed``). The bf16 weights
        are no longer assumed: without them, ``inventory`` is built from installed
        weights of another kind, for the VAE and the model's shape; None when a
        transformer or a text encoder is missing altogether."""
        found = models.planner_weights(self.snapshot, self.fp8_dir, self.lossless_dir, lossless=self.lossless_wanted,
                                       convrot_dir=self.convrot_dir)
        inventory, fp8, lossless, convrot = budget.installed_inventories(self.snapshot, found)
        pending = None
        if lossless is not None and not getattr(self, "_codec_ok", False):
            # Offered once their decoder is checked here, on the GPU: prepare_decoders, by
            # the GPU's owner (0.2.0's external review 7: installed while the server ran,
            # the next page's plan compiled and checked it beside an image).
            lossless, pending = None, lossless
        # Swapped together: plans may be asked for from other threads.
        self.inventory, self.fp8, self.lossless, self.convrot = inventory, fp8, lossless, convrot
        self.lossless_pending = pending
        if pending is not None:  # checked again (prepare_decoders): an earlier refusal no longer stands
            self.lossless_refused = None
        triton = self.triton_ready() and self.convrot_error is None
        # Compressed weights are allowed only while offered: a DF11-only install whose decoder
        # is pending or refused has no exact transformer (``missing`` says why).
        self.allowed = {role: {k for k in kinds if k in models.PLANNER_KINDS and (k != "convrot" or triton)
                               and (k != "lossless" or lossless is not None)}
                        for role, kinds in found.allowed().items()}
        self.weights_found = found
        return found

    def triton_ready(self):
        """Triton checked with this PyTorch (docs/models.md: the manager's record says so)
        and usable in this process (``triton_restart`` when only a new one can use it)."""
        from . import triton_setup
        try:
            record = models.Registry(self.snapshot.parent).records().get("triton")
        except Exception:
            return False
        if triton_setup.state(record)["state"] != "available":
            self.triton_restart = False
            return False
        self.triton_restart = not triton_setup.usable_here()
        return not self.triton_restart

    def compiled_cached(self):
        """The graphs the inductor's cache on disk holds for this PyTorch and Triton."""
        from .precompile import cached_graphs
        return cached_graphs(self.compile_dir)

    def _remember_compiled(self, keys):
        """After a ConvRot image: the graphs it compiled, and the compiled call it made
        (``CompiledBlocks.spec``, for the warm-up at start), written to ``graphs.json``
        when either is new, with where the inductor's cache is and the graph's files in it
        (``precompile.environment``). The install-time compile's mark (``validated``) is
        kept only while the record it marked still holds here: an image never marks a
        graph as checked itself.

        The graph's files are those of the cache keys the blocks' own compile looked it up
        under (``CompiledBlocks.cache_keys``), never the whole directory: an image that
        compiled nothing (``TORCH_COMPILE_DISABLE``) beside another program's graphs left a
        disk hit priced (0.2.0's external review 6). Without keys of its own, the record's
        stay while they hold here; otherwise none, and the graph is priced cold.

        Read and written under the record's lock (``precompile.record_lock``), waited for
        ``precompile.RECORD_WAIT`` seconds at most: a compile in another process holds it
        for its whole run and records the graph itself, so the image then leaves the record
        to it (0.2.0's external review 5: the two wrote it at once)."""
        from . import precompile
        keys = set(keys)
        new = keys - self.compiled_keys
        self.compiled_keys |= keys
        call = (self.blocks.spec or None) if self.blocks is not None else None
        cache_keys = list(getattr(self.blocks, "cache_keys", None) or ()) if self.blocks is not None else []
        try:
            with precompile.record_lock(self.compile_dir, timeout=precompile.RECORD_WAIT):
                self._record_compiled(new, call, cache_keys)
        except OSError:  # held by a compile, or not writable: the graph stays this process's
            pass

    def _record_compiled(self, new, call, cache_keys=()):
        """``_remember_compiled``'s read and write of the record, under its lock. The record
        is read once: its graphs, provenance and call are all that one's."""
        from . import precompile
        earlier, _ = precompile.load(self.compile_dir)  # None: nothing of it is trusted
        recorded = precompile._call_of(earlier)
        if not new and (call is None or call == recorded):
            return
        cached = {budget.COMPILED_GRAPH} if earlier is not None else set()
        graphs = cached | self.compiled_keys
        torch_version, triton_version = versions()
        record = {"torch": torch_version, "triton": triton_version, "graphs": sorted(graphs, key=str)}
        if call is not None or recorded is not None:
            record["call"] = call if call is not None else recorded
        if precompile.validated(earlier):  # trusted by load(): this PyTorch, Triton, GPU and cache
            record["validated"] = earlier["validated"]
        if cached and not cache_keys:
            cache_keys = earlier["keys"]  # no lookup of its own: the record's, which hold here
        precompile.write_record(self.compile_dir, record, cache_keys)

    def warm_compiled(self, on_change=None):
        """The warm-up at start (docs/performance.md#the-warm-up-at-start): when ConvRot
        may run and its graph is compiled for this PyTorch and Triton, call the graph once
        with zero inputs laid out as the recorded call's (``graphs.json``), so the first
        image does not load it. Holds the engine's lock: an image asked for meanwhile waits
        for it. Then the planner prices no start for the graph. A failure leaves the first
        image to load the graph, as without the warm-up. ``on_change()`` is called when
        the warm-up starts. Returns ``warm_state``."""
        from .precompile import recorded_call
        allowed = self.allowed["dit"] if self.allowed is not None else {"convrot"}
        if self.convrot is None or "convrot" not in allowed or self.convrot_error is not None:
            self.warm_state = {"state": "off", "reason": "ConvRot is not offered"}
            return self.warm_state
        if budget.COMPILED_GRAPH in self.compiled_keys:
            self.warm_state = {"state": "warm", "reason": "compiled in this process"}
            return self.warm_state
        call = recorded_call(self.compile_dir)
        if call is None:
            self.warm_state = {"state": "off", "reason": "no compiled call recorded for this PyTorch and Triton"}
            return self.warm_state
        with self.lock:
            if budget.COMPILED_GRAPH in self.compiled_keys:  # an image took the lock first
                self.warm_state = {"state": "warm", "reason": "compiled in this process"}
                return self.warm_state
            try:
                self._admit_warm_up(call)
            except budget.Infeasible as refused:  # the first image loads the graph, within its own plan
                self.warm_state = {"state": "off", "reason": refused.reason}
                return self.warm_state
            self.warm_state = {"state": "warming"}
            if on_change is not None:
                on_change()
            started = time.monotonic()
            try:
                graphs = self.compiled_blocks().warm(call)
                self.compiled_keys.add(budget.COMPILED_GRAPH)
                self.warm_state = {"state": "warm", "seconds": round(time.monotonic() - started, 2),
                                   "graphs": graphs}
            except Exception as error:
                self.warm_state = {"state": "failed", "seconds": round(time.monotonic() - started, 2),
                                   "error": error_line(error)}
            finally:
                gc.collect()
                torch.cuda.empty_cache()
        return self.warm_state

    def _admit_warm_up(self, call):
        """The warm-up's admission, checked as ``_build`` checks an image's: against the
        state measured now. The warm-up has no budget of its own (no image asked for it;
        the page keeps the budgets), so it is checked against what the machine has free:
        the recorded call's inputs on the GPU (one block's weights as zeros, and its
        activations), with the activations and the compiled reserve for its tokens, must
        fit in the VRAM the GPU has free for this process, and the RAM the graph's load
        keeps (``budget.WARM_UP_RAM``) with the margin must be available. What it keeps
        afterwards (the graph's RAM) is in the RSS that the next image's plan measures.
        Raises ``budget.Infeasible`` (0.2.0's external review 6: on the VAST it took
        742 MiB of VRAM and kept 410 MiB of RAM, with no check)."""
        import psutil
        try:
            inputs = [spec for spec in call["inputs"] if spec and spec.get("device") == "cuda"]
            tokens = int(call["inputs"][0]["shape"][1])
        except (KeyError, IndexError, TypeError, ValueError):
            raise budget.Infeasible("the recorded call has no input to size the warm-up by", {}) from None
        device = (sum(_storage_bytes(spec) for spec in inputs) + budget.activation_reserve(tokens)
                  + budget.compiled_reserve(tokens, True))
        others, total = self.vram_others_bytes()
        free = total - others - torch.cuda.memory_reserved() - self.machine.context_bytes
        available = psutil.virtual_memory().available
        if device > free:
            raise budget.Infeasible(f"the warm-up needs {device / 2**30:.2f} GiB of VRAM, {max(0, free) / 2**30:.2f} "
                                    f"GiB are free now", {"vram_GiB": device / 2**30})
        if budget.WARM_UP_RAM + budget.RAM_MARGIN > available:
            raise budget.Infeasible(f"the warm-up needs {(budget.WARM_UP_RAM + budget.RAM_MARGIN) / 2**30:.2f} GiB of "
                                    f"RAM, {available / 2**30:.2f} GiB are available now", {"ram_GiB": 0.0})

    def _compile_failed(self, plan, error):
        """A ConvRot image failed in its compiled blocks (torch.compile, or a Triton kernel
        when it first ran): the planner no longer offers ConvRot in this process (the
        performance mode falls back to FP8 or the exact weights). Out of memory is the
        budget's, not ConvRot's. Returns whether it was such a failure."""
        if plan["profile"]["dit"] != "convrot" or isinstance(error, (torch.OutOfMemoryError, Cancelled)):
            return False
        if not (getattr(error, "zic_compiled_block", False)
                or type(error).__module__.startswith(("torch._dynamo", "torch._inductor", "triton"))):
            return False
        self.convrot_error = error_line(error)
        if self.allowed is not None:
            self.allowed = {role: kinds - {"convrot"} for role, kinds in self.allowed.items()}
        return True

    def compiled_blocks(self):
        """The process's ``CompiledBlocks`` for ConvRot (rotation and policy from its marker)."""
        if self.blocks is None:
            from .compiled import CompiledBlocks, policy_from
            marker = json.loads((self.convrot_dir / "transformer" / "CONVERSION_INT8.json").read_text(encoding="utf-8"))
            policy = marker.get("policy") or {}
            self.blocks = CompiledBlocks("w8a8", policy=policy_from(policy), rotate=policy.get("rotate", 0),
                                         outlier_k=policy.get("outliers", 0))
        return self.blocks

    def mode_ready(self, mode):
        """Whether ``mode`` has a transformer and a text encoder installed that it may use."""
        if self.allowed is None:
            return True
        allowed = models.EXACT_KINDS if mode == "exact" else models.PLANNER_KINDS
        return self.inventory is not None and all(self.allowed[role] & set(allowed) for role in ("dit", "text"))

    def _ready_with_lossless(self, mode):
        """Whether ``mode`` lacks only the compressed weights held back for their decoder."""
        found = getattr(self, "weights_found", None)
        if (self.lossless is not None or found is None or self.allowed is None
                or (self.lossless_pending is None and not self.lossless_refused)):
            return False
        kinds = set(models.EXACT_KINDS if mode == "exact" else models.PLANNER_KINDS)
        installed = found.allowed()
        return all((self.allowed[role] | ({"lossless"} & set(installed.get(role, ())))) & kinds
                   for role in ("dit", "text"))

    def missing(self, mode):
        """``budget.Infeasible`` for a mode whose models are not installed: what to download."""
        if mode == "performance" and self.convrot_error is not None and self.convrot is not None:
            # ConvRot is installed but failed in this process, and no other transformer is.
            return budget.Infeasible(
                f"ConvRot failed in this process ({self.convrot_error}), and the performance mode has no other "
                f"transformer: install another transformer in Models (bf16, DF11 or FP8), or restart the server "
                f"to try ConvRot again", {"models": mode})
        if self._ready_with_lossless(mode):
            # DF11 is installed, and held back until its decoder is checked here (prepare_decoders).
            why = self.lossless_refused or "their decoder is checked when the GPU is free (in a moment)"
            return budget.Infeasible(
                f"the {mode} mode's compressed (DF11) weights are not usable yet: {why}; "
                f"the bf16 weights work without it", {"models": mode})
        try:
            need = models.missing_for(mode, models.Registry(self.snapshot.parent))
            what = (f"download {need['download_GB']:g} GB in Models" if need["download_GB"]
                    else "restart the server to use Triton (installed after it started)"
                    if mode == "performance" and self.convrot is not None and self.triton_restart
                    else "install and check Triton in Models" if mode == "performance" and self.convrot is not None
                    else "install its models in Models")
        except Exception:  # a snapshot outside the registry's layout
            need, what = {"pack": mode}, "install its models (docs/models.md)"
        return budget.Infeasible(f"the {mode} mode needs its models: {what}", {"models": mode, **{
            k: need[k] for k in ("download_GB", "disk_GB") if k in need}})

    # ---- planning -------------------------------------------------------------------

    def warm(self):
        """Run the planner once: its first call builds the decode plans' meta model (seconds)."""
        if self.inventory is None:
            return
        try:
            budget.plan(self.inventory, self.machine, 1024, 1024, 6.0, 12.0)
        except budget.Infeasible:
            pass

    def caption_tokens(self, prompt):
        from .runtime import caption_tokens
        return caption_tokens(self.tokenizer, prompt)

    def plan(self, request, replacing=False):
        """The plan for ``request`` from the state measured now (``_admitted``): the one the
        image would run with. Raises ``budget.Infeasible`` when it does not fit.
        ``replacing``: see ``plan_budgets``."""
        return self._admitted([request], replacing=replacing)

    def _same_kind(self, requests):
        """The requests' common size, mode and budgets; ValueError when they differ."""
        if not requests:
            raise ValueError("no request")
        for request in requests:
            request.check()
        if len(requests) > 1 and any(request.from_image for request in requests):
            raise ValueError("image to image runs one image at a time")
        kinds = {(r.width, r.height, r.mode, r.vram_gib, r.ram_gib) for r in requests}
        if len(kinds) > 1:
            raise ValueError("the images of a group must have the same size, mode and budgets")
        return requests[0]

    def plan_group(self, requests, replacing=False):
        """The plan of ``requests`` run as one group (one request: the plan of one image),
        from the state measured now (``_admitted``). They must share size, mode and
        budgets; prompts and seeds may differ. ``replacing``: see ``plan_budgets``."""
        return self._admitted(requests, replacing=replacing)

    def plan_budgets(self, requests, replacing=False, max_group=None):
        """The planner's answer for these budgets as asked, with the same inventories and
        constraints (installed weights, ConvRot, caches, compiles, the RAM held), without
        what the machine has free now (the VRAM free, the RAM available): ``_admitted``
        adds them. Hypothetical budgets are probed with it (``App.minimum``: the least
        VRAM and RAM); a plan that may run is ``_admitted``'s. ``replacing``: the runtime
        was closed a moment ago for other weights (``_build``): building the new one is
        priced as a rebuild. ``max_group``: the group the planner chooses among
        ``requests`` (``budget.plan_group``'s answer) instead of the plan of all of them."""
        request = requests[0]
        fresh = self._fresh(request)
        machine, held, source = self._held()
        options = self._plan_options(requests, fresh)
        try:
            if max_group is not None:
                return budget.plan_group(self.inventory, machine, request.width, request.height, request.vram_gib,
                                         request.ram_gib, len(requests), max_group=max_group, **options)
            result = budget.plan(self.inventory, machine, request.width, request.height, request.vram_gib,
                                 request.ram_gib, images=len(requests), **options)
        except budget.Infeasible as refused:
            if not held or "ram_GiB" not in refused.needs:
                raise
            raise budget.Infeasible(f"{refused.reason}; {source}", {**refused.needs, "held_MiB": held // budget.MiB}) \
                from refused
        result["memory"]["held_MiB"] = held // budget.MiB
        if held:
            result["memory"]["held_from"] = source
        if fresh:  # building the runtime: its first build, or a rebuild after lossy weights
            cost = self.machine.build_s if self.runtime is None and not replacing else self.machine.rebuild_s
            result["seconds"]["rebuild"] = cost
            budget._add_seconds(result, cost)
            result["seconds"]["per_image"] = round(result["seconds"]["total"] / len(requests), 2)
        return result

    def _held(self):
        """``(machine, held, source)``: the planner's machine with what this process holds
        beyond the calibration's figures (``held_extra``) added to ``Machine.base_rss``,
        that RAM in bytes, and a sentence saying what it is. ``plan_budgets`` and
        ``group_size`` both plan with it, so the group the command line chooses is one its
        plan accepts (0.2.0's external review 5)."""
        held, source = self.held_extra()
        machine = replace(self.machine, base_rss=self.machine.base_rss + held) if held else self.machine
        return machine, held, source

    def held_extra(self):
        """``(bytes, source)``: the RAM this process holds now beyond what the plan counts.

        ``Machine.base_rss`` is the calibration's peak RSS of a fresh process making an
        image with no cache: the process at start, with its CUDA context, plus all that a
        runtime and its first image bring, the CUDA libraries and kernels they load
        included. The plan counts as held the process at start (``start_rss``), the
        ``credit`` (what runtimes brought, of that calibrated kind: ``_grow`` and
        ``drop_runtime`` measure it), the RAM cache, the prompt cache and the encoded
        input images. The RSS above
        them is memory earlier work left that the calibration does not have: ConvRot's
        graph after the warm-up, a tool run in the same process, anything that arrived
        while no runtime was being built or after a runtime's first image. It is added to
        ``base_rss``, so the next image's peak stays within the budget (the RAM cache gets
        smaller, or the request is refused, with this source in its reason). Below
        ``HELD_SLACK`` it is noise and is not counted. One rule with a runtime and without
        one (then the caches are 0). Until 0.2.0's external review 6 the RSS was compared
        with ``base_rss``, a peak, and up to its distance from the quiet process (about
        0.67 GiB on the laptop) was not seen."""
        extra, rss, cache, prompts = self._beyond()
        if extra <= HELD_SLACK:
            return 0, ""
        mib = lambda value: f"{value / budget.MiB:,.0f} MiB"
        parts = [f"{mib(self.start_rss)} at its start", f"{mib(self.credit)} that runtimes brought"]
        if self.runtime is not None:
            parts += [f"{mib(cache)} of RAM cache", f"{mib(prompts)} of prompts"]
        return extra, (f"this process holds {mib(extra)} more than it counts ({mib(rss)} now; "
                       f"{', '.join(parts)}): memory that earlier work left (ConvRot's graph, a tool) is counted "
                       f"in the plan")

    def _beyond(self):
        """``(extra, rss, cache, prompts)``: the RSS now less what the plan counts as held
        (``held_extra``'s rule, the one formula with a runtime and without one), in bytes;
        negative when the process holds less."""
        if self.start_rss is None:  # an engine made without __init__ (tests): measured now
            self.start_rss = self._baseline_rss()
        cache = prompts = 0
        if self.runtime is not None:
            try:
                cache = int(self.runtime.engine.cache_bytes)
            except Exception:
                cache = 0
            prompts = len(self.encoded) * budget.PROMPT_CACHE_BYTES + self._images_bytes()
        rss = int(_rss_gib() * 2**30)
        return rss - self.start_rss - self.credit - cache - prompts, rss, cache, prompts

    def _images_bytes(self):
        """RAM of the runtime's encoded input images now (``runtime.ImageCache``)."""
        return getattr(getattr(self.runtime, "image_cache", None), "nbytes", 0)

    def _grow(self, first_image=False):
        """The runtime's growth: what the process holds now above the RSS before its build,
        less its caches, after what it can give back. Measured when it is built and again
        when its first image ends (``first_image``; the CUDA libraries and kernels that
        image loads are part of the calibration's peak): the ``credit`` is the credit
        before the build plus that growth, at most ``base_rss - start_rss``, what the
        calibration gives a runtime and its image. Once its first image is measured (or
        cancelled), the runtime's growth is not measured again: what the process takes
        later is held. ConvRot's graph is not of the calibration's kind (its process made a
        bf16 image, with no compile) and a runtime of other weights does not reuse it: when
        the first image loaded it, ``budget.WARM_UP_RAM`` (what the graph keeps, measured
        410 MiB on the VAST) is not credited (0.2.0's external review 6, the review of A2),
        whether that image ended or was cancelled (``_graph_loaded``, review 7).

        ``built`` keeps the facts apart: ``measured`` (the growth was measured, never
        again for this runtime), ``graph`` (its first image was to load the graph, decided
        at the build); whether the graph is loaded is ``_graph_loaded``."""
        built = self.built
        if built is None or built["measured"] or self.start_rss is None:
            return
        release_host_memory()
        cache = int(getattr(getattr(self.runtime, "engine", None), "cache_bytes", 0) or 0)
        prompts = len(self.encoded) * budget.PROMPT_CACHE_BYTES + self._images_bytes()
        growth = int(_rss_gib() * 2**30) - built["rss"] - cache - prompts
        if first_image and built.get("graph") and self._graph_loaded():
            growth -= budget.WARM_UP_RAM
        built["growth"] = max(0, growth)
        built["measured"] = first_image
        self.credit = min(self._credit_cap(), built["credit"] + built["growth"])

    def _cancelled(self, runtime):
        """An image cancelled: its runtime stops, and a first image's growth is measured now
        (what arrives before the next image is held). A runtime whose abort fails is not
        kept: it is dropped, crediting nothing new, and the abort's error is raised."""
        try:
            runtime.abort()
        except BaseException:
            self.drop_runtime()
            raise
        self._grow(first_image=True)

    def _graph_loaded(self):
        """Whether ConvRot's graph is loaded in this process, one fact apart from whether an
        image ended or its growth was measured: the warm-up or an image recorded it
        (``compiled_keys``), or the compiled blocks loaded it (``CompiledBlocks.graph_loaded``,
        set when the inductor returned it, before it runs): an image cancelled after its
        first step, and an image or a warm-up whose call failed after the load, record
        nothing (0.2.0's external review 7, where a cancelled first image's graph was
        credited as reusable RAM; and a warm-up that failed after the load had the next
        first image's growth lowered by the graph a second time). The credit reads it here
        (``_build``, ``_grow``). The plan and the warm-up go by what was recorded
        (``compiled_keys``): after such a failure they price, or load, the graph again,
        the safe side."""
        return budget.COMPILED_GRAPH in self.compiled_keys or getattr(self.blocks, "graph_loaded", False) is True

    def _credit_cap(self):
        """The most the plan credits to runtimes: what the calibration's fresh process
        took above its start (``base_rss - start_rss``)."""
        return max(0, self.machine.base_rss - self.start_rss)

    @staticmethod
    def _baseline_rss(cuda=False):
        """The RSS of this process with its CUDA context and no runtime, after what it can
        give back (``release_host_memory``): the state the calibration's ``base_rss``
        starts from. ``__init__`` measures it (``cuda``), before any runtime and the
        warm-up, once it has made the CUDA context itself: ``DeviceView`` makes it on
        Windows only, and on Linux the context came with the first runtime, its RSS then
        counted as held (0.2.0's external review 7). Measured later (an engine made without
        ``__init__``: the planner's preview, tests) it does not touch CUDA: a process that
        has none stays without one, and its start is lower (the plan counts more)."""
        if cuda:
            torch.cuda.init()
            torch.cuda.mem_get_info()  # the context exists from here, on every platform
        release_host_memory()
        return int(_rss_gib() * 2**30)

    def _fresh(self, request):
        """A new runtime: none yet, or the exact mode after lossy weights (FP8, ConvRot).
        (Otherwise the planner prices a switch of weights itself: bf16, compressed, FP8,
        ConvRot.)"""
        return self.runtime is None or (request.mode != "performance"
                                        and bool(set(self.loaded.values()) & set(budget.LOSSY_WEIGHTS)))

    def prepare_decoders(self):
        """Compile and check the compressed weights' GPU decoder (``compress.kernel``), then
        offer them: the one place it runs. The planner offers compressed weights only once
        their decoder is checked in this process (``refresh_weights`` keeps newly installed
        ones in ``lossless_pending``), so no plan compiles or runs anything on the GPU.
        The GPU's owner calls it where nothing else runs on the GPU: ``__init__``, before
        any image, and the server under its GPU lock after the models changed
        (``App.refresh_engine``). Holds the engine's lock. Returns the offered inventory.

        A decoder that does not work here (``compress.CodecUnavailable``) and a GPU out of
        memory, in whatever form it comes (``decoder_failure``), are refusals
        (``lossless_refused``, which ``missing`` says): the compressed weights are held
        back, and checked again at the next refresh of the models (each refresh reads them
        as pending again). Any other error (a CUDA error, which leaves the context
        unusable) is raised, the weights refused with it. Before the fresh
        review of external review 7 every error was a refusal: a GPU out of memory for a
        moment at start refused DF11 under the words of a decoder that does not work, and
        a broken context went unsaid."""
        if self.lossless_pending is None:
            return self.lossless
        from . import compress
        with self.lock:
            pending, self.lossless_pending = self.lossless_pending, None
            if pending is None:
                return self.lossless
            try:
                compress.kernel()
            except BaseException as error:
                kind = decoder_failure(error)
                if kind == "memory":
                    self.lossless_refused = ("the GPU was out of memory when their decoder was checked; it is "
                                             "checked again when the models change (Models), or at the next start")
                    return self.lossless
                if kind == "decoder":  # the bf16 weights still work
                    self.lossless_refused = f"their decoder does not work here ({error})"
                    return self.lossless
                self.lossless_refused = f"their decoder's check failed ({error_line(error)})"
                raise
            self._codec_ok, self.lossless_refused = True, None
            # Offered as refresh_weights offers them, from the weights installed now (a refresh
            # may have run meanwhile): the inventory and ``allowed`` together.
            self.refresh_weights()
        return self.lossless

    def _plan_options(self, requests, fresh):
        performance = requests[0].mode == "performance"
        prompt_cached = (not fresh and self.prompt_cache[0] > 0
                         and all(request.prompt in self.encoded for request in requests))
        encoded_images = getattr(self.runtime, "image_cache", None)
        image_encoded = (not fresh and requests[0].from_image and encoded_images is not None
                         and requests[0].image_key() in encoded_images)
        return {"mode": requests[0].mode, "img2img_steps": requests[0].steps if requests[0].from_image else None,
                "prompt_cached": prompt_cached, "image_encoded": image_encoded,
                "images_held": self._images_bytes(),
                "caption_tokens": max(self.caption_tokens(request.prompt) for request in requests),
                "first_image": fresh, "cached_now": set(self.cached_now), "fp8": self.fp8 if performance else None,
                "loaded": None if fresh else self.loaded, "prompt_cache_entries": self.prompt_cache[0],
                "lossless": self.lossless, "allowed": self.allowed,
                "convrot": self.convrot if performance else None, "compiled": set(self.compiled_keys),
                "compiled_cached": self.compiled_cached() if performance and self.convrot is not None else set()}

    def group_size(self, requests, max_group=budget.MAX_GROUP):
        """How many of ``requests`` (same size, mode and budgets) to run together: the
        planner's choice (``budget.plan_group``) from the admission's state
        (``_admitted``: the RAM held, the VRAM free, the RAM the machine has), so the
        group it chooses is one the group's own plan accepts (0.2.0's external reviews 5
        and 7). Raises ``budget.Infeasible`` when not even one fits."""
        if any(request.from_image for request in requests):
            max_group = 1
        self._same_kind(requests[:1] if max_group <= 1 else requests)
        if len(requests) == 1 or max_group <= 1:
            self._admitted(requests[:1])
            return 1
        return self._admitted(requests, max_group=max_group)["group"]

    def vram_others_bytes(self):
        """Device memory that other programs hold now: all that is used, less this process's
        allocator and its own context (the calibrated one). On Windows CUDA does not see
        the other programs (``DeviceView``): the device's own count is read instead."""
        free, total = torch.cuda.mem_get_info()  # creates this process's CUDA context, if not there yet
        view = getattr(self, "device_view", None)
        others = view.others_bytes() if view is not None else None
        if others is None:
            others = max(0, total - free - torch.cuda.memory_reserved() - self.machine.context_bytes)
        return others, total

    def vram_free_gib(self):
        """The largest whole-process VRAM budget the GPU can give now."""
        others, total = self.vram_others_bytes()
        return math.floor((total - others) / 2**30 * 100) / 100

    def defaults(self):
        """Budgets that leave room for what else runs now: VRAM not used by other
        processes, RAM available, each with a margin."""
        import psutil
        others, total = self.vram_others_bytes()
        vram = math.floor((total - others) / 2**30 * 10 - 2) / 10
        ram_available = psutil.virtual_memory().available / 2**30
        if self.runtime is not None:  # what the runtime holds is ours to give
            ram_available += psutil.Process().memory_info().rss / 2**30
        # What is there now, less a margin; not raised to a floor: a budget the machine
        # cannot give is the planner's to refuse, with the minimum it needs.
        ram = max(0.5, math.floor((ram_available - 1.0) * 2) / 2)
        return {"vram_gib": vram, "ram_gib": ram, "device_total_gib": round(total / 2**30, 2),
                "ram_total_gib": round(psutil.virtual_memory().total / 2**30, 1),
                "ram_available_gib": round(ram_available, 1)}

    # ---- generation -----------------------------------------------------------------

    def _weights_dir(self, kind, component):
        """Where ``component``'s weights of a profile are (None: the snapshot's bf16)."""
        if kind == "bf16":
            return None
        directory = getattr(self, {"fp8": "fp8_dir", "lossless": "lossless_dir", "convrot": "convrot_dir"}[kind])
        return directory / component

    def _build(self, requests, progress):
        """The admission gate: the one way to a runtime for an image or a group. No runtime,
        weights or staging buffer is allocated unless a plan made from the state measured
        at that moment accepts it (RAM: the process's RSS and what the machine has
        available, VRAM: what the GPU has free).

        The planner chooses with the runtime there (its RAM cache, its prompts). When the
        plan keeps it, nothing is allocated between that plan and the build (a smaller
        cache is given back first: ``_shrink_cache``). When the plan switches weights, the
        old runtime is closed, and the image is planned again from the RSS and the VRAM
        measured without it: what the process still holds beyond its start is added
        to the calibration's figures (``held_extra``), and a plan that no longer fits
        chooses a smaller cache or other weights, or is refused (``budget.Infeasible``)
        before anything is allocated. Each of these plans is ``_admitted``'s: the RAM
        budget is at most what the process can have now. Every image passes here: one
        image, a group, the retry without ConvRot, the command line, the server and the
        install-time compile.

        Emits the ``plan`` and ``load`` events and starts the measure window (before the
        build). Returns ``(plan, rss, load)``: the plan run, the RSS sampler, the seconds
        of the build.

        0.2.0's external review 6: with a ConvRot/FP8 runtime at 5.69 GiB (354.77 MiB of
        staging), 512² exact at 6 GiB was admitted with 5,874 MiB planned (``base_rss``
        has the old staging's size in it), the runtime was closed after the plan and the
        exact one built with no check: its 690.13 MiB of staging alone took the process
        to 6.02 GiB."""
        release_host_memory()
        plan = self._admitted(requests)
        if self._shrink_cache(plan):  # closed for other weights: admitted again without it
            plan = self._admitted(requests, replacing=True)
        progress({"phase": "plan", "plan": plan})
        progress({"phase": "load"})
        rss = self._start_measure()
        new = self.runtime is None
        if new:  # released above: the state the new runtime's growth starts from
            self.built = {"rss": int(_rss_gib() * 2**30), "credit": self.credit, "held": max(0, self._beyond()[0]),
                          "growth": 0, "measured": False,
                          # ConvRot's graph, when this runtime's first image loads it (_grow)
                          "graph": plan["profile"]["dit"] == "convrot" and not self._graph_loaded()}
        try:
            load = self._runtime_for(plan, requests[0])
        except BaseException:
            rss.stop()
            self.drop_runtime()  # a half-built runtime is not kept for the next image
            raise
        if new:
            self._grow()  # until its first image ends (_generate, _generate_group)
        return plan, rss, load

    def _admitted(self, requests, replacing=False, max_group=None):
        """The admission: the plan of ``requests`` from the state measured now, or
        ``budget.Infeasible``. One calculation, which allocates nothing, for every plan
        that may run: the page's plan (``App.plan``), the command line's ``--plan-only``
        and its group (``group_size``, with ``max_group``), and ``_build`` before every
        runtime, again after closing one (0.2.0's external review 7: the previews planned
        without the RAM the machine has, and showed a plan that the image then refused).
        Hypothetical budgets are ``plan_budgets``'s (``App.minimum``).

        The modes' models must be installed; the VRAM asked must be free on the GPU now;
        the RAM budget is at most what this process can have now: its RSS and the RAM the
        machine has available (``ram_room_gib``). A budget above it is planned at it (a
        smaller RAM cache), and refused, with both figures, when even that does not fit:
        the budget asked is a limit, not RAM the machine has (external review 6's review
        of the gate: 64 GiB asked on a 16 GiB machine was admitted)."""
        request = self._same_kind(requests)
        if not self.mode_ready(request.mode):
            raise self.missing(request.mode)
        free_now = self.vram_free_gib()
        if request.vram_gib > free_now:
            raise budget.Infeasible(f"VRAM: {request.vram_gib:g} GiB asked, {free_now:.1f} GiB of the GPU are free for "
                                    f"this process now (other programs hold the rest)", {"vram_GiB": free_now})
        asked = request.ram_gib
        room = self.ram_room_gib()
        if room < asked:
            requests = [replace(request, ram_gib=room) for request in requests]
        try:
            return self.plan_budgets(requests, replacing=replacing, max_group=max_group)
        except budget.Infeasible as refused:
            if room >= asked or not {"ram_GiB", "vram_GiB"} & set(refused.needs):
                raise
            # Planned at the room: every refusal of that plan for memory says so, the VRAM at
            # the smaller cache too (a fresh review of external review 7); one for something
            # else (the models, a group) keeps its own reason.
            raise budget.Infeasible(f"RAM: {asked:g} GiB asked, {room:.1f} GiB are free for this process now "
                                    f"(other programs hold the rest), so it was planned at {room:.1f} GiB; "
                                    f"{refused.reason}", {**refused.needs, "ram_free_GiB": room}) from refused

    def ram_room_gib(self):
        """The most RAM this process can hold now: its RSS and what the machine has
        available (``psutil``), less ``budget.RAM_MARGIN``."""
        import psutil
        room = _rss_gib() + (psutil.virtual_memory().available - budget.RAM_MARGIN) / 2**30
        return math.floor(room * 100) / 100

    def _shrink_cache(self, plan):
        """Before the image's measure starts: when the runtime stays and the plan keeps a
        smaller RAM cache than it holds now (RAM held elsewhere, ``held_extra``, or a
        smaller budget), the cache gives the difference back now, so that the image
        starts within its plan rather than during its load (``_runtime_for`` sets the
        same cache again: nothing more is evicted). When the plan switches weights, the
        outgoing runtime is closed here, its RAM cache and its GPU weights with it, before
        the image is admitted again and its measure starts: the plan does not count
        them (``held_extra`` counts the cache as the runtime's), so the image's measure must not start
        with them (0.2.0's Codex review: 9.84 GiB held after a 14 GiB exact image, at the
        start of an 8 GiB ConvRot one). Returns whether it closed the runtime: the image
        is then admitted again without it (``_build``)."""
        runtime = self.runtime
        if runtime is None:
            return False
        profile = plan["profile"]
        if {"dit": profile["dit"], "text": profile["text"]} != self.loaded:
            self.drop_runtime()
            release_host_memory()
            return True
        held = getattr(runtime, "ram_cache_bytes", None)
        if held is None:
            return False
        target = int(plan["runtime"]["ram_cache_gib"] * 2**30)
        if target < held:
            runtime.configure_cache(target, plan["runtime"]["dit_cache_blocks"])
            self.cached_now = set(runtime.cached_units())
        return False

    def _runtime_for(self, plan, request):
        """The runtime with the plan's weights, budget and cache; seconds spent building it.
        Only ``_build`` calls it, with the plan it admitted: a runtime of other weights is
        closed there, before that plan, and is not here."""
        from .runtime import ConsumerRuntime
        profile = plan["profile"]
        weights = {"dit": profile["dit"], "text": profile["text"]}
        started = time.monotonic()
        if self.runtime is not None and weights != self.loaded:
            raise RuntimeError("a runtime of other weights is still there: _build closes it and admits the image "
                               "again before a new one is built")
        if self.runtime is None:
            self.cached_now = set()
            self.encoded.clear()
            entries, directory = self.prompt_cache
            self.runtime = ConsumerRuntime(
                self.snapshot, vram_budget_gib=request.vram_gib, io=self.io, ram_cache_gib=0.0,
                cache_policy="planned", prompt_cache_entries=entries, prompt_cache_dir=directory,
                transformer_dir=self._weights_dir(profile["dit"], "transformer"),
                text_encoder_dir=self._weights_dir(profile["text"], "text_encoder"),
                vae_tiling=profile["decode"], context_bytes=self.machine.context_bytes,
                compiled=self.compiled_blocks() if profile["dit"] == "convrot" else None)
            self.runtime.pipeline.set_progress_bar_config(disable=True)
            self.runtime.img2img_pipeline.set_progress_bar_config(disable=True)
            self.loaded = weights
        else:
            self.runtime.set_vram_budget(request.vram_gib)
        self.runtime.vae_tiling = profile["decode"]
        if profile.get("step_cache") or self.runtime.step_cache is not None:
            self.runtime.set_step_cache(profile.get("step_cache"))
        self.runtime.configure_cache(plan["runtime"]["ram_cache_gib"] * 2**30, plan["runtime"]["dit_cache_blocks"])
        self.runtime.configure_slots(plan["runtime"]["slots"])
        return time.monotonic() - started

    def generate(self, request, progress=None, cancel=None):
        """Plan and run one image. ``progress(event)`` receives dicts: ``{"phase": "plan",
        "plan": ...}``, then ``load``, ``encode``, ``step`` (with ``step``, the steps
        done, from 0 when the transformer starts, and ``steps``), ``decode``.
        ``cancel()`` returning true stops the image at the end of a step (``Cancelled``).
        Raises ``budget.Infeasible`` when the request does not fit."""
        request.check()
        if request.from_image and request.image is None:
            raise ValueError("the request's input image is missing")
        if request.image is not None:  # a copy: whatever the caller does with its own meanwhile, one image runs and is recorded
            request = replace(request, image=request.image.copy()).check()
        progress = progress or (lambda event: None)
        with self.lock:
            self.busy = True
            try:
                started = time.monotonic()
                try:
                    return self._generate(request, progress, cancel)
                except Exception as error:
                    if not getattr(error, "zic_convrot_failed", False):
                        raise
                    if not self.mode_ready(request.mode):
                        # No other transformer to make it with (the performance pack
                        # alone): say so, with ConvRot's error and what helps.
                        raise self.missing(request.mode) from error
                    failed = getattr(error, "zic_attempt", None) or {}
                # ConvRot failed to compile or run here: planned again without it, once.
                progress({"phase": "retry", "reason": self.convrot_error})
                result = self._generate(request, progress, cancel)
                result.plan["convrot_fallback"] = self.convrot_error
                _whole_request(result, failed, time.monotonic() - started)
                return result
            finally:
                self.busy = False

    def _generate(self, request, progress, cancel):
        started = time.monotonic()
        plan, rss, load = self._build([request], progress)
        runtime = self.runtime
        pipe, inputs, steps, known = runtime.pipeline, {}, request.steps, nullcontext()
        if request.image is not None:
            pipe, inputs = runtime.img2img_pipeline, {"image": request.image, "strength": request.strength}
            known = runtime.input_image(request.image_key())
        marks = {"start": started, "loaded": time.monotonic()}

        def on_text(module, args, kwargs):
            marks["encode"] = time.monotonic()
            progress({"phase": "encode"})

        def on_transformer(module, args, kwargs):
            if "denoise" not in marks:
                marks["denoise"] = time.monotonic()
                progress({"phase": "step", "step": 0, "steps": steps})

        def on_step_end(pipeline, step, timestep, tensors):
            progress({"phase": "step", "step": step + 1, "steps": steps})
            if cancel is not None and cancel():  # after the last step too: an image may have one only
                raise Cancelled()
            if step + 1 == steps:
                marks["decode"] = time.monotonic()
                progress({"phase": "decode"})
            return tensors

        handles = [pipe.text_encoder.register_forward_pre_hook(on_text, with_kwargs=True),
                   pipe.transformer.register_forward_pre_hook(on_transformer, with_kwargs=True)]
        try:
            with torch.inference_mode(), known:
                output = pipe(prompt=request.prompt, height=request.height, width=request.width,
                              num_inference_steps=STEPS, guidance_scale=GUIDANCE, generator=generator(request.seed),
                              callback_on_step_end=on_step_end, callback_on_step_end_tensor_inputs=["latents"],
                              **inputs)
            torch.cuda.synchronize()
        except Cancelled:
            self._cancelled(runtime)
            raise
        except BaseException as error:
            # A failure inside a phase may leave buffers bound: start over with a new runtime.
            if self._compile_failed(plan, error):
                error.zic_convrot_failed = True
                # This attempt's own figures, read before the retry resets the peaks and
                # starts a new RSS sampler: the result reports the whole request.
                rss.stop()
                error.zic_attempt = {"seconds": {"total": round(time.monotonic() - started, 2)},
                                     "memory": _peaks(rss)}
            self.drop_runtime()
            raise
        finally:
            for handle in handles:
                handle.remove()
            rss.stop()
        finished = time.monotonic()
        image = output.images[0]
        self.encoded[request.prompt] = True
        self.encoded.move_to_end(request.prompt)
        while len(self.encoded) > max(1, self.prompt_cache[0]):
            self.encoded.popitem(last=False)
        self.cached_now = runtime.cached_units()
        if plan["profile"]["dit"] == "convrot":
            self._remember_compiled(plan.get("compile", ()))
            # A new prompt leaves about 250 MiB of CUDA tensors (1024²) in reference cycles
            # until the collector runs: the next image would start with them, and ConvRot's
            # layout has no room for that (docs/performance.md#memory).
            gc.collect()
        self._grow(first_image=True)
        report = runtime.take_report()
        encode_start = marks.get("encode", marks["loaded"])
        seconds = {"load": round(load, 2),
                   "encode": round(marks.get("denoise", finished) - encode_start, 2),
                   "denoise": round(marks.get("decode", finished) - marks.get("denoise", finished), 2),
                   "decode": round(finished - marks.get("decode", finished), 2),
                   "total": round(finished - started, 2)}
        memory = _memory_report(report, rss)
        return Result(request=request.released(), image=image, plan=plan, seconds=seconds,
                      pixels_sha256=pixels_sha256(image), exact=plan["exact"], memory=memory,
                      created=datetime.now().isoformat(timespec="seconds"))

    def generate_group(self, requests, progress=None, cancel=None):
        """Plan and run ``requests`` as one group (docs/multi-image.md): the same size,
        mode and budgets, any prompts and seeds. Each streamed weight block is read once
        per step for all of them; every image is computed as alone, with its own
        generator. Returns one ``Result`` per request, in order. ``progress`` receives
        what ``generate`` sends, the ``step`` events with ``image`` (its index) and
        ``images``; ``cancel()`` stops the whole group (``Cancelled``)."""
        if len(requests) == 1:
            return [self.generate(requests[0], progress, cancel)]
        self._same_kind(requests)
        progress = progress or (lambda event: None)
        with self.lock:
            self.busy = True
            try:
                return self._generate_group(list(requests), progress, cancel)
            finally:
                self.busy = False

    def _generate_group(self, requests, progress, cancel):
        started = time.monotonic()
        plan, rss, load = self._build(requests, progress)
        runtime = self.runtime
        count = len(requests)
        marks = {"start": started, "loaded": time.monotonic(), "done": [None] * count}

        def on_text(module, args, kwargs):
            if "encode" not in marks:
                marks["encode"] = time.monotonic()
                progress({"phase": "encode"})

        def on_transformer(module, args, kwargs):
            if "denoise" not in marks:
                marks["denoise"] = time.monotonic()
                progress({"phase": "step", "step": 0, "steps": STEPS, "image": 0, "images": count})

        def job(index):
            request = requests[index]

            def on_step_end(pipeline, step, timestep, tensors):
                progress({"phase": "step", "step": step + 1, "steps": STEPS, "image": index, "images": count})
                if step + 1 < STEPS and cancel is not None and cancel():
                    raise Cancelled()
                if step + 1 == STEPS and index == count - 1:
                    marks["decode"] = time.monotonic()
                    progress({"phase": "decode"})
                return tensors

            def run(pipe):
                output = pipe(prompt=request.prompt, height=request.height, width=request.width,
                              num_inference_steps=STEPS, guidance_scale=GUIDANCE, generator=generator(request.seed),
                              callback_on_step_end=on_step_end, callback_on_step_end_tensor_inputs=["latents"])
                torch.cuda.synchronize()
                marks["done"][index] = time.monotonic()
                return output.images[0]
            return run

        handles = [runtime.text_encoder.register_forward_pre_hook(on_text, with_kwargs=True),
                   runtime.transformer.register_forward_pre_hook(on_transformer, with_kwargs=True)]
        try:
            with torch.inference_mode():
                images = runtime.generate_group([r.prompt for r in requests], [job(i) for i in range(count)])
        except Cancelled:
            self._cancelled(runtime)
            raise
        except BaseException as error:
            self.drop_runtime()
            self._compile_failed(plan, error)
            raise
        finally:
            for handle in handles:
                handle.remove()
            rss.stop()
        finished = time.monotonic()
        for request in requests:
            self.encoded[request.prompt] = True
            self.encoded.move_to_end(request.prompt)
        while len(self.encoded) > max(1, self.prompt_cache[0]):
            self.encoded.popitem(last=False)
        self.cached_now = runtime.cached_units()
        if plan["profile"]["dit"] == "convrot":
            self._remember_compiled(plan.get("compile", ()))
            # A new prompt leaves about 250 MiB of CUDA tensors (1024²) in reference cycles
            # until the collector runs: the next image would start with them, and ConvRot's
            # layout has no room for that (docs/performance.md#memory).
            gc.collect()
        self._grow(first_image=True)
        report = runtime.take_report()
        encode_start = marks.get("encode", marks["loaded"])
        seconds = {"load": round(load, 2),
                   "encode": round(marks.get("denoise", finished) - encode_start, 2),
                   "denoise": round(marks.get("decode", finished) - marks.get("denoise", finished), 2),
                   "decode": round(finished - marks.get("decode", finished), 2),
                   "total": round(finished - started, 2), "images": count,
                   "per_image": round((finished - started) / count, 2)}
        memory = _memory_report(report, rss)
        created = datetime.now().isoformat(timespec="seconds")
        return [Result(request=request, image=image, plan=plan,
                       seconds={**seconds, "image": index, "ready": round(marks["done"][index] - started, 2)},
                       pixels_sha256=pixels_sha256(image), exact=plan["exact"], memory=memory, created=created)
                for index, (request, image) in enumerate(zip(requests, images))]

    @staticmethod
    def _start_measure():
        """Start an image's measurement window, before its runtime is built (a cold
        request's loads count): the CUDA allocator's peaks are reset, and the RSS
        sampler starts. Returns the sampler."""
        torch.cuda.reset_peak_memory_stats()
        return PeakRss()

    def drop_runtime(self):
        """Close the runtime. The ``credit`` keeps what it left that it brought by the end
        of its first image: the CUDA libraries and kernels the next runtime reuses (on the
        VAST 0.80 GiB left by the first runtime, and the next runtime's peak less its cache
        the same, 2.48 GiB). What the process came to hold beyond the plan while it was
        there (a tool, what arrived after its first image) stays held, and so does all it
        left when its first image did not end (a failed compile: ConvRot's graph)."""
        built, self.built = self.built, None
        during = 0  # held beyond the plan now, less what was held before the build
        if built is not None and self.runtime is not None:
            during = max(0, self._beyond()[0] - built["held"])
        if self.runtime is not None:
            try:
                self.runtime.close()
            except Exception:
                pass
        self.runtime = self.loaded = None
        self.cached_now = set()
        self.encoded.clear()
        gc.collect()
        torch.cuda.empty_cache()
        if built is not None and self.start_rss is not None:
            release_host_memory()
            left = max(0, int(_rss_gib() * 2**30) - built["rss"] - during)
            reused = min(left, built["growth"]) if built["measured"] else 0
            self.credit = min(self._credit_cap(), built["credit"] + reused)


def _memory_report(report, rss):
    """An image's memory, measured from before its runtime was built to its end.

    ``gpu_peak_GiB`` is the PyTorch caching allocator's reserved peak
    (``torch.cuda.max_memory_reserved``): what this process's tensors held at most,
    rounded to the allocator's blocks; not the CUDA context, and not other processes
    (``nvidia-smi`` counts both). ``process_rss_peak_GiB`` is the RSS sampled every 50 ms
    (``PeakRss``): on Windows the working set, private and shared pages resident in RAM;
    on Linux the RSS. It covers the whole process from before the runtime, so it includes
    what the process held when the image started: ``process_rss_start_GiB``.
    ``process_private_peak_GiB`` is the peak of the private memory sampled with it (Windows:
    the commit charge; Linux: the RSS less its shared pages). ``process_rss_GiB`` is the
    RSS after the image (docs/performance.md#host-ram-what-the-figures-measure)."""
    reserved = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    return {"gpu_peak_GiB": reserved, "gpu_peak_metric": "torch.cuda.max_memory_reserved",
            "measured_from": "before the runtime",
            "torch_max_allocated_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "torch_max_reserved_GiB": reserved,
            "ram_cache_GiB": round(report["ram_cache_MiB"] / 1024, 2),
            "process_rss_GiB": round(_rss_gib(), 2), "process_rss_peak_GiB": round(rss.peak / 2**30, 2),
            "process_rss_start_GiB": round(rss.start / 2**30, 2),
            "process_private_peak_GiB": round(rss.private_peak / 2**30, 2), "rss_metric": RSS_METRIC}


PEAKS = ("gpu_peak_GiB", "torch_max_reserved_GiB", "torch_max_allocated_GiB", "process_rss_peak_GiB",
         "process_private_peak_GiB")
# What process_rss_peak_GiB is on this system (psutil's rss).
RSS_METRIC = "working set" if os.name == "nt" else "rss"


def _peaks(rss):
    """The peaks of an attempt so far (``_memory_report``'s), when it failed."""
    reserved = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    return {"gpu_peak_GiB": reserved, "torch_max_reserved_GiB": reserved,
            "torch_max_allocated_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "process_rss_peak_GiB": round(rss.peak / 2**30, 2),
            "process_rss_start_GiB": round(rss.start / budget.GiB, 2),
            "process_private_peak_GiB": round(rss.private_peak / 2**30, 2)}


def _whole_request(result, failed, seconds):
    """A request made twice (ConvRot failed, made again without it): ``result``'s figures
    become the whole request's, and the attempt that made the image keeps its own.

    ``seconds.total`` is the time since the first attempt started; ``seconds.load``,
    ``encode``, ``denoise`` and ``decode`` stay those of the attempt that made the image.
    ``memory``'s peaks are the largest of both attempts, and ``process_rss_start_GiB`` the
    first attempt's start (the window begins there), ``measured_from`` says so. The
    attempt that made the image is in ``seconds.last_attempt`` and ``memory.last_attempt``,
    the failed one in ``failed_attempt`` (0.2.0's external re-review: the peaks and the
    timer started again at the retry, and covered only the second attempt)."""
    last_seconds = dict(getattr(result, "seconds", None) or {})
    last_memory = dict(getattr(result, "memory", None) or {})
    failed_memory = failed.get("memory") or {}
    result.seconds = {**last_seconds, "total": round(seconds, 2), "attempts": 2,
                      "failed_attempt": failed.get("seconds") or {}, "last_attempt": last_seconds}
    memory = dict(last_memory)
    for key in PEAKS:
        values = [v for v in (last_memory.get(key), failed_memory.get(key)) if isinstance(v, (int, float))]
        if values:
            memory[key] = max(values)
    if isinstance(failed_memory.get("process_rss_start_GiB"), (int, float)):
        # The window starts before the first attempt (0.2.0's Codex review: the retry's
        # own start was reported for the whole request).
        memory["process_rss_start_GiB"] = failed_memory["process_rss_start_GiB"]
    memory["measured_from"] = ("before the first attempt's runtime: the whole request (ConvRot failed, the image "
                               "was made again without it)")
    memory.update({"attempts": 2, "failed_attempt": failed_memory, "last_attempt": last_memory})
    result.memory = memory


def _storage_bytes(spec):
    """Bytes of the storage a ``compiled.describe_input`` spec's tensor takes."""
    if any(size == 0 for size in spec["shape"]):
        return 0
    elements = 1 + sum((size - 1) * stride for size, stride in zip(spec["shape"], spec["stride"]))
    return elements * getattr(torch, spec["dtype"]).itemsize


def _rss_gib():
    import psutil
    return psutil.Process().memory_info().rss / 2**30


# Below this, RAM held beyond what the plan counts is noise (Engine.held_extra).
HELD_SLACK = 128 * 2**20


def release_host_memory():
    """Before an image: Python's garbage collected, and the C heap's free memory given
    back to the system. What is still held after it, ``Engine.held_extra`` counts."""
    gc.collect()
    trim_heap()


def trim_heap():
    """The C heap's free memory given back to the system (Windows: the CRT's ``_heapmin``;
    Linux: glibc's ``malloc_trim``): the RSS counts it until then."""
    try:
        import ctypes
        if os.name == "nt":
            ctypes.CDLL("ucrtbase")._heapmin()
        else:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # another C library: nothing to give back this way
        pass


def _private_bytes(info):
    """The private part of ``psutil``'s ``memory_info()``: Windows' commit charge
    (``private``), Linux's RSS less its shared pages, else the RSS."""
    private = getattr(info, "private", None)
    if private is not None:
        return private
    shared = getattr(info, "shared", None)
    return info.rss - shared if shared is not None else info.rss


class PeakRss:
    """The process's RSS, sampled every ``interval`` seconds on a thread from creation to
    ``stop()``: ``peak`` in bytes, ``start`` the first sample, ``private_peak`` the peak
    of the private memory (``_private_bytes``). A transient freed before the end of an
    image (the decode, a compile) shows here, not in the RSS read after it."""

    def __init__(self, interval=0.05):
        import psutil
        self._process = psutil.Process()
        info = self._process.memory_info()
        self.start = self.peak = info.rss
        self.private_peak = _private_bytes(info)
        self._stopped = threading.Event()
        self._thread = threading.Thread(target=self._sample, args=(interval,), daemon=True, name="rss")
        self._thread.start()

    def _sample(self, interval):
        while not self._stopped.wait(interval):
            try:
                self._take(self._process.memory_info())
            except Exception:  # never fail an image for a sample
                return

    def _take(self, info):
        self.peak = max(self.peak, info.rss)
        self.private_peak = max(self.private_peak, _private_bytes(info))

    def stop(self):
        self._stopped.set()
        self._thread.join(timeout=1)
        try:
            self._take(self._process.memory_info())
        except Exception:
            pass
        return self.peak
