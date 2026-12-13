"""The original ZImagePipeline, with every weight streamed from the checkpoint files.

Nothing in the arithmetic is reimplemented. The pipeline is diffusers'
``ZImagePipeline`` and the modules are diffusers' ``ZImageTransformer2DModel`` and
``AutoencoderKL`` and transformers' ``Qwen3Model``, built without weights. Their
parameters are bound, just before each module runs, to views of GPU buffers that
hold the exact checkpoint bytes. What the runtime changes:

- Text encoder: the pipeline uses ``hidden_states[-2]``, the output of layer 34.
  Layer 35 and the final norm are not built, and the embedding table is never
  loaded: the rows of the prompt's tokens are read from the file.
- Transformer: ``context_refiner`` depends only on the caption, not on the
  timestep. Its output is reused when its inputs are bitwise identical to the
  previous call (every step after the first), so its weights load once per image.
- VAE: only the decoder is loaded, for the duration of the decode; image to image also
  loads the encoder, for the duration of the encode, before the transformer.
- Phases are sequential: text encoder, then transformer, then VAE, and each frees
  its GPU memory before the next begins.
- Groups of images (``generate_group``, docs/multi-image.md): every streamed block
  runs for each image of the group, one image after the other, before the next
  block, so its weights are read once for all of them. Each image runs the
  unmodified pipeline in its own thread (``group.py``); nothing is batched.

Caches, all of exact bytes: a pinned RAM copy of chosen weight units (the
transformer blocks streamed at every step first), and the text encoder output per
tokenized prompt, in memory and optionally on disk.
"""

import collections
from contextlib import contextmanager
import copy
import hashlib
import json
from pathlib import Path
import time

import torch
from accelerate import init_empty_weights
from diffusers import (AutoencoderKL, FlowMatchEulerDiscreteScheduler, ZImageImg2ImgPipeline, ZImagePipeline,
                       ZImageTransformer2DModel)
from diffusers.models.autoencoders.vae import DecoderOutput
from transformers import Qwen2Tokenizer, Qwen3Config, Qwen3Model
from transformers.modeling_outputs import BaseModelOutputWithPast

from safetensors.torch import load_file, save_file

from . import budget, compress
from . import group
from .decode import PlannedDecode, PlannedEncode, combine_reports
from .streaming import Engine, StreamPhase, Unit, spread_order
from .weights import index_directory

MiB = 2**20
# Device memory of a full-frame decode per output pixel, from Phase 0 (610 MiB at
# 512x512, 2434 MiB at 1024x1024, 5474 MiB at 1536x1536, CUDA context included).
# It overestimates the allocator's share: 1536x1536 decodes within a 5.0 GiB cap.
VAE_BYTES_PER_PIXEL = 2.4 * 1024
# Above this multiple of the available memory, tile at once instead of trying.
VAE_TRY_FULL_FACTOR = 1.25


@contextmanager
def _default_dtype(dtype):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def _empty_module(factory):
    """Build a module with meta parameters (bf16) and real CPU buffers."""
    with _default_dtype(torch.bfloat16), init_empty_weights(include_buffers=False):
        module = factory()
    return module.eval()


def _buffers_to_cuda(module):
    for submodule in module.modules():
        for name, buffer in list(submodule._buffers.items()):
            if buffer is not None and buffer.device.type != "cuda":
                submodule._buffers[name] = buffer.to("cuda")


def _scales(refs, prefix, names):
    """FP8 scales of a block's parameters, for weights written by tools/convert_fp8.py."""
    return {name: refs[f"{prefix}{name}.scale_fp8"] for name in names if f"{prefix}{name}.scale_fp8" in refs}


def _work_buffer(units):
    """Shared bf16 buffer for the dequantized weights of the unit that runs, or None."""
    size = max((u.work_bytes for u in units), default=0)
    return torch.empty(size, dtype=torch.uint8, device="cuda") if size else None


def _bitwise_equal(a, b):
    if a is None or b is None:
        return a is None and b is None
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        return False
    if a.is_complex():
        a, b = torch.view_as_real(a), torch.view_as_real(b)
    if a.element_size() == 1 or a.dtype == torch.bool:
        return torch.equal(a, b)
    integer = {2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    return torch.equal(a.contiguous().view(integer), b.contiguous().view(integer))


class RowEmbedding(torch.nn.Module):
    """``nn.Embedding`` forward without the table: reads the needed rows from the file."""

    def __init__(self, ref):
        super().__init__()
        self.ref = ref
        self.rows, self.width = ref.shape
        self.row_bytes = ref.nbytes // self.rows

    def forward(self, input_ids):
        ids = input_ids.to("cpu")
        unique = torch.unique(ids)
        table = torch.empty(len(unique), self.width, dtype=self.ref.dtype)
        raw = table.view(torch.uint8).numpy().reshape(len(unique), self.row_bytes)
        with open(self.ref.path, "rb", buffering=0) as handle:
            for index, token in enumerate(unique.tolist()):
                handle.seek(self.ref.offset + token * self.row_bytes)
                raw[index] = memoryview(handle.read(self.row_bytes))
        rows = table[torch.searchsorted(unique, ids)]
        return rows.to(input_ids.device)


def file_identity(path, snapshot):
    """What tells a weights file from another with the same layout: the file itself (size,
    modification and change times, file id), and its SHA-256 when ``CONVERSION.json`` of
    the snapshot recorded it. The record alone is not enough: a file replaced by another
    with the same layout while the record stays as it was would keep the old key. A file
    replaced, copied or touched gets a new file id or change time, so its cached outputs are
    not read back (they are computed again, never wrong)."""
    path = Path(path)
    stat = path.stat()
    identity = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns,
                "file_id": [stat.st_dev, stat.st_ino]}
    conversion = Path(snapshot) / "CONVERSION.json"
    if conversion.exists():
        try:
            files = json.loads(conversion.read_text(encoding="utf-8")).get("files", {})
            entry = files.get(path.resolve().relative_to(Path(snapshot).resolve()).as_posix())
        except (OSError, ValueError):
            entry = None
        if entry and (entry.get("converted_sha256") or entry.get("sha256")):
            identity["sha256"] = entry.get("converted_sha256") or entry.get("sha256")
    return identity


def numeric_environment():
    """What can change the text encoder's bits for the same weights and prompt."""
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    return {"torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "device": properties.name, "capability": [properties.major, properties.minor],
            "tf32": [torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32],
            "matmul_precision": torch.get_float32_matmul_precision()}


def prompt_cache_identity(refs, snapshot):
    """The prompt cache key's prefix: the text encoder's tensors (layout and file
    contents) and the numeric environment. A persistent cache written by other weights,
    another PyTorch or CUDA, or another GPU is never read back."""
    layout = sorted((r.name, Path(r.path).name, r.offset, r.nbytes, str(r.dtype), list(r.shape))
                    for r in refs.values())
    files = {Path(p).name: file_identity(p, snapshot) for p in sorted({r.path for r in refs.values()})}
    return hashlib.sha256(json.dumps({"layout": layout, "files": files, "environment": numeric_environment()},
                                     sort_keys=True, default=str).encode()).hexdigest()


def tokens_key(identity, input_ids, attention_mask):
    digest = hashlib.sha256(identity.encode())
    for tensor in (input_ids, attention_mask):
        cpu = tensor.detach().to("cpu").contiguous()
        digest.update(f"{cpu.dtype}{tuple(cpu.shape)}".encode())
        digest.update(cpu.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class PromptCache:
    """Layer-34 output of the text encoder per (input_ids, attention_mask), exact bytes."""

    def __init__(self, identity, entries=16, directory=None):
        self.identity = identity
        self.entries = entries
        self.directory = Path(directory) if directory else None
        self.memory = collections.OrderedDict()

    def key(self, input_ids, attention_mask):
        return tokens_key(self.identity, input_ids, attention_mask)

    def get(self, key):
        """(tensor on CPU, where) or (None, None)."""
        if key in self.memory:
            self.memory.move_to_end(key)
            return self.memory[key], "memory"
        if self.directory is not None:
            path = self.directory / f"{key}.safetensors"
            if path.exists():
                tensor = load_file(path)["hidden"]
                self._remember(key, tensor)
                return tensor, "disk"
        return None, None

    def put(self, key, tensor):
        tensor = tensor.detach().to("cpu").contiguous()
        self._remember(key, tensor)
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory / f"{key}.safetensors"
            temporary = path.with_suffix(".tmp")
            save_file({"hidden": tensor}, str(temporary))
            temporary.replace(path)

    def _remember(self, key, tensor):
        if self.entries <= 0:
            return
        self.memory[key] = tensor
        self.memory.move_to_end(key)
        while len(self.memory) > self.entries:
            self.memory.popitem(last=False)


class ImageCache:
    """The VAE encoder's output (the posterior's mean and log-variance, before the seeded
    sample) of the last input images, exact bytes, by the key ``ConsumerRuntime.input_image``
    is given: the pixels' SHA-256 and the size."""

    ENTRIES = 4  # as many input images as the server keeps

    def __init__(self):
        self.memory = collections.OrderedDict()

    def __contains__(self, key):
        return key in self.memory

    @property
    def nbytes(self):
        return sum(tensor.nbytes for tensor in list(self.memory.values()))

    def get(self, key):
        if key in self.memory:
            self.memory.move_to_end(key)
        return self.memory.get(key)

    def put(self, key, tensor):
        self.memory[key] = tensor.to("cpu")  # keeps the layout (strides) too
        while len(self.memory) > self.ENTRIES:
            self.memory.popitem(last=False)


class StreamedTextEncoder(torch.nn.Module):
    """Calls the Qwen3 model and returns hidden states indexed like the original's."""

    def __init__(self, runtime, model, prompt_cache=None):
        super().__init__()
        self.runtime = runtime
        self.model = model
        self.prompt_cache = prompt_cache
        # During a group: the outputs of its prompts, encoded in one pass before the
        # images run (exact bytes, as the prompt cache keeps them), by tokens_key.
        self.memo = None

    @property
    def dtype(self):
        return torch.bfloat16

    def forward(self, input_ids=None, attention_mask=None, output_hidden_states=None, **kwargs):
        # The original returns 37 states and the pipeline takes [-2], the output of
        # layer 34. The final, normalized state is never used and is not computed.
        cache, memo, key = self.prompt_cache, self.memo, None
        if (cache is not None or memo is not None) and not kwargs:
            key = tokens_key(cache.identity if cache is not None else "", input_ids, attention_mask)
            if memo is not None and key in memo:
                hidden, where = memo[key], "group"
            else:
                hidden, where = cache.get(key) if cache is not None else (None, None)
                if hidden is not None and memo is not None:
                    memo[key] = hidden
            if hidden is not None:
                self.runtime.plans.append({"phase": "text", "prompt_cache": where, "seconds": 0.0})
                hidden = hidden.to(input_ids.device)
                count = self.model.config.num_hidden_layers + 1
                return BaseModelOutputWithPast(last_hidden_state=hidden,
                                               hidden_states=(None,) * (count - 1) + (hidden, None))
        with self.runtime.text_phase():
            output = self.model(input_ids=input_ids, attention_mask=attention_mask,
                                output_hidden_states=True, **kwargs)
        if key is not None and cache is not None:
            cache.put(key, output.hidden_states[-1])
            if group.current() is None:
                self.runtime.plans[-1]["prompt_cache"] = "miss"
        if key is not None and memo is not None:
            memo[key] = output.hidden_states[-1].detach().to("cpu").contiguous()
        return BaseModelOutputWithPast(last_hidden_state=output.hidden_states[-1],
                                       hidden_states=tuple(output.hidden_states) + (None,))


class CachedRefiner(torch.nn.Module):
    """A context-refiner block that reuses its output for bitwise identical inputs.

    In a group each image keeps its own inputs and output (keyed by its index)."""

    def __init__(self, block):
        super().__init__()
        self.block = block
        self.saved = {}  # image of a group (None alone) -> (inputs, output)
        self.allow_reuse = False
        self.hits = 0

    def forward(self, x, attn_mask, freqs_cis, *args):
        if args:
            raise NotImplementedError("context refiner called with modulation inputs")
        worker = group.current()
        image = None if worker is None else worker.index
        inputs, output = self.saved.get(image, (None, None))
        if (self.allow_reuse and output is not None
                and all(_bitwise_equal(a, b) for a, b in zip(inputs, (x, attn_mask, freqs_cis)))):
            self.hits += 1
            return output
        output = self.block(x, attn_mask, freqs_cis)
        self.saved[image] = (tuple(None if t is None else t.clone() for t in (x, attn_mask, freqs_cis)), output)
        return output

    def clear(self):
        self.saved = {}


class StepCache:
    """A fixed-schedule step cache (performance mode only, not exact; docs/step-cache.md).

    On a full step the residual of a stack of blocks, R = output of its last block minus
    input of its first, is kept in float32. On a step of ``steps`` (1-based) the stack
    does not run: its first block returns its input + R and the others pass that on.
    The stack is the 30 main layers (the unified sequence after the refiners, before the
    final layer); with ``noise_refiners`` the two noise refiners too, with their own
    residual. Everything else runs at every step: the embedders, the context refiner
    (already reused, ``CachedRefiner``) and the final layer, with the step's timestep.
    """

    STACKS = ("noise_refiner", "layers")

    def __init__(self, steps, noise_refiners=False):
        steps = sorted({int(s) for s in steps})
        if steps and steps[0] < 2:
            raise ValueError("step 1 must run in full: there is no residual to reuse before it")
        self.steps = frozenset(steps)
        self.noise_refiners = bool(noise_refiners)
        self.step = None  # 1-based step of the transformer call that runs, set by the runtime
        self.inputs = {}  # stack -> input of its first block, during a full step
        self.residuals = {}  # stack -> float32 residual of the last full step
        self.skipped = 0  # stack passes skipped since the last reset

    def skips(self, stack, step=None):
        """True when ``stack`` does not run at ``step`` (default: the step that runs)."""
        step = self.step if step is None else step
        return step in self.steps and (stack == "layers" or self.noise_refiners)

    def reset(self):
        self.inputs, self.residuals, self.step, self.skipped = {}, {}, None, 0

    def report(self):
        return {"steps": sorted(self.steps), "noise_refiners": self.noise_refiners}


def stack_residual(output, inputs):
    """The float32 residual of a stack: output minus input."""
    return output.float() - inputs.float()


def apply_residual(inputs, residual):
    """The stack's output on a skipped step: its input plus the stored residual."""
    return (inputs.float() + residual).to(inputs.dtype)


class StepCachedBlock(torch.nn.Module):
    """One block of a stack under ``StepCache`` (``cache()`` gives it, or None: then the
    block runs as it is, nothing else is done)."""

    def __init__(self, block, cache, stack, first, last):
        super().__init__()
        self.block = block
        self.cache = cache
        self.stack, self.first, self.last = stack, first, last

    def forward(self, x, *args, **kwargs):
        cache = self.cache()
        # A stack that never skips (the noise refiners, unless asked) keeps nothing.
        if cache is None or not cache.steps or not (cache.noise_refiners or self.stack == "layers"):
            return self.block(x, *args, **kwargs)
        if cache.skips(self.stack):
            if not self.first:
                return x
            if self.stack not in cache.residuals:
                raise RuntimeError(f"step {cache.step} skips {self.stack} before any full step")
            cache.skipped += 1
            # Kept while the next step skips too; otherwise freed once used.
            keep = cache.skips(self.stack, cache.step + 1)
            residual = cache.residuals[self.stack] if keep else cache.residuals.pop(self.stack)
            return apply_residual(x, residual)
        # A full step: its residual is needed only when the next step skips this stack (the
        # same residual as before: the last full step's).
        if not cache.skips(self.stack, cache.step + 1):
            if self.first:
                cache.residuals.pop(self.stack, None)
            return self.block(x, *args, **kwargs)
        if self.first:
            cache.residuals.pop(self.stack, None)  # not alive while the new one is computed
            cache.inputs[self.stack] = x
        output = self.block(x, *args, **kwargs)
        if self.last:
            cache.residuals[self.stack] = stack_residual(output, cache.inputs.pop(self.stack))
        return output


def install_step_cache(model, cache):
    """Wrap the noise refiners and the main layers of ``model`` (a
    ``ZImageTransformer2DModel``) in ``StepCachedBlock``; ``cache()`` gives the
    ``StepCache`` of the image that runs, or None (the blocks then run as they are)."""
    for stack in StepCache.STACKS:
        blocks = list(getattr(model, stack))
        setattr(model, stack, torch.nn.ModuleList(
            StepCachedBlock(block, cache, stack, index == 0, index == len(blocks) - 1)
            for index, block in enumerate(blocks)))


class StreamedAutoencoderKL(AutoencoderKL):
    """AutoencoderKL whose weights are loaded only around ``encode`` (the encoder's) and
    ``decode`` (the decoder's)."""

    runtime = None

    def _encode(self, x):
        assert self.quant_conv is None and x.shape[0] == 1
        return self.runtime.encode_exact(x)

    def decode(self, *args, **kwargs):
        latents = args[0] if args else kwargs["z"]
        with self.runtime.decode_phase(latents) as phase:
            if phase["tiles"]:
                return self.runtime.decode_tiles(lambda: AutoencoderKL.decode(self, *args, **kwargs), phase)
            if phase["exact"]:
                return_dict = kwargs.get("return_dict", args[1] if len(args) > 1 else True)
                assert self.post_quant_conv is None and latents.shape[0] == 1
                sample = self.runtime.decode_exact(latents, phase)
                return DecoderOutput(sample=sample) if return_dict else (sample,)
            try:
                return super().decode(*args, **kwargs)
            except torch.OutOfMemoryError:
                if self.use_tiling or self.runtime.vae_tiling == "off":
                    raise
            # Out of the except block, so the failed attempt's tensors are released.
            phase["retried_tiled"] = True
            torch.cuda.empty_cache()
            self.enable_tiling()
            return super().decode(*args, **kwargs)


def enable_expandable_segments():
    """PyTorch's allocator option of that name (see ``ConsumerRuntime``)."""
    import warnings
    with warnings.catch_warnings():  # the private setter is deprecated for a newer private one
        warnings.simplefilter("ignore", FutureWarning)
        torch.cuda.memory._set_allocator_settings("expandable_segments:True")


def caption_tokens(tokenizer, prompt):
    """Caption tokens the transformer will see for ``prompt``, padded as it pads them."""
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    ids = tokenizer(text, max_length=512, truncation=True)["input_ids"]
    return -(-len(ids) // 32) * 32


class ConsumerZImagePipeline(ZImagePipeline):
    @property
    def _execution_device(self):
        return torch.device("cuda")


class ConsumerZImageImg2ImgPipeline(ZImageImg2ImgPipeline):
    @property
    def _execution_device(self):
        return torch.device("cuda")


class ConsumerRuntime:
    def __init__(self, snapshot, vram_budget_gib=5.5, io="direct", ram_cache_gib=0.0,
                 slots=3, staging=2, resident=None, cap_allocator=True, reserve_mib_per_token=0.14,
                 reserve_base_mib=160, overhead_margin_mib=budget.OVERHEAD_MARGIN_MIB, release_memory=True,
                 prompt_cache_entries=16, prompt_cache_dir=None, cache_policy="adaptive",
                 transformer_dir=None, text_encoder_dir=None, vae_tiling="auto", expandable_segments=True,
                 context_bytes=None, compiled=None, step_cache=None):
        """``context_bytes``: this process's CUDA context, as the machine profile has it
        (``budget.Machine.context_bytes``). None: what the device has outside PyTorch's
        allocator when the runtime starts, which also counts other programs' memory.

        ``transformer_dir`` and ``text_encoder_dir`` select other weights for those
        components, such as the FP8 copies of ``tools/convert_fp8.py`` (not exact) or
        the compressed copies of ``tools/convert_lossless.py`` (exact: decoded on the
        GPU into the same bytes, see ``compress.py``).

        ``vae_tiling``: ``auto`` decodes in tiles (diffusers' tiled decode, not exact)
        only when the full-frame decode does not fit the VRAM budget: it tiles at
        once when the estimate is well above the budget, otherwise it tries the full
        frame and retries in tiles on out-of-memory. ``off`` never, ``on`` always.
        ``exact`` decodes the full frame with the first-choice cuDNN algorithms at
        any budget, operation by operation: what does not fit in VRAM goes to mapped
        host RAM (slower), and cuDNN's workspace stays in VRAM, so no allocation fails
        and cuDNN never falls back (see ``decode.py``). ``tiles`` is diffusers' tiled
        decode (above 1024x1024; not exact) with every tile decoded as ``exact``
        decodes: the bits of diffusers' tiled decode, at any budget, with little host
        RAM. At 1024x1024 and below it is the exact decode.

        ``expandable_segments`` sets the PyTorch allocator option of that name. Under
        the VRAM cap, large token counts (2048x2048) otherwise fail on fragmentation
        with memory still free; the option does not change the results.

        ``compiled`` (performance mode only, not exact; prototype, docs/compiled.md): a
        ``compiled.CompiledBlocks`` that runs the modulated transformer blocks through
        one compiled function. Its ``w8a8`` mode needs ``transformer_dir`` to be the
        weights of ``tools/convert_int8.py``. None (the default) changes nothing.

        ``step_cache`` (performance mode only, not exact; docs/step-cache.md): the
        1-based steps on which the 30 main transformer layers are skipped and their
        residual from the last full step reused (``StepCache``); ``set_step_cache``
        changes it between images. None (the default) changes nothing."""
        if vae_tiling not in ("auto", "off", "on", "exact", "tiles"):
            raise ValueError(vae_tiling)
        self.vae_tiling = vae_tiling
        self.snapshot = Path(snapshot)
        self.transformer_dir = Path(transformer_dir) if transformer_dir else self.snapshot / "transformer"
        self.text_encoder_dir = Path(text_encoder_dir) if text_encoder_dir else self.snapshot / "text_encoder"
        # A copy's config is what the model is built from: it must be the snapshot's
        # (models.copy_config_problem, third re-review of 0.2.0, P1), checked before CUDA.
        from . import models
        for directory, name in ((self.transformer_dir, "transformer"), (self.text_encoder_dir, "text_encoder")):
            if models._resolved(directory) != models._resolved(self.snapshot / name):
                problem = models.copy_config_problem(self.snapshot, directory, name)
                if problem:
                    raise ValueError(f"the {name} weights in {directory}: config.json {problem}")
        self.options = dict(vram_budget_gib=vram_budget_gib, io=io, ram_cache_gib=ram_cache_gib, slots=slots,
                            staging=staging, resident=resident, cap_allocator=cap_allocator,
                            reserve_mib_per_token=reserve_mib_per_token, reserve_base_mib=reserve_base_mib,
                            overhead_margin_mib=overhead_margin_mib, release_memory=release_memory,
                            prompt_cache_entries=prompt_cache_entries, cache_policy=cache_policy,
                            prompt_cache_dir=str(prompt_cache_dir) if prompt_cache_dir else None,
                            transformer_dir=str(self.transformer_dir), text_encoder_dir=str(self.text_encoder_dir),
                            vae_tiling=vae_tiling, expandable_segments=expandable_segments,
                            **({"compiled": compiled.report()["mode"] + ("+sage" if compiled.sage else "")}
                               if compiled is not None else {}))
        self.compiled = compiled
        self.release_memory = release_memory
        if cache_policy not in ("adaptive", "dit-first", "planned"):
            raise ValueError(cache_policy)
        self.cache_policy = cache_policy
        self.ram_cache_bytes = int(ram_cache_gib * 2**30)
        self.block_seconds = {}  # tokens -> measured seconds of one transformer block
        self.prompt_cache_options = (prompt_cache_entries, prompt_cache_dir)
        if expandable_segments:
            enable_expandable_segments()
        # What close() frees, None until made: the constructor closes what it made when it
        # fails at any point after this (0.2.0's external review 7: an unreadable scheduler
        # file left the pinned staging buffers of a runtime nobody could close).
        self.engine = self.text = self.dit = self.planned_decode = self.planned_encode = None
        self.pipeline = self.img2img_pipeline = self.transformer = self.text_encoder = self.vae = None
        self.text_units, self.dit_step_units, self.refiner_units = [], [], []
        self.image_cache, self.image_key = ImageCache(), None
        try:
            torch.cuda.init()
            torch.empty(1, device="cuda")
            free, total = torch.cuda.mem_get_info()
            self.device_total = total
            # The device memory outside PyTorch's allocator now: this process's context, but also
            # whatever other programs hold. The budget counts only this process's own context, so
            # with a machine profile the calibrated one is given (the planner uses the same).
            self.outside_bytes = total - free - torch.cuda.memory_reserved()
            self.context_bytes = self.outside_bytes if context_bytes is None else int(context_bytes)
            self.cap_allocator = cap_allocator
            self.set_vram_budget(vram_budget_gib)
            self.planned_decode = None  # built with the VAE, for vae_tiling="exact"

            self._build_text_encoder()
            self._build_transformer()
            self._build_vae()
            units = self.text_units + self.dit_step_units + self.refiner_units + [self.dit_base, self.vae_unit,
                                                                             self.vae_encoder_unit]
            if any(u.decodes for u in units):
                compress.kernel()  # compiled and checked here, before any loader thread uses it
            self.dit_cache_need = len(self.dit_step_units) if cache_policy == "dit-first" else 0
            self.cache_plan = self._plan_cache()
            self.engine = Engine(max(u.host_bytes for u in units), io=io, staging_count=staging,
                                 cache_plan=[u.name for u in self.cache_plan])
            self.slots = slots  # the text encoder's streaming slots
            self.dit_slots = slots  # the transformer's (budget.plan may choose fewer, see configure_slots)
            self.resident_override = resident
            self.reserve = (reserve_mib_per_token, reserve_base_mib)
            self.text = None
            self.dit = None
            self.group = None  # during generate_group: {"images", "caption_tokens", "text_pass"}
            self.plans = []
            self.step_cache = None
            if step_cache:
                self.set_step_cache(step_cache)

            tokenizer = Qwen2Tokenizer.from_pretrained(self.snapshot / "tokenizer")
            scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(self.snapshot / "scheduler")
            self.pipeline = ConsumerZImagePipeline(scheduler=scheduler, vae=self.vae,
                                                   text_encoder=self.text_encoder, tokenizer=tokenizer,
                                                   transformer=self.transformer)
            # Image to image: diffusers' own pipeline on the same modules.
            self.img2img_pipeline = ConsumerZImageImg2ImgPipeline(**self.pipeline.components)
        except BaseException:
            try:
                self.close()
            except Exception:  # the constructor's own error is the one to report
                pass
            raise

    def set_vram_budget(self, vram_budget_gib):
        """The whole-device budget for the next images (CUDA context included). Call it
        between images, when the runtime holds no GPU memory."""
        self.options["vram_budget_gib"] = vram_budget_gib
        if vram_budget_gib * 2**30 > self.device_total:
            raise ValueError(f"a VRAM budget of {vram_budget_gib:g} GiB, the GPU has {self.device_total / 2**30:.2f}")
        # budget.allocator_cap, with this runtime's margin (the planner's unless an experiment changes it)
        margin_change = (self.options["overhead_margin_mib"] - budget.OVERHEAD_MARGIN_MIB) * MiB
        self.allocator_cap = budget.allocator_cap(vram_budget_gib, self.context_bytes) - margin_change
        if self.allocator_cap <= 0:
            raise ValueError(f"a VRAM budget of {vram_budget_gib:g} GiB leaves nothing beside the CUDA context")
        self.cap_fraction = self.allocator_cap / self.device_total if self.cap_allocator else None
        if self.cap_allocator:
            torch.cuda.set_per_process_memory_fraction(self.cap_fraction)

    # ---- construction -------------------------------------------------------------

    def _build_text_encoder(self):
        refs = index_directory(self.text_encoder_dir)
        config = Qwen3Config.from_pretrained(self.text_encoder_dir)
        config.num_hidden_layers -= 1  # the last layer only feeds hidden_states[-1]
        config._attn_implementation = "sdpa"
        model = _empty_module(lambda: Qwen3Model(config))
        model.embed_tokens = RowEmbedding(refs["model.embed_tokens.weight"])
        model.norm = torch.nn.Identity()
        _buffers_to_cuda(model)
        self.text_units = []
        for index, layer in enumerate(model.layers):
            names = {name: refs[f"model.layers.{index}.{name}"] for name, _ in layer.named_parameters()}
            unit = Unit(f"text.layers.{index}", layer, names, scales=_scales(refs, f"model.layers.{index}.", names))
            self._hook(unit, lambda: self.text)
            self.text_units.append(unit)
        identity = prompt_cache_identity(refs, self.snapshot)
        entries, directory = self.prompt_cache_options
        cache = PromptCache(identity, entries, directory) if entries > 0 or directory else None
        self.text_encoder = StreamedTextEncoder(self, model, cache)

    def _build_transformer(self):
        refs = index_directory(self.transformer_dir)
        config = ZImageTransformer2DModel.load_config(self.transformer_dir)
        model = _empty_module(lambda: ZImageTransformer2DModel.from_config(config))
        blocks = [(f"noise_refiner.{i}", m) for i, m in enumerate(model.noise_refiner)]
        blocks += [(f"layers.{i}", m) for i, m in enumerate(model.layers)]
        if self.compiled is not None:
            self.compiled.prepare([block for _, block in blocks] + list(model.context_refiner))
        self.dit_step_units = []
        for prefix, block in blocks:
            names = {name: refs[f"{prefix}.{name}"] for name, _ in block.named_parameters()}
            unit = Unit(f"dit.{prefix}", block, names, scales=_scales(refs, f"{prefix}.", names))
            self._hook(unit, lambda: self.dit)
            self.dit_step_units.append(unit)
        if self.compiled is not None:
            self.compiled.install([block for _, block in blocks] + list(model.context_refiner))
        self.refiner_units = []
        refiners = []
        for i, block in enumerate(model.context_refiner):
            names = {name: refs[f"context_refiner.{i}.{name}"] for name, _ in block.named_parameters()}
            unit = Unit(f"dit.context_refiner.{i}", block, names,
                        scales=_scales(refs, f"context_refiner.{i}.", names))
            self._hook(unit, lambda: self.dit)
            self.refiner_units.append(unit)
            refiners.append(CachedRefiner(block))
        model.context_refiner = torch.nn.ModuleList(refiners)
        block_prefixes = ("noise_refiner.", "context_refiner.", "layers.")
        base = {name: refs[name] for name in refs if not name.startswith(block_prefixes)}
        self.dit_base = Unit("dit.base", model, base, partial=True)
        model.register_forward_pre_hook(self._transformer_pre_hook)
        self.refiners = refiners
        self.transformer = model

    def _build_vae(self):
        refs = index_directory(self.snapshot / "vae")
        config = AutoencoderKL.load_config(self.snapshot / "vae")
        model = _empty_module(lambda: StreamedAutoencoderKL.from_config(config))
        model.runtime = self
        decoder = {name: refs[f"decoder.{name}"] for name, _ in model.decoder.named_parameters()}
        self.vae_unit = Unit("vae.decoder", model.decoder, decoder)
        encoder = {name: refs[f"encoder.{name}"] for name, _ in model.encoder.named_parameters()}
        self.vae_encoder_unit = Unit("vae.encoder", model.encoder, encoder)
        self.vae = model

    def _plan_cache(self):
        """Units to keep in pinned RAM, in order of the time they save (``budget.cache_priority``).

        1. ``dit_cache_need`` transformer blocks: as many as it takes for the disk
           reads of the remaining streamed blocks to hide under one step of compute.
           They are taken in the reverse of the order that picks the GPU-resident
           blocks, so the blocks least likely to be resident are cached first.
        2. The blocks read once per image, then the text encoder layers, read once
           per new prompt and always limited by the disk.
        3. With budget left, the other transformer blocks.
        """
        priority = budget.cache_priority(self.dit_step_units, self.refiner_units, self.vae_unit, self.dit_base,
                                         self.text_units, self.dit_cache_need)
        return budget.fill_cache(priority, self.ram_cache_bytes)

    def caption_tokens(self, prompt):
        """Caption tokens the transformer will see for ``prompt``, padded as it pads them."""
        return caption_tokens(self.pipeline.tokenizer, prompt)

    def cached_units(self):
        """Names of the units whose bytes are in the RAM cache now."""
        return set(self.engine.cache)

    def configure_cache(self, ram_cache_bytes, dit_cache_blocks):
        """Set the RAM cache for the next images: its size and the transformer blocks it
        takes first (``budget.plan`` chooses both). Evicted entries are freed; new ones
        are read into the cache when first needed. Turns off the adaptive policy."""
        self.cache_policy = "planned"
        self.ram_cache_bytes = int(ram_cache_bytes)
        self.dit_cache_need = int(dit_cache_blocks)
        self.cache_plan = self._plan_cache()
        self.engine.set_cache_plan([u.name for u in self.cache_plan])

    def configure_slots(self, slots):
        """The transformer's streaming slots for the next images (``budget.plan`` chooses
        them). Fewer slots leave room for more resident blocks; the bits do not change."""
        if int(slots) < 1:
            raise ValueError(f"at least one streaming slot, not {slots}")
        self.dit_slots = int(slots)

    def set_step_cache(self, steps, noise_refiners=False):
        """The step cache for the next images (performance mode only, not exact;
        ``StepCache``): the 1-based steps that skip the main layers, and with
        ``noise_refiners`` the noise refiners too. Empty or None: every step runs in full,
        as without it. The blocks are wrapped the first time; after that, with no steps,
        the wrappers only call the blocks."""
        if not steps:
            self.step_cache = None
            self.options.pop("step_cache", None)
            return
        cache = StepCache(steps, noise_refiners)
        if not isinstance(self.transformer.layers[0], StepCachedBlock):
            install_step_cache(self.transformer, lambda: self.step_cache)
        self.step_cache = cache
        self.options["step_cache"] = cache.report()

    def _step_units(self, step):
        """The streamed transformer blocks that the 1-based ``step`` runs: none of the
        stacks the step cache skips."""
        cache = self.step_cache
        if cache is None or step not in cache.steps:
            return self.dit["streamed"]
        return [u for u in self.dit["streamed"]
                if not cache.skips("noise_refiner" if u.name.startswith("dit.noise_refiner.") else "layers", step)]

    def _estimate_block_seconds(self, tokens):
        if not self.block_seconds:
            return None
        measured = min(self.block_seconds, key=lambda t: abs(t - tokens))
        # Linear in tokens: underestimates the attention share for fewer tokens,
        # which errs towards caching more.
        return self.block_seconds[measured] * tokens / measured

    def _update_cache_need(self, tokens, resident_count):
        """Raise the number of cached transformer blocks if this resolution needs more."""
        if self.cache_policy != "adaptive" or self.ram_cache_bytes <= 0:
            return None
        block = self._estimate_block_seconds(tokens)
        bandwidth = self.engine.reader.bandwidth()
        if block is None or bandwidth is None:
            return None
        count = len(self.dit_step_units)
        unit_bytes = max(u.host_bytes for u in self.dit_step_units)
        hidden = int(0.85 * count * block * bandwidth // unit_bytes)  # disk blocks one step can hide
        need = max(0, count - resident_count - hidden)
        if need > self.dit_cache_need:
            self.dit_cache_need = need
            torch.cuda.synchronize()
            self.cache_plan = self._plan_cache()
            self.engine.set_cache_plan([u.name for u in self.cache_plan])
        return {"block_ms": round(block * 1000, 2), "disk_GBps": round(bandwidth / 1e9, 2), "need": need}

    def _empty_cache(self):
        if self.release_memory:
            torch.cuda.empty_cache()

    def _hook(self, unit, phase):
        # In a group (docs/multi-image.md) each image hands the turn on before every
        # unit, so a unit runs for all the images before the next one runs for any: a
        # streamed unit is acquired by the first image that runs it and released
        # after the last ("held" counts the images still to run it).
        def pre(module, args):
            current = phase()
            if current is None:
                return
            if group.current() is not None and "held" in current:
                group.current().pass_turn()
                if unit not in current["resident"]:
                    if unit not in current["held"]:
                        current["stream"].acquire(unit)
                        current["held"][unit] = current["participants"]
                    return
            elif unit not in current["resident"]:
                current["stream"].acquire(unit)
                return
            if unit in current.get("arriving", ()):  # its first use: the loader brings it
                current["arriving"].discard(unit)
                current["resident_buffers"][unit] = current["stream"].arrive(unit)
                if not unit.quantized:
                    unit.bind(current["resident_buffers"][unit])
            if current.get("timing_unit") is unit and current["step"] == current.get("timing_step", 1):
                current["timing"][0].record()
            if unit.quantized:  # its FP8 bytes stay, dequantized at each use
                unit.bind(current["resident_buffers"][unit], current["stream"].work)

        def post(module, args, output):
            current = phase()
            if current is None:
                return
            if unit not in current["resident"]:
                if group.current() is not None and "held" in current:
                    current["held"][unit] -= 1
                    if current["held"][unit]:
                        return
                    del current["held"][unit]
                current["stream"].release(unit)
                return
            if unit.quantized:
                unit.unbind()
            if current.get("timing_unit") is unit and current["step"] == current.get("timing_step", 1):
                current["timing"][1].record()

        unit.module.register_forward_pre_hook(pre)
        unit.module.register_forward_hook(post)

    # ---- phases ---------------------------------------------------------------------

    @contextmanager
    def text_phase(self):
        worker = group.current()
        if worker is not None and self.group is not None:
            # A group's prompts: one pass over the layers, each layer runs every prompt
            # that is not cached yet, in turn (docs/multi-image.md).
            if not self.group.get("text_pass"):
                raise RuntimeError("a prompt of the group was not encoded before its images")
            participants = worker.barrier("text")
            if self.text is None:
                self._open_text(len(participants))
                self.text.update(held={}, participants=len(participants), remaining=len(participants))
            try:
                yield
            finally:
                self.text["remaining"] -= 1
                if not self.text["remaining"]:
                    self._close_text()
            return
        self._open_text()
        try:
            yield
        finally:
            self._close_text()

    def _open_text(self, prompts=1):
        started = time.monotonic()
        unit_bytes = max(u.slot_bytes for u in self.text_units)  # no resident layers: all slots
        work_bytes = max(u.work_bytes for u in self.text_units) + max(u.dequant_temp_bytes for u in self.text_units)
        slots = budget.text_slots(self.allocator_cap - torch.cuda.memory_allocated() - budget.text_group_reserve(prompts),
                                  unit_bytes, work_bytes, self.slots)
        if slots == 0:
            raise RuntimeError(f"the VRAM budget leaves {self.allocator_cap // MiB} MiB, too little for one "
                               f"text encoder layer ({unit_bytes // MiB} MiB)")
        work = _work_buffer(self.text_units)  # before the loader thread starts: it may run out of memory
        stream = StreamPhase(self.engine, self.text_units, slots)
        stream.work = work
        self.text = {"stream": stream, "resident": set(), "started": started, "prompts": prompts}
        stream.extend(self.text_units)

    def _close_text(self):
        text, self.text = self.text, None
        try:
            text["stream"].close()
        finally:
            self._empty_cache()
            record = {"phase": "text", "seconds": round(time.monotonic() - text["started"], 3)}
            if text["prompts"] > 1:
                record["prompts"] = text["prompts"]
            self.plans.append(record)

    def activation_reserve(self, tokens):
        per_token, base = self.reserve
        return budget.activation_reserve(tokens, per_token, base)

    def _transformer_pre_hook(self, module, args):
        x, t, captions = args[:3]
        # Within one transformer phase the context refiner may reuse its output; it
        # still checks that its inputs are bitwise identical to the stored ones.
        reuse = self.dit is not None
        for refiner in self.refiners:
            refiner.allow_reuse = reuse
        if self.dit is None:
            self._begin_transformer(x, captions)
            self.dit["stream"].extend(self.dit["order"])  # the residents too: they arrive during this step
        else:
            # A group calls the transformer once per image and step, the images of a
            # step one after the other: the first call of each step plans its loads.
            self.dit["calls"] += 1
            if self.dit["calls"] % self.dit["participants"]:
                return
            self.dit["step"] += 1
        if self.step_cache is not None:
            self.step_cache.step = self.dit["step"] + 1
            # Prefetch the next step: the blocks it runs (none that the step cache skips).
            self.dit["stream"].extend(self._step_units(self.dit["step"] + 2))
            return
        # Prefetch the next step: the same blocks, without the context refiner.
        self.dit["stream"].extend(self.dit["streamed"])

    def _begin_transformer(self, x, captions):
        started = time.monotonic()
        # The text phase empties the allocator's cache while the encoder's outputs are
        # still alive; freed later, they leave reserved, fragmented blocks (190 MiB on the
        # laptop at 1024x1024) that the transformer, at the announced minimum, cannot spare.
        self._empty_cache()
        # Padded as diffusers pads them (budget.dit_tokens): 272x272 is 289 patches, 320 tokens.
        image_tokens = sum(-(-(int(xi.shape[-1] * xi.shape[-2]) // 4) // 32) * 32 for xi in x)
        caption_tokens = sum(-(-len(c) // 32) * 32 for c in captions)
        images = 1
        if self.group is not None and group.current() is not None:
            # The longest caption of the group; the other images wait between blocks
            # with their state (budget.group_reserve).
            images = self.group["images"]
            caption_tokens = max(caption_tokens, self.group["caption_tokens"])
            if images > 1 and self.step_cache is not None and self.step_cache.steps:
                # Its residual is one per stack, not per image of a group.
                raise RuntimeError("the step cache runs one image at a time, not a group")
        tokens = image_tokens + caption_tokens
        units = self.dit_step_units + self.refiner_units
        unit_bytes = max(u.device_bytes for u in units)
        # FP8 profile: the shared bf16 work buffer and the largest dequantization temporary.
        work_bytes = max(u.work_bytes for u in units) + max(u.dequant_temp_bytes for u in units)
        # Compressed weights: each slot is longer than a resident block by its packed region.
        work_bytes += self.dit_slots * (max(u.slot_bytes for u in units) - unit_bytes)
        # A tight budget (large images, small VRAM) streams through fewer slots and
        # keeps fewer blocks resident: slower, but the results are the same.
        count = len(self.dit_step_units)
        layout = budget.transformer_layout(self.allocator_cap, tokens, self.dit_base.device_bytes, unit_bytes,
                                           work_bytes, count, slots=self.dit_slots, resident=self.resident_override,
                                           reserve=lambda t: self.activation_reserve(t) + budget.group_reserve(t, images)
                                           + budget.step_cache_reserve(t, self.step_cache.steps if self.step_cache
                                                                       else ())
                                           + budget.compiled_reserve(t, self.compiled is not None))
        slots, resident_count = layout["slots"], layout["resident"]
        # Spread the resident blocks so streamed loads overlap resident computation.
        # The order is fixed, so fewer residents are always a subset of more.
        resident = {self.dit_step_units[i] for i in spread_order(count)[:resident_count]}
        cache_estimate = self._update_cache_need(tokens, resident_count)
        for refiner in self.refiners:
            refiner.clear()
        streamed = [u for u in self.dit_step_units if u not in resident]
        stream = None
        try:
            buffers = [self.engine.load_resident(self.dit_base)]
            work = _work_buffer(units)  # before the loader thread starts: it may run out of memory
            stream = StreamPhase(self.engine, streamed + self.refiner_units, slots,
                                 residents=[u for u in self.dit_step_units if u in resident])
            stream.work = work
            # First step: noise refiners, then the context refiners, then the layers.
            order = self.dit_step_units[:2] + self.refiner_units + self.dit_step_units[2:]
            # One resident block is timed at step 1: pure compute, no weight transfer.
            timing_unit = next((u for u in self.dit_step_units if u in resident), None)
            self.dit = {"stream": stream, "resident": resident, "buffers": buffers, "streamed": streamed,
                        "resident_buffers": {}, "arriving": set(resident),
                        "order": order, "started": started, "step": 0, "tokens": tokens,
                        "timing_unit": timing_unit, "calls": 0, "participants": images,
                        "timing": (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))}
        except BaseException:
            # The phase is not published in self.dit yet, so nothing else would stop its
            # loader thread or free its slots (external review 0.2.0, item 2).
            self._abandon_transformer_start(stream, resident)
            raise
        if images > 1:
            self.dit["held"] = {}
        if self.step_cache is not None:
            self.step_cache.reset()
            self.step_cache.step = 1
            # The timed block runs at the first step after the first that does not skip it.
            if timing_unit is not None:
                stack = "noise_refiner" if timing_unit.name.startswith("dit.noise_refiner.") else "layers"
                self.dit["timing_step"] = next(s for s in range(1, max(self.step_cache.steps) + 1)
                                             if not self.step_cache.skips(stack, s + 1))
        self.plans.append({"phase": "transformer", "tokens": tokens, "slots": slots, "resident_blocks": len(resident),
                           "resident_names": sorted(u.name for u in resident),
                           "allocator_cap_MiB": self.allocator_cap // MiB,
                           "activation_reserve_MiB": (self.activation_reserve(tokens) + budget.step_cache_reserve(
                               tokens, self.step_cache.steps if self.step_cache else ())
                                                      + budget.compiled_reserve(tokens, self.compiled is not None)) // MiB,
                           "load_seconds": round(time.monotonic() - started, 3),
                           "cache_estimate": cache_estimate, "dit_cache_need": self.dit_cache_need,
                           **({"images": images} if images > 1 else {})})
        self.dit["record"] = self.plans[-1]

    def _abandon_transformer_start(self, stream, resident):
        """After an error while a transformer phase was being set up: stop its loader
        thread, give its slots back and unbind what was bound, so the next image of the
        process starts from a clean state."""
        if stream is not None:
            try:
                stream.close()  # stops and joins the loader, then drops the slots
            except BaseException:
                stream.stop()  # a CUDA error in the synchronize: the thread still stops
                stream.slots.clear()
                stream.free.clear()
        for unit in resident:
            unit.unbind()
        self.dit_base.unbind()
        self._empty_cache()

    def _end_transformer(self):
        if self.dit is None:
            return
        self.dit["stream"].close()  # synchronizes
        record = self.dit["record"]  # in a group, other images' records may follow it
        if self.dit["timing_unit"] is not None and self.dit["step"] >= self.dit.get("timing_step", 1):
            start, end = self.dit["timing"]
            self.block_seconds[self.dit["tokens"]] = start.elapsed_time(end) / 1000
            record["block_ms_measured"] = round(start.elapsed_time(end), 2)
        for unit in self.dit["resident"]:
            unit.unbind()
        self.dit_base.unbind()
        for refiner in self.refiners:
            record.setdefault("refiner_hits", 0)
            record["refiner_hits"] += refiner.hits
            refiner.hits = 0
            refiner.clear()
        if self.step_cache is not None:
            record["step_cache"] = {**self.step_cache.report(), "stacks_skipped": self.step_cache.skipped}
            self.step_cache.reset()
        record["seconds"] = round(time.monotonic() - self.dit["started"], 3)
        self.dit = None
        self._empty_cache()

    @contextmanager
    def input_image(self, key):
        """The image-to-image calls inside encode the input image ``key``: its pixels'
        SHA-256 and size, which is all the encoder's output depends on."""
        self.image_key = key
        try:
            yield
        finally:
            self.image_key = None

    def encode_exact(self, pixels):
        """The VAE encoder on ``pixels``, planned as the exact decode is (``decode.py``):
        the original's bits under any budget. It runs before the transformer, with the
        VRAM to itself. The output of an image encoded before (``input_image``) is reused;
        the pipeline draws the seeded sample from it as from a new one."""
        key = self.image_key
        kept = self.image_cache.get(key) if key is not None else None
        if kept is not None:
            self.plans.append({"phase": "vae_encode", "image_cache": "memory", "seconds": 0.0})
            return kept.to(pixels.device)
        result = self._encode_image(pixels)
        if key is not None:
            self.image_cache.put(key, result)
        return result

    def _vae_limit(self, weights, tensor):
        """The planner's limit for this call (``budget.vae_limit``), or what is free when that is less."""
        images = self.group["images"] if self.group is not None else 1
        return min(budget.vae_limit(self.allocator_cap, weights, tensor.nbytes, images),
                   max(0, self.allocator_cap - torch.cuda.memory_allocated()))

    def _encode_image(self, pixels):
        started = time.monotonic()
        buffer = self.engine.load_resident(self.vae_encoder_unit)
        record = {"phase": "vae_encode"}
        try:
            limit = self._vae_limit(budget.module_bytes(self.vae.encoder), pixels)
            if self.planned_encode is None:
                self.planned_encode = PlannedEncode(self.vae.encoder)
            self.planned_encode.cap_fraction = self.cap_fraction
            result = self.planned_encode(pixels, limit)
            record["device_limit_MiB"] = limit // MiB
            record.update({key.replace("_bytes", "_MiB"): value // MiB if key.endswith("_bytes") else value
                           for key, value in self.planned_encode.report().items()})
            return result
        finally:
            self.vae_encoder_unit.unbind()
            del buffer
            self._empty_cache()
            record["seconds"] = round(time.monotonic() - started, 3)
            self.plans.append(record)

    @contextmanager
    def decode_phase(self, latents):
        worker = group.current()
        if worker is not None and self.group is not None:
            # The transformer phase ends when every image of the group is done with it;
            # then the images decode one after the other.
            worker.barrier("decode")
        self._end_transformer()
        started = time.monotonic()
        pixels = latents.shape[0] * latents.shape[-2] * latents.shape[-1] * 64
        estimate = int(VAE_BYTES_PER_PIXEL * pixels)
        available = self.allocator_cap - self.vae_unit.device_bytes - 256 * MiB
        too_large = estimate > VAE_TRY_FULL_FACTOR * available
        exact = self.vae_tiling == "exact"
        tiles = self.vae_tiling == "tiles"
        tiled = self.vae_tiling == "on" or (self.vae_tiling == "auto" and too_large) or tiles
        if tiled:
            self.vae.enable_tiling()
        else:
            self.vae.disable_tiling()
        buffer = self.engine.load_resident(self.vae_unit)
        record = {"phase": "vae", "estimate_MiB": estimate // MiB, "tiled": tiled, "exact": exact, "tiles": tiles}
        try:
            yield record
        finally:
            self.vae_unit.unbind()
            del buffer
            self._empty_cache()
            record["tiled"] = record.get("tile_count", 0) > 1 if tiles else bool(self.vae.use_tiling)
            record["seconds"] = round(time.monotonic() - started, 3)
            self.plans.append(record)

    def decode_exact(self, latents, record):
        """The full-frame decode planned operation by operation (``decode.py``), with
        the VRAM the budget leaves: the original's bits under any budget."""
        limit = self._vae_limit(self.vae_unit.device_bytes, latents)
        if self.planned_decode is None:
            self.planned_decode = PlannedDecode(self.vae.decoder)
        self.planned_decode.cap_fraction = self.cap_fraction
        result = self.planned_decode(latents, limit)
        record["device_limit_MiB"] = limit // MiB
        record.update({key.replace("_bytes", "_MiB"): value // MiB if key.endswith("_bytes") else value
                       for key, value in self.planned_decode.report().items()})
        return result

    def decode_tiles(self, decode, record):
        """Run ``decode`` (diffusers' decode with tiling enabled) with every call of the
        decoder, one per tile or the full frame, made by the planned decode with the
        VRAM left at that moment. Each tile's result equals ``decoder(tile)`` bit for
        bit, so the image is diffusers' tiled decode."""
        if self.planned_decode is None:
            self.planned_decode = PlannedDecode(self.vae.decoder)
        self.planned_decode.cap_fraction = self.cap_fraction
        decoder, reports, limits = self.vae.decoder, [], []

        def forward(z, *args, **kwargs):
            limit = max(0, self.allocator_cap - torch.cuda.memory_allocated())
            out = self.planned_decode(z, limit)
            reports.append(self.planned_decode.report())
            limits.append(limit)
            return out

        decoder.forward = forward
        try:
            result = decode()
        finally:
            del decoder.forward
        record["tile_count"] = len(reports)
        record["device_limit_MiB"] = min(limits) // MiB
        record.update({key.replace("_bytes", "_MiB"): value // MiB if key.endswith("_bytes") else value
                       for key, value in combine_reports(reports).items()})
        return result

    def image_pipeline(self):
        """A pipeline of its own for one image of a group: the same modules, its own
        scheduler (the pipeline keeps the state of its denoising loop)."""
        pipe = ConsumerZImagePipeline(scheduler=copy.deepcopy(self.pipeline.scheduler), vae=self.vae,
                                      text_encoder=self.text_encoder, tokenizer=self.pipeline.tokenizer,
                                      transformer=self.transformer)
        pipe.set_progress_bar_config(**getattr(self.pipeline, "_progress_bar_config", {}))
        return pipe

    def generate_group(self, prompts, jobs):
        """Run ``jobs`` as one group of images of the same size (docs/multi-image.md).

        ``jobs[i](pipeline)`` makes one image of ``prompts[i]`` by calling the
        pipeline it is given exactly as it would call ``self.pipeline`` (one prompt,
        its own generator); returns the jobs' results in order. The distinct prompts
        are first encoded in one pass over the text encoder (each layer runs every
        prompt not cached, in turn); then every image runs in its own thread, block by
        block one image after the other (``group.py``): each streamed block is read
        once per step for the whole group. Nothing is batched, so every image is the
        one its job makes alone. A failure or a cancel in one image stops the group;
        the first error is raised and the runtime is ready for the next image."""
        if len(prompts) != len(jobs):
            raise ValueError("one prompt per job")
        if len(jobs) == 1:
            return [jobs[0](self.pipeline)]
        if self.step_cache is not None:
            raise NotImplementedError("the step cache runs one image at a time")
        captions = max(self.caption_tokens(prompt) for prompt in prompts)
        self.group = {"images": len(jobs), "caption_tokens": captions, "text_pass": True}
        self.text_encoder.memo = {}
        try:
            distinct = list(dict.fromkeys(prompts))

            def encode(prompt):
                return lambda: self.pipeline.encode_prompt(prompt=prompt, device=torch.device("cuda"),
                                                           do_classifier_free_guidance=False)

            group.run([encode(prompt) for prompt in distinct], tags=[("prompt", p) for p in distinct],
                      wrap=torch.inference_mode)
            self.group["text_pass"] = False
            pipelines = [self.image_pipeline() for _ in jobs]
            return group.run([lambda job=job, pipe=pipe: job(pipe) for job, pipe in zip(jobs, pipelines)],
                             wrap=torch.inference_mode)
        except BaseException:
            self._end_group_phases()
            raise
        finally:
            self.group = None
            self.text_encoder.memo = None

    def _end_group_phases(self):
        """After a failed group: close the phase it stopped in."""
        if self.text is not None:
            self.text["remaining"] = 1
            try:
                self._close_text()
            except Exception:
                self.text = None
        if self.dit is not None:
            self._end_transformer()

    def abort(self):
        """After an image stopped by an exception in the denoising loop (a cancel from
        ``callback_on_step_end``, out of memory): end the transformer phase, so the
        runtime is ready for the next image. The text and decode phases end themselves."""
        if self.dit is not None:
            self._end_transformer()
        self.plans = []

    def stop_loaders(self):
        """Stop and wait for the weight loader threads of the phases that are open."""
        for phase in (self.text, self.dit):
            if phase is not None:
                phase["stream"].stop()

    def close(self):
        """Free what the runtime holds (RAM cache, staging buffers, GPU memory), so that
        another runtime, with other weights, can be built in the same process. Also after a
        failure in the middle of a phase: its loader thread is stopped before anything it
        uses is freed."""
        self.stop_loaders()
        try:
            if self.dit is not None:
                self._end_transformer()
        except Exception:
            pass  # the state of a failed phase; what follows frees it anyway
        self.dit = self.text = None
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        if self.engine is not None:  # None: the constructor failed before the staging
            self.engine.set_cache_plan([])
            self.engine.close()
        for planned in (self.planned_decode, self.planned_encode):
            if planned is not None:
                planned.host.clear()
        self.planned_decode = self.planned_encode = None
        self.image_cache.memory.clear()
        self.pipeline = self.img2img_pipeline = self.transformer = self.text_encoder = self.vae = None
        self.text_units = self.dit_step_units = self.refiner_units = []
        torch.cuda.empty_cache()

    def take_report(self):
        report = {"options": self.options, "context_MiB": self.context_bytes // MiB,
                  "allocator_cap_MiB": self.allocator_cap // MiB, "phases": self.plans,
                  "io": self.engine.stats.as_dict(), "ram_cache_MiB": self.engine.cache_bytes // MiB,
                  "ram_cache_plan": {"units": len(self.cache_plan),
                                     "MiB": sum(u.host_bytes for u in self.cache_plan) // MiB,
                                     "dit_blocks": sum(u in self.cache_plan for u in self.dit_step_units),
                                     "text_layers": sum(u in self.cache_plan for u in self.text_units)}}
        if self.compiled is not None:
            report["compiled"] = self.compiled.report()
        self.plans = []
        self.engine.stats = type(self.engine.stats)()
        return report
