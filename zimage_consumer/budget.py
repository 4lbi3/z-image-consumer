"""From a VRAM and a RAM budget to a runtime configuration, with its time and memory.

The planner answers, before anything runs: with this much VRAM and RAM, at this
resolution, which configuration does the runtime use (blocks resident on the
GPU, streaming slots, weights cached in RAM), how much memory does the process
take at its peak, and how long does an image take. If the request does not fit,
it says why and how much it would need.

Three inputs:

- the **inventory** of the weights: the size of every unit the runtime streams,
  read from the safetensors headers (``Inventory.from_snapshot``);
- the **machine profile**: what differs between computers, measured once by
  ``tools/calibrate.py`` (disk and PCIe speed, CUDA context, compute time of a
  transformer block, process RAM without caches, VAE decode);
- the **request**: budgets, resolution, mode.

The configuration rules are the runtime's own (``transformer_layout``,
``cache_priority``): the runtime calls the same functions, so what the planner
predicts is what runs. In the exact mode none of the choices changes the bits of
the result: they only decide where weights wait and in what order they are copied.

The performance mode also chooses a *profile*: the transformer in bf16, in FP8
(``tools/convert_fp8.py``) or in ConvRot int8 run by compiled blocks (docs/convrot.md),
the text encoder in bf16 or FP8, the step cache (step 7 reuses the residual of step 6,
docs/step-cache.md), the VAE decode full frame or in tiles. These change the image. A
profile that loses more is taken only when it saves enough time (``LOSS_PRICE``) or
when nothing else fits. ConvRot's compiled blocks are one graph for every token count
(``compile_keys``), compiled once in a process (``Machine.compile_s``, or
``compile_cached_s`` from the inductor's cache on disk): the first ConvRot image of a
process pays for it, whatever its size and prompt (docs/performance.md).

Both modes also choose between the bf16 weights and their compressed copy
(``tools/convert_lossless.py``, docs/compression.md) when it is there: exact, so the
choice costs nothing but time. Compressed units are read and copied in about two
thirds of the bytes, are decoded on the GPU after their copy, and need a longer
streaming slot (``Item.slot_bytes``).

Times come from a simulation of the streaming pipeline (``simulate``), event by
event: a loader thread reading units from disk or from the RAM cache into two
pinned staging buffers, a copy stream filling a few GPU slots, the compute stream
running the blocks in order. The waits that matter (a slot still in use, a
staging buffer not yet copied, the disk) are the runtime's.
"""

from dataclasses import asdict, dataclass, field, replace
import functools
import json
import math
import os
from pathlib import Path
import sys

import torch

from .streaming import DEVICE_ALIGN, FILE_ALIGN, MERGE_GAP, spread_order
from .weights import gather_packed, index_directory

GiB = 2**30
MiB = 2**20

# Runtime defaults that the plan depends on (see ConsumerRuntime).
OVERHEAD_MARGIN_MIB = 384
RESERVE_MIB_PER_TOKEN = 0.14
RESERVE_BASE_MIB = 160
SLOTS = 3  # the most streaming slots the planner gives the transformer (the text encoder always has these)
STAGING = 2
# Fewer transformer slots leave room for more resident blocks, but loads overlap compute
# less. The planner takes fewer only when they are predicted faster by this much
# (relative, seconds): the step with fewer slots is the less certain prediction.
SLOT_MARGIN = (0.02, 0.2)
STEPS = 8
CAPTION_TOKENS = 128  # when the prompt is not known: a typical prompt, padded to 32
PROMPT_CACHE_BYTES = 3 * MiB  # one entry of the prompt cache (layer-34 output, 512 tokens at most)
PROMPT_CACHE_ENTRIES = 16  # the runtime's default; every entry is counted in the RAM peak
SEQ_MULTI_OF = 32  # diffusers pads the image and the caption tokens to a multiple of this
RAM_MARGIN = 256 * MiB  # transient host memory: image post-processing, PNG, Python
# RAM the warm-up of ConvRot's graph keeps (inductor, Triton and the graph's kernels
# loaded): 410 MiB on the VAST (2026-12-08), rounded up (Engine._admit_warm_up).
WARM_UP_RAM = 512 * MiB
# Performance mode: how much each deviation from the original changes the image
# (docs/performance.md). The tiled decode changes only the borders between tiles
# (about 42 dB); FP8 weights, of the transformer or of the text encoder alike, make a
# variant of the image (about 24 dB); both FP8 lose a little more than either.
# ConvRot (int8 with rotations, compiled): 26.7 dB / SSIM 0.930 from exact over 8 items,
# against FP8's 23.7 dB / 0.870: between the two, nearer FP8 in PSNR, so 3. The step
# cache, skip 7, alone: 33.7 dB (above the natural variation's 32), so 1, as the tiles.
# The losses add up, but for FP8 in both: the text encoder then moves an image that is
# already FP8's by 0.4 dB, so ``two_weights`` more than one. Beside ConvRot it costs
# 2.6 dB (27.0 to 24.4 over 14 images, docs/performance.md), so its loss counts in full.
LOSS = {"tiles": 1, "fp8": 4, "convrot": 3, "two_weights": 1, "step_cache": 1}
# The price of one unit of loss: a profile is scored as its time times
# (1 + relative * loss) plus seconds * loss, and the lowest score wins. So a tiled
# decode must save 2.5% + 0.5 s, FP8 10% + 2 s, against the exact profile.
LOSS_PRICE = (0.025, 0.5)  # relative, seconds
# The step cache: the 1-based steps whose 30 main layers reuse the residual of the last
# full step (docs/convrot-step-cache.md: skip 7 is the one worth offering).
STEP_CACHE_STEPS = (7,)
# What the step cache holds on the GPU beside the activations, per token of the main
# layers (3840 channels; the noise refiners never skip, so nothing of theirs is kept): on
# the full step before a skipped one, the stack's bf16 input kept through the step (2
# bytes), then the two float32 copies made when its residual is computed and the residual
# itself (4 + 4 + 4); on a skipped step the residual (4), the input and the output in
# float32 (4 + 4) and the output in bf16 (2). At most 14 bytes either way: 220 MiB at
# 1024². The residual is computed only where a skip follows, and freed after the last
# skip that uses it (runtime.StepCachedBlock).
STEP_CACHE_BYTES_PER_TOKEN = 3840 * 14
# ConvRot's compiled block against the profile's eager bf16 block when the machine
# profile has not measured it (tools/calibrate.py needs Triton and the ConvRot weights):
# 45 ms against 94.5 ms at 4224 tokens on the laptop (docs/convrot.md).
CONVROT_BLOCK_RATIO = 0.48
# Compiled blocks (ConvRot) need more room than their activations: the graphs' buffers
# differ in size from block to block and image to image, and the allocator's free
# segments fragment. On the laptop, at 1024² with the step cache, 150-250 MiB stayed
# reserved but unallocated, and the second 1024² image after a wide one ran out of
# memory with the eager activation reserve alone (docs/performance.md#memory).
COMPILED_RESERVE_MIB_PER_TOKEN = 0.06
# The compile serves every later ConvRot image in the process (and in later processes,
# from the inductor's cache on disk): the ranking charges this share of it to the image
# that pays it; the predicted time counts all of it.
COMPILE_SHARE = 0.25
# So does a change from other weights to ConvRot's: the images after it find them loaded.
# Counted in full, an image of few steps (image to image) never paid for it, and neither
# did any of the images after it: the performance mode stayed on the exact weights, 21 s
# an image instead of 14 (docs/img2img.md). The way back counts in full, so that images of
# different sizes do not change the weights to and fro.
SWITCH_SHARE = 0.25
# The one graph of ConvRot's compiled blocks: its token dimension is dynamic
# (compiled.CompiledBlocks, ``dynamic=True``), so every size and caption length runs it.
# 0.2.0 before its prompt fix compiled one graph per token count, keyed by that count;
# such integer keys in a record of compiled graphs are no longer this graph.
COMPILED_GRAPH = "blocks-dynamic"


# Image to image: the VAE encode's time in VRAM against the decode's (docs/img2img.md).
ENCODE_DECODE_RATIO = 0.6
VAE_LIVE = 16 * MiB  # see vae_live


def _round_up(value, multiple):
    return (value + multiple - 1) // multiple * multiple


# ---- rules shared with the runtime ---------------------------------------------------


def activation_reserve(tokens, per_token_mib=RESERVE_MIB_PER_TOKEN, base_mib=RESERVE_BASE_MIB):
    """Device bytes kept free for the transformer's activations."""
    return int((per_token_mib * tokens + base_mib) * MiB)


def step_cache_reserve(tokens, steps=STEP_CACHE_STEPS):
    """Device bytes the step cache holds beside the activations (none without it)."""
    return STEP_CACHE_BYTES_PER_TOKEN * tokens if steps else 0


def compiled_reserve(tokens, compiled):
    """Device bytes kept free beside the activations when the blocks are compiled."""
    return int(COMPILED_RESERVE_MIB_PER_TOKEN * tokens * MiB) if compiled else 0


def compile_keys(width, height, caption_tokens=CAPTION_TOKENS):
    """The graphs ConvRot's compiled blocks need for one image: the same one for every
    size and caption length. All blocks share one compiled function, and its token
    dimension is dynamic (from ``compiled.MIN_ROWS`` to ``compiled.MAX_TOKENS``): the noise
    refiners on the image tokens and the main layers on the image and caption tokens run
    the same graph. The arguments stay for the callers (and to say what does not matter)."""
    return {COMPILED_GRAPH}


TEXT_RESERVE = 192 * MiB  # text encoder activations and its 36 kept hidden states, prompts up to 512 tokens

# Groups of images (docs/multi-image.md): what each image of a group holds on the GPU
# while the others run a block. Transformer: between two blocks, the image tokens after
# the noise refiners, the caption after the context refiners and the unified sequence,
# each with its RoPE table (complex64, 128 dimensions): 7680 + 512 bytes per token,
# about twice the sequence. Text encoder: a prompt padded to 512 tokens keeps its 36
# hidden states (512 x 2560 x 2 bytes each, 90 MiB) until its last layer. Each image's
# thread also has its own cuBLAS workspace (8.1 MiB on sm_86).
IMAGE_STATE_BYTES_PER_TOKEN = 2 * (7680 + 512)
IMAGE_THREAD_BYTES = 16 * MiB
TEXT_STATE_BYTES = 96 * MiB
MAX_GROUP = 8  # the largest group the planner proposes


def group_reserve(tokens, images):
    """Device bytes the other images of a group hold beside the one that runs a block."""
    if images <= 1:
        return 0
    return (images - 1) * IMAGE_STATE_BYTES_PER_TOKEN * tokens + images * IMAGE_THREAD_BYTES


def text_group_reserve(prompts):
    """The same for the text encoder: the other prompts' kept hidden states."""
    return max(0, prompts - 1) * TEXT_STATE_BYTES + (prompts * IMAGE_THREAD_BYTES if prompts > 1 else 0)


def allocator_cap(vram_gib, context_bytes):
    """What PyTorch's allocator may hold under a whole-process VRAM budget.

    The planner and ``ConsumerRuntime`` both use this, with the same ``context_bytes``: the
    process's own CUDA context as calibrated (``Machine.context_bytes``). VRAM that other
    programs use is not part of this process's budget; whether the budget is free at all
    is checked separately (``Engine.plan``)."""
    return int(vram_gib * GiB) - context_bytes - OVERHEAD_MARGIN_MIB * MiB


def text_slots(cap, unit_bytes, work_bytes, slots=SLOTS):
    """Streaming slots of the text encoder under an allocator cap (0: not even one fits)."""
    return int(max(0, min(slots, (cap - work_bytes - TEXT_RESERVE) // unit_bytes)))


def transformer_layout(cap, tokens, base_bytes, unit_bytes, work_bytes, count, slots=SLOTS, resident=None,
                       reserve=activation_reserve):
    """Streaming slots and resident blocks of the transformer under an allocator cap.

    A tight budget (large images, little VRAM) streams through fewer slots: slower,
    since loads overlap less with compute, but the results are the same. The
    blocks that fit in what is left stay on the GPU."""
    while True:
        fixed = base_bytes + slots * unit_bytes + work_bytes
        available = cap - fixed - reserve(tokens)
        if available >= 0 or slots == 1:
            break
        slots -= 1
    if resident is None:
        resident = max(0, min(count, available // unit_bytes))
    return {"slots": slots, "resident": int(resident), "available": int(available)}


def cache_priority(dit, refiners, vae, base, text, need):
    """Units for the RAM cache, most useful first.

    1. ``need`` transformer blocks, in the reverse of the order that picks the
       GPU-resident blocks (so the blocks least likely to be resident come first);
    2. the units read once per image (context refiners, VAE decoder, base);
    3. the text encoder layers, read once per new prompt;
    4. the other transformer blocks."""
    order = [dit[i] for i in reversed(spread_order(len(dit)))]
    priority = order[:need] + list(refiners) + [vae, base]
    priority += [text[i] for i in spread_order(len(text))]
    return priority + order[need:]


def fill_cache(priority, budget, size=lambda unit: unit.host_bytes):
    """The units of ``priority`` that fit in ``budget`` bytes, taken in order."""
    plan, used = [], 0
    for unit in priority:
        if used + size(unit) <= budget:
            plan.append(unit)
            used += size(unit)
    return plan


def dit_tokens(width, height, caption_tokens=CAPTION_TOKENS):
    """Sequence length of the transformer: 2x2 latent patches plus the caption, each
    padded to a multiple of 32 as diffusers pads them (272x272: 289 patches, 320 tokens)."""
    return _round_up((height // 16) * (width // 16), SEQ_MULTI_OF) + _round_up(caption_tokens, SEQ_MULTI_OF)


# ---- inventory -----------------------------------------------------------------------


@dataclass
class Item:
    name: str
    host_bytes: int  # pinned bytes to read it (file spans, aligned)
    device_bytes: int  # GPU buffer holding it
    work_bytes: int = 0  # FP8 profile: bf16 buffer for its dequantized weights
    dequant_bytes: int = 0  # FP8 profile: largest temporary of a dequantization
    slot_bytes: int = 0  # compressed: a streaming slot holding it and its parts (0: device_bytes)
    decode_bytes: int = 0  # compressed: bf16 bytes its GPU decode writes at every load

    @property
    def slot(self):
        return max(self.device_bytes, self.slot_bytes)


def _item(name, refs):
    """Sizes of a unit made of ``refs``, computed as ``streaming.Unit`` does."""
    device, places = 0, {}
    for ref in refs:
        device = _round_up(device, DEVICE_ALIGN)
        places[ref.name] = device
        device += ref.nbytes
    # Compressed tensors: their parts at the slot's end, each tensor decoded before
    # its parts are overwritten (streaming.Unit).
    region = reach = decoded = 0
    for ref in sorted((r for r in refs if hasattr(r, "parts")), key=lambda r: places[r.name]):
        first = None
        for part in ref.parts:
            region = _round_up(region, DEVICE_ALIGN)
            first = region if first is None else first
            region += part.nbytes
        reach = max(reach, places[ref.name] + ref.nbytes - first)
        decoded += ref.nbytes
    slot = max(device, _round_up(reach + _round_up(region, DEVICE_ALIGN), DEVICE_ALIGN)) if decoded else 0
    by_file = {}
    for ref in refs:  # a compressed tensor (weights.PackedRef) is read as its parts
        for stored in getattr(ref, "parts", (ref,)):
            by_file.setdefault(stored.path, []).append((stored.offset, stored.offset + stored.nbytes))
    host = 0
    for ranges in by_file.values():
        merged = []
        for low, high in sorted(ranges):
            if merged and low - merged[-1][1] <= MERGE_GAP:
                merged[-1][1] = max(merged[-1][1], high)
            else:
                merged.append([low, high])
        for low, high in merged:
            host += _round_up(high, FILE_ALIGN) - low // FILE_ALIGN * FILE_ALIGN
    names = {ref.name for ref in refs}
    quantized = [ref for ref in refs if ref.name + ".scale_fp8" in names]
    work = 0
    for ref in quantized:
        work = _round_up(work, DEVICE_ALIGN) + ref.nbytes * 2
    return Item(name, host, device, work, max((ref.nbytes * 2 for ref in quantized), default=0), slot, decoded)


@dataclass
class Inventory:
    text: list
    dit: list  # the blocks run at every step: 2 noise refiners, then the layers
    refiners: list  # context refiners: first step only
    base: Item
    vae: Item
    vae_config: str = "{}"  # the VAE's config.json, for the dry runs of the exact decode
    compiled: bool = False  # the transformer is ConvRot's int8, run by compiled blocks

    @classmethod
    def from_snapshot(cls, snapshot, transformer_dir=None, text_encoder_dir=None):
        snapshot = Path(snapshot)
        text_dir = Path(text_encoder_dir) if text_encoder_dir else snapshot / "text_encoder"
        dit_dir = Path(transformer_dir) if transformer_dir else snapshot / "transformer"
        refs = index_directory(text_dir)
        layers = json.loads((text_dir / "config.json").read_text(encoding="utf-8"))["num_hidden_layers"] - 1
        text = [_item(f"text.layers.{i}", [r for n, r in refs.items() if n.startswith(f"model.layers.{i}.")])
                for i in range(layers)]
        refs = index_directory(dit_dir)
        config = json.loads((dit_dir / "config.json").read_text(encoding="utf-8"))

        def group(prefix):
            return _item(f"dit.{prefix}", [r for n, r in refs.items() if n.startswith(prefix + ".")])

        dit = [group(f"noise_refiner.{i}") for i in range(config["n_refiner_layers"])]
        dit += [group(f"layers.{i}") for i in range(config["n_layers"])]
        refiners = [group(f"context_refiner.{i}") for i in range(config["n_refiner_layers"])]
        blocks = ("noise_refiner.", "context_refiner.", "layers.")
        base = _item("dit.base", [r for n, r in refs.items() if not n.startswith(blocks)])
        refs = index_directory(snapshot / "vae")
        vae = _item("vae.decoder", [r for n, r in refs.items() if n.startswith("decoder.")])
        vae_config = json.dumps(json.loads((snapshot / "vae" / "config.json").read_text(encoding="utf-8")),
                                sort_keys=True)
        return cls(text, dit, refiners, base, vae, vae_config)

    @property
    def units(self):
        return self.text + self.dit + self.refiners + [self.base, self.vae]

    @property
    def staging_unit(self):
        """Bytes of one pinned staging buffer: the largest unit read from disk."""
        return max(u.host_bytes for u in self.units)

    @property
    def staging_bytes(self):
        return STAGING * self.staging_unit

    @property
    def dit_fp8(self):
        return any(u.work_bytes for u in self.dit)

    @property
    def text_fp8(self):
        return any(u.work_bytes for u in self.text)

    @property
    def dit_lossless(self):
        return any(u.decode_bytes for u in self.dit)

    @property
    def text_lossless(self):
        return any(u.decode_bytes for u in self.text)

    def weights(self, component):
        """``bf16``, ``fp8``, ``lossless`` (compressed) or, for the transformer, ``convrot``:
        the kind of ``component``'s weights."""
        if component == "dit" and self.compiled:
            return "convrot"
        fp8, lossless = (self.dit_fp8, self.dit_lossless) if component == "dit" else (self.text_fp8, self.text_lossless)
        return "fp8" if fp8 else "lossless" if lossless else "bf16"

    @property
    def tile_latent(self):
        """diffusers' tile of the tiled decode, in latent pixels."""
        config = json.loads(self.vae_config)
        return int(config.get("sample_size", 1024)) // 2 ** (len(config.get("block_out_channels", [0] * 4)) - 1)

    def mixed(self, dit=None, text=None):
        """This inventory with the transformer of ``dit`` and the text encoder of ``text``."""
        dit, text = dit or self, text or self
        return Inventory(text.text, dit.dit, dit.refiners, dit.base, self.vae, self.vae_config, dit.compiled)


# ---- machine profile -----------------------------------------------------------------


@dataclass
class Machine:
    """What differs between computers; ``tools/calibrate.py`` measures it."""

    name: str = "unknown"
    device_total: int = 6 * GiB  # bytes of VRAM the driver reports
    context_bytes: int = 1013 * MiB  # CUDA context and libraries, outside PyTorch's allocator
    disk_Bps: float = 2.3e9  # unbuffered reads of the weights files
    h2d_Bps: float = 6.0e9  # pinned host to device copies
    # Seconds of one transformer block: a*tokens + b*tokens^2 (the quadratic term is attention).
    block_a: float = 1.85e-5
    block_b: float = 0.0
    text_layer_s: float = 0.004  # compute of one text encoder layer (short prompt)
    step_extra_s: float = 0.08  # every step: embedders, final layer, scheduler, Python
    step0_extra_s: float = 0.8  # first step of an image: the GPU ramps its clocks back up
    text_extra_s: float = 0.1  # text phase outside the layers: tokens, embedding rows
    # Peak transformer activations: a*tokens + b*tokens^2 bytes. Measured: 0.108 MiB per
    # token in one block (the same on Linux and Windows), 0.117 in the whole transformer
    # at 2048² (one slot, nothing resident); the rest covers the allocator's fragmentation
    # (about 100 MiB at 2048² on the laptop). The runtime's reserve, 0.14 MiB per token,
    # is above it.
    activation_a: float = 0.125 * MiB
    activation_b: float = 0.0
    # Full-frame VAE decode in device memory: c + a*Mpixels + b*Mpixels^2 seconds.
    vae_c: float = 0.0
    decode_extra_s: float = 0.15  # decode phase around the decoder: weights, allocator, synchronization
    vae_a: float = 0.55
    vae_b: float = 0.06
    base_rss: int = int(2.35 * GiB)  # process RAM without the weight cache and the decode (staging included)
    pin_s_per_GiB: float = 0.2  # registering new cache memory with the driver
    other_s: float = 0.4  # pipeline outside the three phases: latents, image, PNG
    # Python's time to launch one transformer block, from its weights' arrival to the
    # release of its slot (measured on the VAST: 2.6 ms median; not calibrated).
    launch_s: float = 0.0026
    # Exact decode planned operation by operation (decode.py): what it costs beyond
    # the decode in VRAM. Copies between VRAM and mapped host RAM, kernels reading
    # and writing host RAM directly, pinning the host buffers (pin_s_per_GiB), and
    # convolutions whose cuDNN workspace alone does not fit in VRAM (slow: the
    # kernels write it across PCIe many times), per GiB of workspace.
    decode_move_Bps: float = 4.5e9
    decode_read_Bps: float = 13e9
    decode_write_Bps: float = 2.7e9
    decode_scratch_s_per_GiB: float = 3.5
    # FP8 profile: every use of a quantized unit first writes its weights in bf16 (the
    # unit's work_bytes) into a work buffer; bytes written per second.
    dequant_Bps: float = 60e9
    # Compressed weights (docs/compression.md): bf16 bytes the GPU decode writes per
    # second, on the copy stream after the unit's copy (90 GB/s on the VAST's RTX 3060),
    # and how much of a decode that runs beside a transformer block delays it (the
    # two share the GPU: at 1024², compute-bound, the step grew by 0.7 of the decodes).
    decode_Bps: float = 90e9
    decode_contention: float = 0.7
    rebuild_s: float = 3.0  # performance mode: building the runtime again with other weights
    # The runtime's first build in a process (weights indexed, buffers pinned, CUDA ready):
    # 0.73-0.86 s on the laptop and 1.2 s on the VAST (docs/evidence/warm-up); until
    # 0.2.0's warm-up the first image was priced with rebuild_s.
    build_s: float = 1.2
    # ConvRot's compiled block (docs/convrot.md): a*tokens + b*tokens^2 seconds, measured by
    # tools/calibrate.py with Triton and the ConvRot weights; 0: CONVROT_BLOCK_RATIO times
    # the bf16 block. One compile per process, one graph for every token count
    # (``compile_keys``): compile_s with an empty inductor cache, compile_cached_s when the
    # cache on disk already has the graph.
    convrot_block_a: float = 0.0
    convrot_block_b: float = 0.0
    compile_s: float = 12.0
    compile_cached_s: float = 2.0
    # The first compiled image of a process also starts dynamo, inductor and Triton (their
    # imports, the CUDA driver's kernel loads), which the compile times do not include: the
    # calibration measures them in a process that has compiled already. At 0.2.0's laptop
    # acceptance the first ConvRot image of a new process spent about 6 s more than planned
    # in its denoise; its total was 1.8 to 3.4 s over the plan (three images), while warm
    # images were 1.1 to 1.2 s under it. Not measured by tools/calibrate.py yet.
    compile_start_s: float = 2.5
    measured: dict = field(default_factory=dict)  # raw calibration results

    def block_seconds(self, tokens):
        return self.block_a * tokens + self.block_b * tokens * tokens

    def convrot_block_seconds(self, tokens):
        if self.convrot_block_a or self.convrot_block_b:
            return self.convrot_block_a * tokens + self.convrot_block_b * tokens * tokens
        return CONVROT_BLOCK_RATIO * self.block_seconds(tokens)

    def activation_bytes(self, tokens):
        return int(self.activation_a * tokens + self.activation_b * tokens * tokens)

    def vae_seconds(self, pixels):
        mp = pixels / 1e6
        return self.vae_c + self.vae_a * mp + self.vae_b * mp * mp

    def dequant_seconds(self, item):
        return item.work_bytes / self.dequant_Bps

    def lossless_seconds(self, item):
        """GPU decode of a compressed unit, at every load."""
        return item.decode_bytes / self.decode_Bps

    def save(self, path):
        """Written whole under another name, then renamed: a measure stopped while it writes
        (Cancel kills its process) leaves the old profile, never a truncated one."""
        path = Path(path)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")
        os.replace(temporary, path)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


# ---- simulation of the streaming pipeline ----------------------------------------------


def simulate(units, slots, machine, steps=1, staging=STAGING, launch=0.0):
    """Seconds of ``steps`` repetitions of ``units`` through the streaming pipeline.

    ``units``: (where, bytes, compute seconds[, sync]) in execution order, ``where`` one
    of ``resident`` (already on the GPU), ``cache`` (pinned RAM) or ``disk``; ``sync``
    true when the Python thread waits for the GPU after launching the unit (the context
    refiner's bitwise check of its inputs, from the second step on).

    Returns the end time of each repetition. The loader is ahead of compute as far
    as the runtime lets it: it takes a slot only once the Python thread has released
    the slot's previous unit (its forward hook, right after launching it), a unit is
    copied into a slot only once compute is done with the slot's previous unit, and a
    disk read reuses a staging buffer only once that buffer's copy has completed. The
    Python thread runs ahead of the GPU except at a sync, so a sync is where few slots
    cost: the loader stops after filling them, the disk idles until the GPU catches up.
    ``launch``: seconds the Python thread takes to launch one unit's kernels; with one
    slot the loader waits that long after every streamed unit before its next read.
    ``where`` may be a pair, ``("resident", "cache")`` or ``("resident", "disk")``: a resident
    block at the first step, which the loader brings into its own buffer: no slot to wait
    for, unless it is compressed: then it is decoded from a free slot, given back at once.
    A fifth element, ``decode``: seconds of the GPU decode of a compressed unit, on the
    copy stream after its copy; the computation it runs beside is delayed by
    ``machine.decode_contention`` of the time they overlap."""
    disk_free = 0.0  # the loader thread: reads one unit at a time
    busy = []  # the last compute intervals, which a decode may slow down
    copy_free = 0.0  # the copy stream
    compute_free = 0.0
    cpu = 0.0  # the Python thread: launches the blocks, waits for streamed units and syncs
    slot_free = [0.0] * slots  # compute end of each slot's last unit
    slot_released = [0.0] * slots  # when each slot's last unit was released, and in which order:
    slot_turn = list(range(slots))  # the free slots are taken first come, first served
    staging_free = [0.0] * staging  # copy end of each staging buffer's last unit
    disk_reads, turn = 0, slots
    ends = []
    for _ in range(steps):
        for unit in units:
            where, nbytes, seconds = unit[:3]
            if where == "resident":
                busy = busy[-4:] + [(compute_free, compute_free + seconds)]
                compute_free += seconds
                cpu += launch
            else:
                own = isinstance(where, tuple)
                where, slot, ready = where[1] if own else where, None, disk_free
                decode = unit[4] if len(unit) > 4 else 0.0
                if decode or not own:
                    slot = min(range(slots), key=lambda i: (slot_released[i], slot_turn[i]))
                    slot_turn[slot], turn = turn, turn + 1
                    ready = disk_free = max(disk_free, slot_released[slot])  # the loader takes a free slot
                if where == "disk":
                    buffer = disk_reads % staging
                    disk_reads += 1
                    start = max(disk_free, staging_free[buffer])
                    ready = disk_free = start + nbytes / machine.disk_Bps
                copy_start = max(copy_free, 0.0 if slot is None else slot_free[slot], ready)
                copy_free = copy_start + nbytes / machine.h2d_Bps
                if where == "disk":
                    staging_free[buffer] = copy_free
                if decode:
                    low, copy_free = copy_free, copy_free + decode
                    overlap = sum(max(0.0, min(copy_free, end) - max(low, start)) for start, end in busy)
                    compute_free += machine.decode_contention * overlap
                start = max(compute_free, copy_free)
                compute_free = start + seconds
                busy = busy[-4:] + [(start, compute_free)]
                cpu = max(cpu, ready) + launch  # acquired once loaded, released once launched
                if not own:
                    slot_free[slot], slot_released[slot] = compute_free, cpu
                elif slot is not None:
                    slot_released[slot] = ready  # what follows on the copy stream runs after the decode
            if len(unit) > 3 and unit[3]:
                cpu = max(cpu, compute_free)
        ends.append(compute_free)
    return ends


def _sequential_loads(items, cached, machine):
    """Seconds to load units one after the other (resident blocks, the VAE decoder)."""
    total = 0.0
    for item in items:
        read = 0.0 if item.name in cached else item.host_bytes / machine.disk_Bps
        # A compressed unit copies its parts (its file bytes), then decodes them.
        copied = item.host_bytes if item.decode_bytes else item.device_bytes
        total += max(read, copied / machine.h2d_Bps) + machine.lossless_seconds(item)
    return total


# ---- the plan ------------------------------------------------------------------------


class Infeasible(ValueError):
    def __init__(self, reason, needs):
        super().__init__(reason)
        self.reason = reason
        # e.g. {"ram_GiB": 9.7} or {"vram_GiB": 3.2}: the least, not rounded (the page rounds it
        # up to its slider's step; rounded here it could fall below what the plan checks).
        self.needs = needs


def decode_plan(inventory, width, height, vae_limit):
    """The exact decode's decisions under ``vae_limit`` bytes of VRAM (a dry run of
    ``decode.PlannedDecode``, which makes the same decisions when it runs)."""
    return _decode_plan(inventory.vae_config, width // 8, height // 8, vae_limit // MiB)


@functools.lru_cache(maxsize=256)
def _encode_plan(config, width, height, limit_mib):
    from .decode import PlannedEncode
    with torch.inference_mode():
        return PlannedEncode.plan(_meta_vae(config).encoder, (1, 3, height, width), limit_mib * MiB)


@functools.lru_cache(maxsize=256)
def _decode_plan(config, latent_w, latent_h, limit_mib):
    from .decode import PlannedDecode
    with torch.inference_mode():
        return PlannedDecode.plan(_meta_vae(config).decoder, (1, 16, latent_h, latent_w), limit_mib * MiB)


@functools.lru_cache(maxsize=4)
def _meta_vae(config):
    from diffusers import AutoencoderKL
    with torch.device("meta"):
        return AutoencoderKL.from_config(json.loads(config)).eval()


def tiles_plan(inventory, width, height, vae_limit):
    """The decisions of the tiled decode (``vae_tiling="tiles"``): one planned decode
    per tile of diffusers' tiled decode, each with the VRAM left once the tiles
    before it are held. Returns ``[(pixels, plan), ...]``."""
    from .decode import tile_shapes
    shapes = tile_shapes(height // 8, width // 8, inventory.tile_latent)
    held = 2 * sum(3 * 64 * h * w * 2 for h, w in shapes)  # decoded tiles, then their blend
    limit = max(0, vae_limit - held) if len(shapes) > 1 else vae_limit
    return [(64 * h * w, _decode_plan(inventory.vae_config, w, h, limit // MiB)) for h, w in shapes]


def decode_host_bytes(plan):
    """Host RAM of an exact decode: its planned tensors plus a workspace that did not fit."""
    return plan["host_peak_bytes"] + plan["scratch_peak_bytes"]


def decode_seconds(plan, machine):
    """Seconds the exact decode adds to the decode in VRAM."""
    return (machine.pin_s_per_GiB * plan["pinned_bytes"] / GiB
            + plan["moved_bytes"] / machine.decode_move_Bps
            + plan["host_read_bytes"] / machine.decode_read_Bps
            + plan["host_write_bytes"] / machine.decode_write_Bps
            + machine.decode_scratch_s_per_GiB * plan["scratch_bytes"] / GiB)


def evaluate(inventory, machine, width, height, vram_gib, ram_cache_bytes, dit_cache_blocks, prompt_cached=False,
             caption_tokens=CAPTION_TOKENS, first_image=False, slots=SLOTS, resident=None, vae_tiling="exact",
             cached_now=None, prompt_cache_entries=PROMPT_CACHE_ENTRIES, staging=STAGING, images=1, step_cache=(),
             img2img_steps=None, image_encoded=False):
    """Memory and time of one image (``images``: a group of that many, docs/multi-image.md)
    with a given runtime configuration. ``step_cache``: the steps it skips (one image only).
    ``img2img_steps``: image to image (docs/img2img.md), the steps that run; the input
    image's encode is counted too, unless ``image_encoded``: the runtime kept its output.

    The configuration is what ``ConsumerRuntime`` is given: the VRAM budget, the
    RAM cache size and the number of transformer blocks the cache takes first.
    ``cached_now``: names of the units already in the cache (the runtime's
    ``cached_units()``); the others of the plan are read from disk during this
    image. None: all of them are there; ``first_image`` is the same as an empty set.
    ``prompt_cache_entries``: the runtime's prompt cache, counted full in the RAM peak.
    ``slots``: the most streaming slots of the transformer (fewer when they do not fit);
    ``staging``: pinned staging buffers (``Machine.base_rss`` was measured with ``STAGING``).
    ``images``: a group of images at this size, each with its own prompt, run block by
    block one after the other; the times are the whole group's.
    What the process holds beyond the calibration's (RAM that earlier work left) is the
    caller's to add to ``Machine.base_rss`` (``Engine.held_extra``)."""
    if first_image:
        cached_now = set()
    cap = allocator_cap(vram_gib, machine.context_bytes)
    tokens = dit_tokens(width, height, caption_tokens)
    blocks = inventory.dit + inventory.refiners
    unit_bytes = max(u.device_bytes for u in blocks)
    work = max(u.work_bytes for u in blocks) + max(u.dequant_bytes for u in blocks)
    # Compressed weights: each slot is longer than a resident block by its packed region
    # (counted for every slot asked for, as the runtime does).
    work += slots * (max(u.slot for u in blocks) - unit_bytes)
    layout = transformer_layout(cap, tokens, inventory.base.device_bytes, unit_bytes, work, len(inventory.dit),
                                slots=slots, resident=resident,
                                reserve=lambda t: activation_reserve(t) + group_reserve(t, images)
                                + step_cache_reserve(t, step_cache) + compiled_reserve(t, inventory.compiled))
    cached = fill_cache(cache_priority(inventory.dit, inventory.refiners, inventory.vae, inventory.base,
                                       inventory.text, dit_cache_blocks), ram_cache_bytes)
    cache_bytes, names = sum(u.host_bytes for u in cached), {u.name for u in cached}
    limit = vae_limit(cap, inventory.vae.device_bytes, _latent_bytes(width, height), images)
    if vae_tiling == "exact":
        decodes = [(width * height, decode_plan(inventory, width, height, limit))]
    elif vae_tiling == "tiles":
        decodes = tiles_plan(inventory, width, height, limit)
    else:
        raise ValueError(f"the planner models the exact and the tiles decode, not {vae_tiling!r}")
    from .decode import combine_reports
    decode = combine_reports([plan for _, plan in decodes])
    decode_host = decode_host_bytes(decode)
    device_need = decode["scratch_device_need_bytes"] + inventory.vae.device_bytes
    encode = None
    if img2img_steps is not None and not image_encoded:  # the two never run together: the larger need counts
        encoder_bytes = _encoder_bytes(inventory.vae_config)
        encode = _encode_plan(inventory.vae_config, width, height,
                              vae_limit(cap, encoder_bytes, _pixel_bytes(width, height)) // MiB)
        decode_host = max(decode_host, decode_host_bytes(encode))
        device_need = max(device_need, encode["scratch_device_need_bytes"] + encoder_bytes)
    base = machine.base_rss + (staging - STAGING) * inventory.staging_unit
    estimate = _estimate(inventory, machine, layout, tokens, caption_tokens, width, height, cached,
                         decodes, prompt_cached, cached_now, staging, images, step_cache, img2img_steps, encode)
    return {
        "runtime": {"vram_budget_gib": vram_gib, "ram_cache_gib": round(ram_cache_bytes / GiB, 3),
                    "dit_cache_blocks": dit_cache_blocks, "vae_tiling": vae_tiling,
                    "slots": layout["slots"], "staging": staging, "images": images,
                    **({"step_cache": list(step_cache)} if step_cache else {})},
        "layout": {"allocator_cap_MiB": cap // MiB, "tokens": tokens, "slots": layout["slots"],
                   "text_slots": text_slots(cap - text_group_reserve(images),
                                            max(u.slot for u in inventory.text), _text_work(inventory)),
                   "resident_blocks": layout["resident"], "available_MiB": layout["available"] // MiB,
                   "cached_dit_blocks": sum(u.name in names for u in inventory.dit),
                   "cached_text_layers": sum(u.name in names for u in inventory.text),
                   "ram_cache_MiB": cache_bytes // MiB},
        "memory": {"vram_peak_MiB": (machine.context_bytes + cap) // MiB,
                   "ram_peak_MiB": (base + cache_bytes + decode_host
                                    + max(0, prompt_cache_entries) * PROMPT_CACHE_BYTES
                                    + (images - 1) * _image_bytes(width, height)) // MiB,
                   "decode_host_MiB": decode_host // MiB,
                   # VRAM in use when a workspace sits in host RAM: PyTorch counts host
                   # segments against the device, so this must stay under its total.
                   "decode_device_need_MiB": device_need // MiB},
        "decode_plan": {"tiles": len(decodes),
                        **{k: v // MiB if k.endswith("_bytes") else v for k, v in decode.items()}},
        **estimate,
    }


@functools.lru_cache(maxsize=4)
def _encoder_bytes(config):
    return module_bytes(_meta_vae(config).encoder)


def encoded_image_bytes(width, height):
    """One entry of ``runtime.ImageCache``: the posterior's mean and log-variance."""
    return 2 * _latent_bytes(width, height)


def vae_live(tensors, images=1):
    """Device bytes held beside an encode or a decode whose input takes ``tensors``: the
    image's own prompt embeddings and latents and, in a group, those of the others, which
    wait for their turn to decode: 512 tokens of embeddings at most and, measured, 7 times
    the latents each (docs/evidence/img2img/vast-review/groups.json)."""
    return VAE_LIVE + max(0, images - 1) * (8 * tensors + 512 * 2560 * 2)


def vae_limit(cap, weights, tensors, images=1):
    """The VRAM an encode or an exact decode may use beyond the module's ``weights`` and its
    input (``tensors`` bytes): the planner's figure, and the runtime's (unless less is free),
    so that both place the same tensors in host RAM. ``vae_live`` is left for what the
    pipelines of the group's ``images`` hold beside them."""
    return max(0, cap - weights - tensors - vae_live(tensors, images)) // MiB * MiB


def module_bytes(module):
    return sum(2 * p.numel() for p in module.parameters())


def _pixel_bytes(width, height):
    return 3 * width * height * 2


def _latent_bytes(width, height):
    return 16 * (width // 8) * (height // 8) * 2


def _image_bytes(width, height):
    """Host RAM of a finished image of a group kept until the group ends (8-bit RGB)."""
    return 3 * width * height


def _text_work(inventory):
    return max(u.work_bytes for u in inventory.text) + max(u.dequant_bytes for u in inventory.text)


def minimum_vram_gib(inventory, machine, width, height, caption_tokens=CAPTION_TOKENS, images=1, step_cache=()):
    """Smallest whole-device budget at which every phase runs: the transformer with one
    slot and nothing resident, the text encoder with one slot (for a group of
    ``images``, with the other images' state beside; with the step cache, its tensors)."""
    blocks = inventory.dit + inventory.refiners
    unit_bytes = max(u.slot for u in blocks)
    work = max(u.work_bytes for u in blocks) + max(u.dequant_bytes for u in blocks)
    tokens = dit_tokens(width, height, caption_tokens)
    transformer = (inventory.base.device_bytes + unit_bytes + work + machine.activation_bytes(tokens)
                   + group_reserve(tokens, images) + step_cache_reserve(tokens, step_cache)
                   + compiled_reserve(tokens, inventory.compiled))
    text = max(u.slot for u in inventory.text) + _text_work(inventory) + TEXT_RESERVE + text_group_reserve(images)
    need = max(transformer, text) + machine.context_bytes + OVERHEAD_MARGIN_MIB * MiB
    return need / GiB


def profile_of(inventory, vae_tiling, step_cache=()):
    """The weights of the transformer and of the text encoder (``bf16``, ``lossless``: their
    compressed copy, exact; ``fp8``; for the transformer ``convrot``), the decode
    (``exact``, ``tiles``) and, with the step cache, the steps it skips (``step_cache``;
    the key is there only then, so the exact profiles are as they were)."""
    profile = {"dit": inventory.weights("dit"), "text": inventory.weights("text"), "decode": vae_tiling}
    if step_cache:
        profile["step_cache"] = list(step_cache)
    return profile


LOSSY_WEIGHTS = ("fp8", "convrot")


def is_exact(profile):
    """The original's bits: bf16 weights or their compressed copy, the full-frame decode,
    every step in full."""
    return (profile["dit"] not in LOSSY_WEIGHTS and profile["text"] not in LOSSY_WEIGHTS
            and profile["decode"] == "exact" and not profile.get("step_cache"))


def loss_of(profile):
    if profile["dit"] == profile["text"] == "fp8":
        weights = LOSS["fp8"] + LOSS["two_weights"]
    else:
        weights = sum(LOSS[kind] for kind in (profile["dit"], profile["text"]) if kind in LOSSY_WEIGHTS)
    return ((profile["decode"] == "tiles") * LOSS["tiles"] + weights
            + bool(profile.get("step_cache")) * LOSS["step_cache"])


def gives_up(profile):
    """What a profile gives up, in words (empty: the original's bits)."""
    parts = []
    if profile["dit"] == "convrot":
        parts.append("ConvRot int8 transformer")
    elif profile["dit"] == "fp8":
        parts.append("FP8 transformer")
    if profile["text"] == "fp8":
        parts.append("FP8 text encoder")
    if profile.get("step_cache"):
        parts.append("step " + "+".join(str(s) for s in profile["step_cache"]) + " reused")
    if profile["decode"] == "tiles":
        parts.append("tiled decode")
    return parts


def _later_seconds(result):
    """The part of a compile and of a change to ConvRot's weights that the ranking leaves
    to later images."""
    return ((1 - COMPILE_SHARE) * result["seconds"].get("compile", 0.0)
            + (1 - SWITCH_SHARE) * result.get("switch_s", 0.0))


def score(result):
    """Performance mode's ranking: the time, made dearer by the loss of the profile. A
    compile counts for ``COMPILE_SHARE`` of its seconds, a change to ConvRot's weights
    for ``SWITCH_SHARE``: later images reuse them."""
    loss = loss_of(result["profile"])
    relative, absolute = LOSS_PRICE
    return (result["seconds"]["total"] - _later_seconds(result)) * (1 + relative * loss) + absolute * loss


def _without_dominated(candidates):
    """Performance mode: FP8 in both the transformer and the text encoder is dropped where
    ConvRot under the same text encoder, with the same decode and the same steps skipped, is
    as fast (both timed as ``score`` does): that one is nearer the original, and only the way
    the losses add up (``LOSS``) ranks it behind. With another decode or other steps the two
    were not compared, and ``score`` decides."""
    def seconds(result):
        return result["seconds"]["total"] - _later_seconds(result)

    def weights(result):
        return result["profile"]["dit"], result["profile"]["text"]

    def rest(result):
        return result["profile"]["decode"], tuple(result["profile"].get("step_cache") or ())

    convrot = {rest(r): seconds(r) for r in candidates if weights(r) == ("convrot", "fp8")}
    return [r for r in candidates if weights(r) != ("fp8", "fp8") or seconds(r) < convrot.get(rest(r), math.inf)]


def plan(inventory, machine, width, height, vram_gib, ram_gib, mode="exact", prompt_cached=False,
         caption_tokens=CAPTION_TOKENS, first_image=False, cached_now=None, fp8=None, loaded=None,
         prompt_cache_entries=PROMPT_CACHE_ENTRIES, slots=None, staging=STAGING, images=1, lossless=None,
         allowed=None, convrot=None, compiled=None, compiled_cached=None, step_cache=True, img2img_steps=None,
         image_encoded=False, images_held=0):
    """The fastest configuration within the budgets, with its memory peaks and time.

    ``images``: a group of that many images at this size, run together
    (docs/multi-image.md); the times are the group's, ``seconds["per_image"]`` one
    image's share.

    ``img2img_steps``: image to image (docs/img2img.md), the steps that run, for one
    image; the step cache is not planned. ``image_encoded``: the runtime there now has
    encoded this input image already (``runtime.ImageCache``), and ``images_held`` the bytes
    of all those it holds: a profile that keeps that runtime counts them, one that builds
    another (``first_image``, a change of weights) does not: they go with the old one. Both
    count this image's own.

    ``vram_gib`` is the whole-device budget (CUDA context included); ``ram_gib`` the
    process's RAM, everything included. Raises ``Infeasible`` with the minimum
    needed when the request does not fit.

    ``mode="performance"`` also chooses the profile (``result["profile"]``): the
    transformer and the text encoder from ``inventory`` (bf16) or ``fp8`` (an
    inventory of the FP8 weights, see ``fp8_inventory``; None: bf16 only), the decode
    exact or in tiles. A component whose FP8 conversion is not complete stays bf16.
    The lowest ``score`` wins: a profile that loses more must be faster by ``LOSS_PRICE``.
    ``loaded``: the profile whose weights the runtime holds now (its RAM cache and
    prompt cache); another one costs a rebuild and starts with empty caches.
    ``slots``: the transformer's streaming slots; None lets the planner choose from 1 to
    ``SLOTS`` (``result["runtime"]["slots"]``, for ``ConsumerRuntime.configure_slots``).
    ``staging``: the runtime's pinned staging buffers.

    ``lossless``: an inventory of the compressed weights (``lossless_inventory``; None:
    there are none). In both modes each component whose compressed copy is complete
    is planned with either weights, and the faster wins: both give the original's
    bits, so the choice has no loss (``result["profile"]`` says ``lossless``). With
    ``loaded``, the other weights cost a rebuild, as in the performance mode.

    ``allowed``: ``{"dit": kinds, "text": kinds}``, the weights that are installed
    (docs/models.md); None: all of the inventories given, the bf16 ones included. When
    the bf16 weights are not installed, ``inventory`` still gives the VAE and the shape
    of the model, and its transformer or text encoder may be any installed kind: only
    the allowed kinds are planned. Raises ``Infeasible`` (``needs["models"]``) when the
    mode has no allowed transformer or text encoder.

    Performance mode only:
    - ``convrot``: an inventory whose transformer is ConvRot's int8 (``compiled``), run
      by compiled blocks. Its block time is ``Machine.convrot_block_seconds``. The
      graph an image needs (``compile_keys``: one for every size and prompt), when not in
      ``compiled`` (this process's), costs ``Machine.compile_s``, or ``compile_cached_s``
      when in ``compiled_cached`` (the inductor's cache on disk): ``seconds["compile"]``.
    - ``step_cache``: also plan each profile with the step cache (``STEP_CACHE_STEPS``),
      for one image only (a group refuses it).
    - ConvRot, like the step cache, is planned for one image only: a group of images
      runs them in worker threads (``group.run``), where the compiled function has not
      been measured (compiles per thread, the compiled reserve counted once). A group
      plans the other weights; with ConvRot alone, it is refused and ``plan_group``
      keeps to one image at a time.
    - The first ConvRot image of a process also pays ``Machine.compile_start_s`` (dynamo,
      inductor and Triton loaded and started), unless ``compiled`` says this process has
      compiled already: ``seconds["compile"]``."""
    if mode not in ("exact", "performance"):
        raise ValueError(mode)

    def holding(new):
        """The machine with the encoded input images a runtime, a new one or the one there, holds."""
        own = 0 if img2img_steps is None or image_encoded and not new else encoded_image_bytes(width, height)
        held = own + (0 if new else images_held)
        return replace(machine, base_rss=machine.base_rss + held) if held else machine

    weights = {"bf16": inventory}
    if lossless is not None:
        weights["lossless"] = lossless
    if mode == "performance" and fp8 is not None:
        weights["fp8"] = fp8
    convrot_group = mode == "performance" and convrot is not None and images > 1
    if mode == "performance" and convrot is not None and images == 1:
        weights["convrot"] = convrot
    dits = [k for k, w in weights.items() if k == "bf16" or w.weights("dit") == k]
    texts = [k for k, w in weights.items() if k == "bf16" or w.weights("text") == k]
    if allowed is not None:
        dits = [k for k in dits if k in allowed.get("dit", ())]
        texts = [k for k in texts if k in allowed.get("text", ())]
        if not dits and convrot_group and "convrot" in allowed.get("dit", ()):
            raise Infeasible(f"ConvRot runs one image at a time, not a group of {images}", {"images": 1})
        if not dits or not texts:
            what = " and ".join(name for name, kinds in (("transformer", dits), ("text encoder", texts)) if not kinds)
            raise Infeasible(f"the {mode} mode has no {what} installed", {"models": mode})
    single_tile = mode == "exact" or len(_tile_shapes(inventory, width, height)) == 1
    caches = [()] + ([STEP_CACHE_STEPS] if mode == "performance" and step_cache and images == 1
                       and img2img_steps is None else [])
    candidates, refusals = [], []
    for dit in dits:
        for text in texts:
            mixed = inventory.mixed(weights[dit], weights[text])
            switch = loaded is not None and (loaded["dit"], loaded["text"]) != (dit, text)
            for decode in ("exact",) if single_tile else ("exact", "tiles"):
                for steps in caches:
                    try:
                        result = _plan_profile(mixed, holding(first_image or switch), width, height, vram_gib, ram_gib, decode,
                                               prompt_cached and not switch, caption_tokens, first_image or switch,
                                               None if switch else cached_now, prompt_cache_entries, slots, staging,
                                               images, steps, img2img_steps, image_encoded and not switch)
                    except Infeasible as error:
                        refusals.append(error)
                        continue
                    if switch:
                        result["seconds"]["rebuild"] = machine.rebuild_s
                        _add_seconds(result, machine.rebuild_s)
                        if dit == "convrot":  # against the same image with these weights already loaded
                            settled = _plan_profile(mixed, holding(True), width, height, vram_gib, ram_gib, decode,
                                                    prompt_cached, caption_tokens, False, None, prompt_cache_entries,
                                                    slots, staging, images, steps, img2img_steps, image_encoded)
                            result["switch_s"] = max(0.0, round(result["seconds"]["total"]
                                                                - settled["seconds"]["total"], 2))
                    if dit == "convrot":
                        keys = compile_keys(width, height, caption_tokens) - set(compiled or ())
                        cost = sum(machine.compile_cached_s if key in (compiled_cached or ()) else machine.compile_s
                                   for key in keys)
                        if not compiled:  # the process's first compiled image
                            cost += machine.compile_start_s
                        result["compile"] = sorted(keys)
                        if cost:
                            result["seconds"]["compile"] = round(cost, 2)
                            _add_seconds(result, cost)
                    result["seconds"]["per_image"] = round(result["seconds"]["total"] / images, 2)
                    candidates.append(result)
    if not candidates:
        # The refusal of the profile that asks least beyond the budgets; every profile's
        # refusal stays on it (``refusals``), for a caller that looks for the least of one
        # budget with the other one fixed (the page's minimum).
        budgets = {"vram_GiB": vram_gib, "ram_GiB": ram_gib}
        chosen = min(refusals, key=lambda e: sum(max(0.0, need - budgets.get(key, 0.0))
                                                 for key, need in e.needs.items()))
        chosen.refusals = list(refusals)
        raise chosen
    # Equal scores: the least loss, then the bf16 weights (the reference's own path).
    best = min(_without_dominated(candidates), key=lambda r: (
        score(r), loss_of(r["profile"]), (r["profile"]["dit"] == "lossless") + (r["profile"]["text"] == "lossless")))
    best["request"]["mode"] = mode
    best["alternatives"] = sorted(({**r["profile"], "total": r["seconds"]["total"],
                                   "compile": r["seconds"].get("compile", 0.0)} for r in candidates),
                                  key=lambda a: a["total"])
    return best


def _add_seconds(result, seconds):
    """A cost outside the phases (a rebuild, a compile) added to the total and its range."""
    s = result["seconds"]
    s["total"] = round(s["total"] + seconds, 2)
    s["total_range"] = [round(value + seconds, 1) for value in s["total_range"]]


def group_sizes(count, size):
    """``count`` images in groups of at most ``size``, as even as possible (7 by 4: 4, 3)."""
    groups = -(-count // size)
    return [count // groups + (index < count % groups) for index in range(groups)]


def plan_group(inventory, machine, width, height, vram_gib, ram_gib, count, max_group=MAX_GROUP, **options):
    """How many of ``count`` images at one size to run together (docs/multi-image.md).

    Every group size from 1 to ``min(count, max_group)`` that fits the budgets is
    planned; the time of all ``count`` images in groups of that size (``group_sizes``)
    is compared, and the smallest size within 3% of the fastest wins: a group gives
    its images only at its end, so a larger one must be worth it. Returns
    ``{"group": size, "plans": [plan of each group], "seconds": all of them,
    "per_image": ..., "candidates": [(size, seconds), ...]}``. ``options`` go to
    ``plan``; ``first_image`` and ``cached_now`` describe the first group, the
    groups after it find the cache as the plan fills it. Raises ``Infeasible`` when
    not even one image fits."""

    def plans_of(size):
        plans = []
        for number, images in enumerate(group_sizes(count, size)):
            later = {}
            if number:  # after the group before: its weights, its cache, its compiles
                previous = plans[-1]["profile"]
                later = {"first_image": False, "cached_now": None,
                         "loaded": {"dit": previous["dit"], "text": previous["text"]},
                         "compiled": set(options.get("compiled") or ())
                         | {key for done in plans for key in done.get("compile", ())}}
            plans.append(plan(inventory, machine, width, height, vram_gib, ram_gib,
                              **{**options, **later}, images=images))
        return plans

    candidates, found, refusal = [], {}, None
    for size in range(1, min(count, max_group) + 1):
        try:
            found[size] = plans_of(size)
        except Infeasible as error:
            refusal = refusal or error
            break  # a larger group needs more memory still
        candidates.append((size, round(sum(p["seconds"]["total"] for p in found[size]), 2)))
    if not candidates:
        raise refusal
    fastest = min(seconds for _, seconds in candidates)
    size, seconds = next((s, t) for s, t in candidates if t <= fastest * 1.03)
    return {"group": size, "plans": found[size], "seconds": seconds, "per_image": round(seconds / count, 2),
            "candidates": candidates}


def _tile_shapes(inventory, width, height):
    from .decode import tile_shapes
    return tile_shapes(height // 8, width // 8, inventory.tile_latent)


def _plan_profile(inventory, machine, width, height, vram_gib, ram_gib, vae_tiling, prompt_cached,
                  caption_tokens, first_image, cached_now, prompt_cache_entries=PROMPT_CACHE_ENTRIES, slots=None,
                  staging=STAGING, images=1, step_cache=(), img2img_steps=None, image_encoded=False):
    if vram_gib * GiB > machine.device_total:
        raise Infeasible(f"VRAM: {vram_gib:g} GiB asked, the GPU has {machine.device_total / GiB:.1f} GiB",
                         {"vram_GiB": machine.device_total / GiB})
    least = minimum_vram_gib(inventory, machine, width, height, caption_tokens, images, step_cache)
    if vram_gib < least:
        what = f"a group of {images} at " if images > 1 else ""
        raise Infeasible(f"VRAM: {what}{width}x{height} needs at least {math.ceil(least * 10) / 10:.1f} GiB "
                         f"(one streamed transformer block plus the activations)", {"vram_GiB": least})
    probe = evaluate(inventory, machine, width, height, vram_gib, 0, 0, prompt_cached, caption_tokens,
                     vae_tiling=vae_tiling, prompt_cache_entries=prompt_cache_entries, slots=slots or SLOTS,
                     staging=staging, images=images, step_cache=step_cache, img2img_steps=img2img_steps,
                     image_encoded=image_encoded)
    need = probe["memory"]["decode_device_need_MiB"] * MiB
    if need and need + 64 * MiB > machine.device_total - machine.context_bytes:
        # A cuDNN workspace that does not fit the budget goes to host RAM, but PyTorch
        # counts it against the device: more VRAM keeps it in VRAM instead.
        latents = _latent_bytes(width, height)
        least = (machine.context_bytes + OVERHEAD_MARGIN_MIB * MiB + inventory.vae.device_bytes
                 + latents + vae_live(latents, images) + probe["decode_plan"]["scratch_peak_bytes"] * MiB + 128 * MiB)
        what = "exact decode" if vae_tiling == "exact" else "tiled decode"
        raise Infeasible(f"VRAM: the {what} of {width}x{height} needs at least {math.ceil(least / GiB * 10) / 10:.1f} GiB "
                         f"(its largest cuDNN workspace)", {"vram_GiB": least / GiB})
    fixed = probe["memory"]["ram_peak_MiB"] * MiB + RAM_MARGIN
    if ram_gib * GiB < fixed:
        decode = probe["memory"]["decode_host_MiB"] / 1024
        why = "the process without caches" + (f", {decode:.1f} GiB of it for the decode" if decode else "")
        raise Infeasible(f"RAM: {width}x{height} needs at least {math.ceil(fixed / GiB * 10) / 10:.1f} GiB ({why})",
                         {"ram_GiB": fixed / GiB})
    cache_budget = int(ram_gib * GiB - fixed)
    best = None
    relative, absolute = SLOT_MARGIN
    for count in [slots] if slots is not None else range(SLOTS, 0, -1):
        # The same VRAM budget for every count: a slot fewer is a resident block more. A
        # group's state (group_reserve) is charged whatever the count, and a group holds
        # each slot for its images' compute, so its best count may differ from one image's.
        layout = evaluate(inventory, machine, width, height, vram_gib, 0, 0, prompt_cached, caption_tokens,
                          vae_tiling=vae_tiling, prompt_cache_entries=prompt_cache_entries, slots=count,
                          staging=staging, images=images, step_cache=step_cache, img2img_steps=img2img_steps,
                          image_encoded=image_encoded)["layout"]
        if slots is None and layout["slots"] < count:
            continue  # this many do not fit: the next count is the same layout
        candidate = None
        for need in range(len(inventory.dit) - layout["resident_blocks"] + 1):
            result = evaluate(inventory, machine, width, height, vram_gib, cache_budget, need, prompt_cached,
                              caption_tokens, first_image, vae_tiling=vae_tiling, cached_now=cached_now,
                              prompt_cache_entries=prompt_cache_entries, slots=count, staging=staging,
                              images=images, step_cache=step_cache, img2img_steps=img2img_steps,
                              image_encoded=image_encoded)
            if result["layout"]["cached_dit_blocks"] < need:
                break
            if candidate is None or result["seconds"]["total"] < candidate["seconds"]["total"] - 0.01:
                candidate = result
        if best is None or candidate["seconds"]["total"] < best["seconds"]["total"] * (1 - relative) - absolute:
            best = candidate
    best["request"] = {"width": width, "height": height, "vram_GiB": vram_gib, "ram_GiB": ram_gib, "mode": "exact",
                       "prompt_cached": prompt_cached, "caption_tokens": caption_tokens, "images": images,
                       **({"img2img_steps": img2img_steps} if img2img_steps is not None else {})}
    best["profile"] = profile_of(inventory, vae_tiling, step_cache)
    best["exact"] = is_exact(best["profile"])
    return best


def _estimate(inventory, machine, layout, tokens, caption_tokens, width, height, cached, decodes,
              prompt_cached, cached_now, staging=STAGING, images=1, step_cache=(), img2img_steps=None,
              image_encode=None):
    warm = {u.name for u in cached}
    # Units entering the cache (all of them in the first image of a process) are read
    # from disk once, into their cache buffer, which is registered with the driver;
    # the cache serves them from their second read (steps 1 to 7).
    names = present = warm if cached_now is None else warm & set(cached_now)

    def where(item):
        return "cache" if item.name in names else "disk"

    # Text encoder: streamed layer by layer, compute is small, one pass (for a group,
    # each layer runs every prompt in turn while it is on the GPU).
    text = 0.0
    if not prompt_cached:
        units = [(where(u), u.host_bytes, images * (machine.text_layer_s + machine.dequant_seconds(u)), False,
                  machine.lossless_seconds(u)) for u in inventory.text]
        text = simulate(units, SLOTS, machine, staging=staging)[-1] + images * machine.text_extra_s

    # Transformer: the resident blocks arrive during the first step, each before its first
    # use; the first step also runs the context refiners (caption tokens only). A group runs
    # each block for every image while its weights are on the GPU: the compute of a unit is
    # the group's, its bytes are read once.
    count = len(inventory.dit)
    resident = {inventory.dit[i].name for i in spread_order(count)[:layout["resident"]]}
    # ConvRot: the modulated blocks run compiled (the noise refiners see the image tokens
    # only, as the main layers' share of them); the context refiners stay eager.
    block = machine.convrot_block_seconds(tokens) if inventory.compiled else machine.block_seconds(tokens)
    load = _sequential_loads([inventory.base], names, machine)  # the resident blocks arrive during the first step

    noise = len(inventory.refiners)  # the noise refiners come first, one per context refiner

    def step_units(first, skip=False):
        units = []
        for index, item in enumerate(inventory.dit):
            if skip and index >= noise:  # the step cache: the main layers do not run, nor load
                break
            if first and index == 2:
                refiner = machine.block_seconds(_round_up(caption_tokens, 32))
                units += [(where(r), r.host_bytes, images * (refiner + machine.dequant_seconds(r)), False,
                           machine.lossless_seconds(r)) for r in inventory.refiners]
            kind = where(item)
            if item.name in resident:
                kind = ("resident", kind) if first else "resident"
            # From the second step on, the context refiners (after the noise refiners)
            # check their inputs bitwise before reusing their output: the Python thread
            # waits for the GPU there (in a group, once per image, the GPU drained each time
            # but for the next image's launch).
            sync = not first and index == len(inventory.refiners) - 1
            # A compressed block is decoded once per load, for every image of a group.
            units.append((kind, item.host_bytes, images * (block + machine.dequant_seconds(item)), sync,
                          machine.lossless_seconds(item)))
        return units

    # A group launches each block once per image, and a streamed block's slot is released
    # after the last image's launch.
    launch = images * machine.launch_s
    first = (simulate(step_units(True), layout["slots"], machine, staging=staging, launch=launch)[-1]
             + machine.step0_extra_s + images * machine.step_extra_s)
    names = warm
    steady = simulate(step_units(False), layout["slots"], machine, steps=4, staging=staging, launch=launch)
    step = steady[-1] - steady[-2] + images * machine.step_extra_s
    denoise = first + ((STEPS if img2img_steps is None else img2img_steps) - 1) * step
    for skipped in step_cache:
        # A skipped step runs the noise refiners only; the step after it starts with
        # nothing prefetched beyond them, as a step after an idle pipeline.
        short = simulate(step_units(False, skip=True), layout["slots"], machine, staging=staging,
                         launch=launch)[-1] + machine.step_extra_s
        after = simulate(step_units(False), layout["slots"], machine, staging=staging, launch=launch)[-1] \
            + machine.step_extra_s
        denoise += short - step + (max(after, step) - step if skipped < STEPS else 0.0)

    # VAE decode, full frame or tile by tile: the decode in VRAM plus what its plans
    # put in host RAM. A workspace in host RAM is the least predictable part: the
    # range is on it.
    extra = sum(decode_seconds(p, machine) for _, p in decodes)
    scratch = machine.decode_scratch_s_per_GiB * sum(p["scratch_bytes"] for _, p in decodes) / GiB
    decode = images * (sum(machine.vae_seconds(pixels) for pixels, _ in decodes) + machine.decode_extra_s + extra)
    if image_encode is not None:  # the input image through the VAE encoder
        text += (ENCODE_DECODE_RATIO * machine.vae_seconds(width * height) + machine.decode_extra_s
                 + decode_seconds(image_encode, machine))
    pin = machine.pin_s_per_GiB * sum(u.host_bytes for u in cached if u.name not in present) / GiB
    total = text + load + denoise + decode + images * machine.other_s + pin
    low = total - images * (0.15 * extra + 0.25 * scratch)
    high = total + images * (0.15 * extra + 0.5 * scratch)
    return {"seconds": {"encode": round(text, 2), "load": round(load, 2), "denoise": round(denoise, 2),
                        "total_range": [round(low, 1), round(high, 1)],
                        "step": round(step, 3),
                        "first_step": round(first, 3), "decode": round(decode, 2),
                        "cache_fill_pin": round(pin, 2), "total": round(total, 2),
                        "per_image": round(total / images, 2)},
            "bound": "disk" if step > images * (sum(block + machine.dequant_seconds(u) for u in inventory.dit) * 1.05
                                                + machine.step_extra_s) else "compute"}


def format_plan(result):
    r, l, m, s = result["request"], result["layout"], result["memory"], result["seconds"]
    lines = [
        f"{r['width']}x{r['height']}  VRAM {r['vram_GiB']} GiB  RAM {r['ram_GiB']} GiB  mode {r['mode']}",
        f"  profile: transformer {result['profile']['dit']}, text encoder {result['profile']['text']}, "
        f"decode {result['profile']['decode']}"
        + (f", step cache {result['profile']['step_cache']}" if result["profile"].get("step_cache") else "")
        + ("" if result["exact"] else " (not exact)"),
        f"  transformer: {l['resident_blocks']} resident blocks, {l['slots']} slots, {l['tokens']} tokens",
        f"  RAM cache: {l['ram_cache_MiB'] / 1024:.1f} GiB ({l['cached_dit_blocks']} transformer blocks, "
        f"{l['cached_text_layers']} text layers)",
        f"  peaks: VRAM {m['vram_peak_MiB'] / 1024:.1f} GiB, RAM {m['ram_peak_MiB'] / 1024:.1f} GiB"
        + (f" (decode {m['decode_host_MiB'] / 1024:.1f} GiB in RAM)" if m["decode_host_MiB"] else ""),
        *([f"  group of {r['images']} images, run block by block: {s['per_image']:.1f} s per image"]
          if r.get("images", 1) > 1 else []),
        f"  time: {s['total']:.0f} s = encode {s['encode']:.1f} + denoise {s['denoise']:.1f} "
        f"(step {s['step']:.2f}, {result['bound']}) + decode {s['decode']:.1f}"
        + (f" + compile {s['compile']:.0f}" if s.get("compile") else "")
        + (f"; between {s['total_range'][0]:.0f} and {s['total_range'][1]:.0f} s (decode partly in host RAM)"
           if s["total_range"][1] > s["total"] + 0.5 else ""),
    ]
    return "\n".join(lines)


def ceil_gib(value, step=0.5):
    return math.ceil(value / step) * step


def fp8_component(snapshot, fp8_dir, component):
    """The directory of a complete FP8 conversion of ``component``, or None.

    Complete: ``tools/convert_fp8.py`` wrote ``CONVERSION_FP8.json`` (its last step),
    every tensor it records there and every shard of the index are there with a valid
    header, and its ``config.json`` is the base snapshot's config of ``component``
    (``models.copy_config_problem``: the runtime builds the model from it). A conversion
    that was interrupted, or is still running, is not offered; it never stops the bf16
    weights."""
    from . import models
    directory = Path(fp8_dir) / component
    if not (directory / "CONVERSION_FP8.json").is_file():
        return None
    try:
        if models.copy_config_problem(snapshot, directory, component):
            return None
        refs = index_directory(directory)
        tensors = json.loads((directory / "CONVERSION_FP8.json").read_text(encoding="utf-8")).get("tensors")
        if isinstance(tensors, dict) and any(name not in refs for name in tensors):
            return None
        for index in directory.glob("*.index.json"):
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            if any(name not in refs or Path(refs[name].path).name != shard for name, shard in weight_map.items()):
                return None
    except (OSError, ValueError, KeyError, AttributeError):
        return None
    return directory if refs else None


def fp8_inventory(snapshot, fp8_dir=None):
    """The inventory of the FP8 weights of ``tools/convert_fp8.py`` (default: the
    snapshot's directory with ``-fp8``), or None when no component is complete.

    A component without a complete conversion keeps the bf16 weights here, and
    ``dit_fp8`` / ``text_fp8`` say which ones are FP8: ``plan`` offers only those."""
    fp8_dir = Path(fp8_dir) if fp8_dir else Path(str(snapshot) + "-fp8")
    transformer = fp8_component(snapshot, fp8_dir, "transformer")
    text_encoder = fp8_component(snapshot, fp8_dir, "text_encoder")
    if transformer is None and text_encoder is None:
        return None
    try:
        return Inventory.from_snapshot(snapshot, transformer, text_encoder)
    except (OSError, ValueError, KeyError):
        return None


def lossless_component(snapshot, lossless_dir, component):
    """The directory of a complete compressed copy of ``component``, or None.

    Complete: ``tools/convert_lossless.py`` wrote ``CONVERSION_LOSSLESS.json`` (its last
    step) in the format this code decodes, every tensor of the index is there, and
    every tensor of the bf16 component is there too (compressed or not), and its
    ``config.json`` is the base snapshot's config of ``component``
    (``models.copy_config_problem``: the runtime builds the model from it)."""
    from . import models
    from .compress import FORMAT
    directory = Path(lossless_dir) / component
    try:
        record = json.loads((directory / "CONVERSION_LOSSLESS.json").read_text(encoding="utf-8"))
        if record.get("format") != FORMAT:
            return None
        if models.copy_config_problem(snapshot, directory, component):
            return None
        stored = index_directory(directory, packed=False)
        for index in directory.glob("*.index.json"):
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            if any(name not in stored or Path(stored[name].path).name != shard for name, shard in weight_map.items()):
                return None
        refs = gather_packed(stored)
        # Every tensor the conversion recorded, from its own record: the copy is judged
        # without the original, which may be gone or in quarantine.
        tensors = record.get("tensors")
        if isinstance(tensors, dict) and set(tensors) != set(refs):
            return None
        # Against the bf16 component only when it is complete and not recorded as damaged
        # (a shard in quarantine must not disable a healthy copy); a copy downloaded alone
        # (docs/models.md) was checked by its files' digests instead.
        original = _usable_original(snapshot, component)
        if original is not None and set(index_directory(original, packed=False)) != set(refs):
            return None
    except (OSError, ValueError, KeyError):
        return None
    return directory if refs else None


def _usable_original(snapshot, component):
    """The snapshot's bf16 ``component`` when it is complete and the model manager has not
    recorded it as damaged; otherwise None."""
    from . import models
    original = models.bf16_component(snapshot, component)
    if original is None or models._resolved(original) in models.damaged_directories(Path(snapshot).parent):
        return None
    return original


def lossless_inventory(snapshot, lossless_dir=None):
    """The inventory of the compressed weights of ``tools/convert_lossless.py`` (default:
    the snapshot's directory with ``-lossless``), or None when no component is complete.
    A component without a complete copy keeps the bf16 weights here (``weights()``)."""
    lossless_dir = Path(lossless_dir) if lossless_dir else Path(str(snapshot) + "-lossless")
    transformer = lossless_component(snapshot, lossless_dir, "transformer")
    text_encoder = lossless_component(snapshot, lossless_dir, "text_encoder")
    if transformer is None and text_encoder is None:
        return None
    try:
        return Inventory.from_snapshot(snapshot, transformer, text_encoder)
    except (OSError, ValueError, KeyError):
        return None


def installed_inventories(snapshot, found):
    """The planner's inventories for the installed weights ``found``
    (``models.planner_weights``): ``(inventory, fp8, lossless, convrot)``.

    The bf16 weights are not assumed: without them, ``inventory`` is built from installed
    weights of another kind, for the VAE and the model's shape. All are None when a
    transformer or a text encoder is missing altogether; a kind is None when not
    installed. ConvRot's inventory is marked as run by compiled blocks."""
    def first(kinds):
        return kinds.get("bf16") or next(iter(kinds.values()), None)

    dit, text = first(found.dit), first(found.text)
    if dit is None or text is None:
        return None, None, None, None

    def inventory(kind):
        if kind not in found.dit and kind not in found.text:
            return None
        try:
            return Inventory.from_snapshot(snapshot, found.dit.get(kind, dit), found.text.get(kind, text))
        except (OSError, ValueError, KeyError):
            return None

    convrot = inventory("convrot")
    if convrot is not None:
        convrot.compiled = True
    return Inventory.from_snapshot(snapshot, dit, text), inventory("fp8"), inventory("lossless"), convrot


def profile_code(profile):
    """Short tag of a profile: d = FP8 transformer, r = ConvRot transformer, x = FP8 text
    encoder, s = step cache, t = tiled decode; c = compressed transformer, k = compressed
    text encoder (both exact)."""
    return (("d" if profile["dit"] == "fp8" else "") + ("r" if profile["dit"] == "convrot" else "")
            + ("x" if profile["text"] == "fp8" else "") + ("s" if profile.get("step_cache") else "")
            + ("t" if profile["decode"] == "tiles" else "")
            + ("c" if profile["dit"] == "lossless" else "") + ("k" if profile["text"] == "lossless" else ""))


def table(inventory, machine, width, height, vrams, rams, **options):
    """(seconds, profile) per image over a grid of budgets; None where the request does not fit."""
    rows = []
    for vram in vrams:
        row = []
        for ram in rams:
            try:
                result = plan(inventory, machine, width, height, vram, ram, **options)
                row.append((result["seconds"]["per_image"], result["profile"]))
            except Infeasible:
                row.append(None)
        rows.append(row)
    return rows


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(prog="python -m zimage_consumer.budget",
                                     description="Plan an image from a VRAM and a RAM budget: configuration, "
                                                 "memory peaks and time, before running anything.")
    parser.add_argument("--snapshot", type=Path, default=Path("models/Z-Image-Turbo"))
    parser.add_argument("--machine", type=Path, required=True, help="profile from tools/calibrate.py")
    parser.add_argument("--size", default="1024x1024", help="WIDTHxHEIGHT")
    parser.add_argument("--vram", type=float, default=5.5, help="GiB for the whole device")
    parser.add_argument("--ram", type=float, default=8.0, help="GiB for the whole process")
    parser.add_argument("--same-prompt", action="store_true", help="the prompt was already encoded")
    parser.add_argument("--first-image", action="store_true", help="first image of the process (cache empty)")
    parser.add_argument("--table", action="store_true", help="seconds over a grid of VRAM and RAM budgets")
    parser.add_argument("--mode", choices=["exact", "performance"], default="exact")
    parser.add_argument("--fp8-dir", type=Path, help="performance: FP8 weights (default: SNAPSHOT-fp8)")
    parser.add_argument("--lossless-dir", type=Path,
                        help="compressed weights, exact (default: SNAPSHOT-lossless, when complete)")
    parser.add_argument("--no-lossless", action="store_true", help="plan with the bf16 weights only")
    parser.add_argument("--convrot-dir", type=Path,
                        help="performance: ConvRot's int8 transformer directory (SNAPSHOT-convrot/transformer), "
                             "checked as the engine checks it and planned as if Triton were installed and checked "
                             "(the engine plans it only then)")
    parser.add_argument("--images", type=int, default=1,
                        help="a group of this many images run together (docs/multi-image.md)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    width, height = (int(v) for v in args.size.lower().split("x"))
    # The weights that are installed, and their inventories, as the engine reads them
    # (Engine.refresh_weights): a bf16 transformer or text encoder is not assumed.
    from . import models
    found = models.planner_weights(args.snapshot, args.fp8_dir, args.lossless_dir, lossless=not args.no_lossless)
    found.dit.pop("convrot", None)
    if args.convrot_dir:  # checked as the engine checks it; planned as if Triton were checked
        convrot_dir = models.convrot_component(args.snapshot, args.convrot_dir)
        if convrot_dir is None:  # third re-review of 0.2.0: an incomplete ConvRot was planned
            print(f"--convrot-dir {args.convrot_dir}: not a complete ConvRot transformer for {args.snapshot} "
                  "(docs/models.md); not planned", file=sys.stderr)
        else:
            found.dit["convrot"] = convrot_dir
    inventory, fp8, lossless, convrot = installed_inventories(args.snapshot, found)
    if inventory is None:
        print(f"no transformer or no text encoder installed for {args.snapshot} (docs/models.md)")
        raise SystemExit(1)
    machine = Machine.load(args.machine)
    options = {"prompt_cached": args.same_prompt, "first_image": args.first_image, "mode": args.mode,
               "images": args.images, "allowed": found.allowed(), "lossless": lossless}
    if args.mode == "performance":
        options["fp8"], options["convrot"] = fp8, convrot
    if args.table:
        vrams = [v / 2 for v in range(6, 13)]  # 3.0 .. 6.0
        rams = [4, 6, 8, 10, 12, 16]
        grid = table(inventory, machine, width, height, vrams, rams, **options)
        print(f"{width}x{height}, {args.mode} mode, seconds per image ({machine.name}); rows VRAM GiB, "
              f"columns RAM GiB" + ("; d = FP8 transformer, r = ConvRot transformer, x = FP8 text encoder, "
                                    "s = step cache, t = tiled decode" if args.mode == "performance" else "")
              + ("; c = compressed transformer, k = compressed text encoder" if options.get("lossless") else ""))
        print("VRAM " + "".join(f"{r:>8}" for r in rams))
        for vram, row in zip(vrams, grid):
            cells = ["-" if c is None else f"{round(c[0])}{profile_code(c[1])}" for c in row]
            print(f"{vram:4.1f} " + "".join(f"{c:>8}" for c in cells))
        return
    try:
        result = plan(inventory, machine, width, height, args.vram, args.ram, **options)
    except Infeasible as error:
        print(f"does not fit: {error.reason}")
        raise SystemExit(1)
    print(json.dumps(result, indent=1) if args.json else format_plan(result))


if __name__ == "__main__":
    main()
