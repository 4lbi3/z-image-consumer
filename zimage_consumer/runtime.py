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
- VAE: only the decoder is loaded, for the duration of the decode.
- Phases are sequential: text encoder, then transformer, then VAE, and each frees
  its GPU memory before the next begins.
"""

from contextlib import contextmanager
from pathlib import Path
import time

import torch
from accelerate import init_empty_weights
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, ZImagePipeline, ZImageTransformer2DModel
from transformers import Qwen2Tokenizer, Qwen3Config, Qwen3Model
from transformers.modeling_outputs import BaseModelOutputWithPast

from .streaming import Engine, StreamPhase, Unit
from .weights import index_directory

MiB = 2**20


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


class StreamedTextEncoder(torch.nn.Module):
    """Calls the Qwen3 model and returns hidden states indexed like the original's."""

    def __init__(self, runtime, model):
        super().__init__()
        self.runtime = runtime
        self.model = model

    @property
    def dtype(self):
        return torch.bfloat16

    def forward(self, input_ids=None, attention_mask=None, output_hidden_states=None, **kwargs):
        with self.runtime.text_phase():
            output = self.model(input_ids=input_ids, attention_mask=attention_mask,
                                output_hidden_states=True, **kwargs)
        # The original returns 37 states and the pipeline takes [-2], the output of
        # layer 34. The final, normalized state is never used and is not computed.
        return BaseModelOutputWithPast(last_hidden_state=output.hidden_states[-1],
                                       hidden_states=tuple(output.hidden_states) + (None,))


class CachedRefiner(torch.nn.Module):
    """A context-refiner block that reuses its output for bitwise identical inputs."""

    def __init__(self, block):
        super().__init__()
        self.block = block
        self.inputs = None
        self.output = None
        self.allow_reuse = False
        self.hits = 0

    def forward(self, x, attn_mask, freqs_cis, *args):
        if args:
            raise NotImplementedError("context refiner called with modulation inputs")
        if (self.allow_reuse and self.output is not None
                and all(_bitwise_equal(a, b) for a, b in zip(self.inputs, (x, attn_mask, freqs_cis)))):
            self.hits += 1
            return self.output
        output = self.block(x, attn_mask, freqs_cis)
        self.inputs = tuple(None if t is None else t.clone() for t in (x, attn_mask, freqs_cis))
        self.output = output
        return output

    def clear(self):
        self.inputs = self.output = None


class StreamedAutoencoderKL(AutoencoderKL):
    """AutoencoderKL whose decoder weights are loaded only around ``decode``."""

    runtime = None

    def decode(self, *args, **kwargs):
        with self.runtime.decode_phase():
            return super().decode(*args, **kwargs)


class ConsumerZImagePipeline(ZImagePipeline):
    @property
    def _execution_device(self):
        return torch.device("cuda")


class ConsumerRuntime:
    def __init__(self, snapshot, vram_budget_gib=5.5, io="direct", ram_cache_gib=0.0,
                 slots=3, staging=2, resident=None, cap_allocator=True, reserve_mib_per_token=0.14,
                 reserve_base_mib=160, overhead_margin_mib=384):
        self.snapshot = Path(snapshot)
        self.options = dict(vram_budget_gib=vram_budget_gib, io=io, ram_cache_gib=ram_cache_gib, slots=slots,
                            staging=staging, resident=resident, cap_allocator=cap_allocator,
                            reserve_mib_per_token=reserve_mib_per_token, reserve_base_mib=reserve_base_mib,
                            overhead_margin_mib=overhead_margin_mib)
        torch.cuda.init()
        torch.empty(1, device="cuda")
        free, total = torch.cuda.mem_get_info()
        self.device_total = total
        self.context_bytes = total - free - torch.cuda.memory_reserved()
        self.allocator_cap = int(vram_budget_gib * 2**30) - self.context_bytes - overhead_margin_mib * MiB
        if cap_allocator:
            torch.cuda.set_per_process_memory_fraction(self.allocator_cap / total)

        self._build_text_encoder()
        self._build_transformer()
        self._build_vae()
        units = self.text_units + self.dit_step_units + self.refiner_units + [self.dit_base, self.vae_unit]
        self.engine = Engine(max(u.host_bytes for u in units), io=io, staging_count=staging,
                             cache_bytes=int(ram_cache_gib * 2**30))
        self.slots = slots
        self.resident_override = resident
        self.reserve = (reserve_mib_per_token, reserve_base_mib)
        self.text = None
        self.dit = None
        self.plans = []

        tokenizer = Qwen2Tokenizer.from_pretrained(self.snapshot / "tokenizer")
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(self.snapshot / "scheduler")
        self.pipeline = ConsumerZImagePipeline(scheduler=scheduler, vae=self.vae, text_encoder=self.text_encoder,
                                               tokenizer=tokenizer, transformer=self.transformer)

    # ---- construction -------------------------------------------------------------

    def _build_text_encoder(self):
        refs = index_directory(self.snapshot / "text_encoder")
        config = Qwen3Config.from_pretrained(self.snapshot / "text_encoder")
        config.num_hidden_layers -= 1  # the last layer only feeds hidden_states[-1]
        config._attn_implementation = "sdpa"
        model = _empty_module(lambda: Qwen3Model(config))
        model.embed_tokens = RowEmbedding(refs["model.embed_tokens.weight"])
        model.norm = torch.nn.Identity()
        _buffers_to_cuda(model)
        self.text_units = []
        for index, layer in enumerate(model.layers):
            names = {name: refs[f"model.layers.{index}.{name}"] for name, _ in layer.named_parameters()}
            unit = Unit(f"text.layers.{index}", layer, names)
            self._hook(unit, lambda: self.text)
            self.text_units.append(unit)
        self.text_encoder = StreamedTextEncoder(self, model)

    def _build_transformer(self):
        refs = index_directory(self.snapshot / "transformer")
        config = ZImageTransformer2DModel.load_config(self.snapshot / "transformer")
        model = _empty_module(lambda: ZImageTransformer2DModel.from_config(config))
        blocks = [(f"noise_refiner.{i}", m) for i, m in enumerate(model.noise_refiner)]
        blocks += [(f"layers.{i}", m) for i, m in enumerate(model.layers)]
        self.dit_step_units = []
        for prefix, block in blocks:
            names = {name: refs[f"{prefix}.{name}"] for name, _ in block.named_parameters()}
            unit = Unit(f"dit.{prefix}", block, names)
            self._hook(unit, lambda: self.dit)
            self.dit_step_units.append(unit)
        self.refiner_units = []
        refiners = []
        for i, block in enumerate(model.context_refiner):
            names = {name: refs[f"context_refiner.{i}.{name}"] for name, _ in block.named_parameters()}
            unit = Unit(f"dit.context_refiner.{i}", block, names)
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
        self.vae = model

    def _hook(self, unit, phase):
        def pre(module, args):
            current = phase()
            if current is not None and unit not in current["resident"]:
                current["stream"].acquire(unit)

        def post(module, args, output):
            current = phase()
            if current is not None and unit not in current["resident"]:
                current["stream"].release(unit)

        unit.module.register_forward_pre_hook(pre)
        unit.module.register_forward_hook(post)

    # ---- phases ---------------------------------------------------------------------

    @contextmanager
    def text_phase(self):
        started = time.monotonic()
        stream = StreamPhase(self.engine, self.text_units, self.slots)
        self.text = {"stream": stream, "resident": set()}
        stream.extend(self.text_units)
        try:
            yield
        finally:
            stream.close()
            self.text = None
            torch.cuda.empty_cache()
            self.plans.append({"phase": "text", "seconds": round(time.monotonic() - started, 3)})

    def activation_reserve(self, tokens):
        per_token, base = self.reserve
        return int((per_token * tokens + base) * MiB)

    def _transformer_pre_hook(self, module, args):
        x, t, captions = args[:3]
        # Within one transformer phase the context refiner may reuse its output; it
        # still checks that its inputs are bitwise identical to the stored ones.
        reuse = self.dit is not None
        for refiner in self.refiners:
            refiner.allow_reuse = reuse
        if self.dit is None:
            self._begin_transformer(x, captions)
            first = [u for u in self.dit["order"] if u not in self.dit["resident"]]
            self.dit["stream"].extend(first)
        # Prefetch the next step: the same blocks, without the context refiner.
        self.dit["stream"].extend(self.dit["streamed"])

    def _begin_transformer(self, x, captions):
        started = time.monotonic()
        image_tokens = sum(int(xi.shape[-1] * xi.shape[-2]) // 4 for xi in x)
        caption_tokens = sum(-(-len(c) // 32) * 32 for c in captions)
        tokens = image_tokens + caption_tokens
        unit_bytes = max(u.device_bytes for u in self.dit_step_units)
        fixed = self.dit_base.device_bytes + self.slots * unit_bytes
        available = self.allocator_cap - fixed - self.activation_reserve(tokens)
        count = len(self.dit_step_units)
        resident_count = self.resident_override
        if resident_count is None:
            resident_count = max(0, min(count, available // unit_bytes))
        # Spread the resident blocks so streamed loads overlap resident computation.
        chosen = {round((i + 0.5) * count / resident_count - 0.5) for i in range(resident_count)} if resident_count else set()
        resident = {self.dit_step_units[i] for i in chosen}
        for refiner in self.refiners:
            refiner.clear()
        buffers = [self.engine.load_resident(self.dit_base)]
        buffers += [self.engine.load_resident(unit) for unit in self.dit_step_units if unit in resident]
        streamed = [u for u in self.dit_step_units if u not in resident]
        stream = StreamPhase(self.engine, streamed + self.refiner_units, self.slots)
        # First step: noise refiners, then the context refiners, then the layers.
        order = self.dit_step_units[:2] + self.refiner_units + self.dit_step_units[2:]
        self.dit = {"stream": stream, "resident": resident, "buffers": buffers, "streamed": streamed,
                    "order": order, "started": started}
        self.plans.append({"phase": "transformer", "tokens": tokens, "resident_blocks": len(resident),
                           "resident_names": sorted(u.name for u in resident),
                           "allocator_cap_MiB": self.allocator_cap // MiB,
                           "activation_reserve_MiB": self.activation_reserve(tokens) // MiB,
                           "load_seconds": round(time.monotonic() - started, 3)})

    def _end_transformer(self):
        if self.dit is None:
            return
        self.dit["stream"].close()
        for unit in self.dit["resident"]:
            unit.unbind()
        self.dit_base.unbind()
        for refiner in self.refiners:
            self.plans[-1].setdefault("refiner_hits", 0)
            self.plans[-1]["refiner_hits"] += refiner.hits
            refiner.hits = 0
            refiner.clear()
        self.plans[-1]["seconds"] = round(time.monotonic() - self.dit["started"], 3)
        self.dit = None
        torch.cuda.empty_cache()

    @contextmanager
    def decode_phase(self):
        self._end_transformer()
        started = time.monotonic()
        buffer = self.engine.load_resident(self.vae_unit)
        try:
            yield
        finally:
            self.vae_unit.unbind()
            del buffer
            torch.cuda.empty_cache()
            self.plans.append({"phase": "vae", "seconds": round(time.monotonic() - started, 3)})

    def take_report(self):
        report = {"options": self.options, "context_MiB": self.context_bytes // MiB,
                  "allocator_cap_MiB": self.allocator_cap // MiB, "phases": self.plans,
                  "io": self.engine.stats.as_dict(), "ram_cache_MiB": self.engine.host.cache_used // MiB}
        self.plans = []
        self.engine.stats = type(self.engine.stats)()
        return report
