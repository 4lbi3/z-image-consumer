"""Run Z-Image-Turbo and record every intermediate tensor as shape, dtype and SHA-256.

The reference runtimes call the unmodified diffusers ``ZImagePipeline`` exactly as
the model card does (bf16, 9 scheduler steps, guidance 0, CUDA generator). Only
weight placement differs, using diffusers' own offloading, because the bf16
transformer (12.3 GB) does not fit a 12 GB GPU:

- ``group``: ``enable_group_offload`` block by block with a transfer stream
- ``sequential``: ``enable_sequential_cpu_offload`` (accelerate, leaf modules)
- ``hybrid``: text encoder and VAE wholly on the GPU as in the original,
  transformer with block-level group offload
- ``disk``: as ``group``, with the groups read from files on disk (``tools/oracle.py``):
  the reference on a machine whose RAM cannot hold the weights
- ``consumer``: the same pipeline with ``zimage_consumer.runtime`` streaming the
  weights from the checkpoint files under a VRAM budget; with ``--group N`` the items
  run N at a time as one group (``ConsumerRuntime.generate_group``,
  docs/multi-image.md), each recorded as when it runs alone

Hooks only copy tensors to the CPU; they do not change any computation. Each
item of the corpus produces a ``manifest.json`` with tensor signatures, phase
timings and memory peaks (process RSS, PyTorch allocator and whole device).
"""

import argparse
import faulthandler
import gc
import fnmatch
import signal
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time

import torch

# The model card's num_inference_steps=9 dates from diffusers <= 0.36, where the
# schedule ended with a no-op forward at sigma 0. Since diffusers PR #13730 the same
# eight sigmas (1, 0.875, ..., 0.125, shifted) are requested with 8 steps, matching
# the authors' native implementation (Tongyi-MAI/Z-Image, num_inference_steps=8).
STEPS = 8
GUIDANCE = 0.0


def signature(tensor):
    cpu = tensor.detach().to("cpu").contiguous()
    return {"shape": list(cpu.shape), "dtype": str(cpu.dtype).removeprefix("torch."),
            "sha256": hashlib.sha256(cpu.reshape(-1).view(torch.uint8).numpy()).hexdigest()}, cpu


class Recorder:
    def __init__(self, directory, save_tensors, save_only=None):
        self.directory = directory
        self.save_tensors = save_tensors
        self.save_only = save_only  # fnmatch patterns of the names to save; None: all
        self.tensors = {}
        self.saved = {}

    def __call__(self, name, tensor):
        if name in self.tensors:
            raise RuntimeError(f"{name} recorded twice")
        self.tensors[name], cpu = signature(tensor)
        if self.save_tensors and (self.save_only is None
                                  or any(fnmatch.fnmatch(name, p) for p in self.save_only)):
            self.saved[name] = cpu

    def flush(self):
        if self.save_tensors and self.saved:
            torch.save(self.saved, self.directory / "tensors.pt")


class DeviceSampler:
    """Whole-device memory of the GPU CUDA runs on, from nvidia-smi, sampled every 100 ms.

    The GPU is named by its UUID: with several GPUs, another card's memory must not count,
    and CUDA_VISIBLE_DEVICES numbers the devices differently from nvidia-smi."""

    def __init__(self, uuid=None):
        self.samples = []
        select = ["--id", uuid] if uuid else []
        self.process = subprocess.Popen(
            ["nvidia-smi", *select, "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "100"],
            stdout=subprocess.PIPE, text=True)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        for line in self.process.stdout:
            try:
                self.samples.append((time.monotonic(), int(line.strip())))
            except ValueError:
                pass

    def peak_between(self, start, end):
        values = [v for t, v in self.samples if start <= t <= end]
        return max(values) if values else None

    def stop(self):
        self.process.terminate()


def peak_rss_gib():
    if os.name == "nt":  # peak working set
        import psutil
        return psutil.Process().memory_info().peak_wset / 2**30
    # VmHWM, not ru_maxrss: the latter survives fork and exec, so a run started by a
    # large parent process (tools/calibrate.py) would report the parent's peak.
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024**2
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2


def machine_context(args):
    """The calibrated CUDA context of the machine profile, which the planner uses too; None without one."""
    if args.machine is None:
        return None
    from zimage_consumer import budget
    return budget.Machine.load(args.machine).context_bytes


def load_consumer(snapshot, args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from zimage_consumer.runtime import ConsumerRuntime
    if args.ram_gib is not None:  # the planner decides the cache before each image
        args.ram_cache_gib = 0.0
        args.cache_policy = "planned"
    runtime = ConsumerRuntime(snapshot, vram_budget_gib=args.vram_budget_gib, io=args.io,
                              ram_cache_gib=args.ram_cache_gib, slots=args.slots, resident=args.resident,
                              release_memory=not args.keep_gpu_memory,
                              prompt_cache_entries=args.prompt_cache_entries, prompt_cache_dir=args.prompt_cache_dir,
                              cache_policy=args.cache_policy, transformer_dir=args.transformer_dir,
                              text_encoder_dir=args.text_encoder_dir, vae_tiling=args.vae_tiling,
                              context_bytes=machine_context(args))
    if args.dit_slots is not None:
        runtime.configure_slots(args.dit_slots)
    return runtime


def load_reference(snapshot, runtime, offload_dir=None):
    if runtime == "disk":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import oracle
        return oracle.load(snapshot, offload_dir or Path(str(snapshot) + "-offload"), log=lambda m: print(m, flush=True))
    from diffusers import ZImagePipeline
    pipe = ZImagePipeline.from_pretrained(str(snapshot), torch_dtype=torch.bfloat16)
    cuda = torch.device("cuda")
    if runtime == "group":
        pipe.enable_group_offload(onload_device=cuda, offload_type="block_level",
                                  num_blocks_per_group=1, use_stream=True)
    elif runtime == "sequential":
        pipe.enable_sequential_cpu_offload()
    elif runtime == "hybrid":
        pipe.text_encoder.to(cuda)
        pipe.vae.to(cuda)
        pipe.transformer.enable_group_offload(onload_device=cuda, offload_type="block_level",
                                              num_blocks_per_group=1, use_stream=True)
    else:
        raise ValueError(runtime)
    return pipe


def instrument(pipe, record, trace_steps, step_hashes=True):
    """Attach recording hooks; returns a state dict the callbacks update.

    ``step_hashes=False``: nothing is recorded while the transformer runs. Every hash
    copies a tensor to the CPU, so the Python thread waits for the GPU there, and the
    weight loader stops once its free slots are filled; the denoise then runs as in
    ``Engine.generate``, with one synchronization at its end for the timing."""
    state = {"step": 0, "timestamps": {}}
    handles = []

    def text_pre(module, args, kwargs):
        record("text.input_ids", kwargs["input_ids"])
        record("text.attention_mask", kwargs["attention_mask"])
        state["timestamps"]["encode_start"] = time.monotonic()

    def text_post(module, args, kwargs, output):
        for index, hidden in enumerate(output.hidden_states):
            if hidden is not None:  # the consumer runtime does not compute the unused last state
                record(f"text.hidden_states.{index:02d}", hidden)
        state["timestamps"]["encode_end"] = time.monotonic()

    handles.append(pipe.text_encoder.register_forward_pre_hook(text_pre, with_kwargs=True))
    handles.append(pipe.text_encoder.register_forward_hook(text_post, with_kwargs=True))

    def transformer_pre(module, args, kwargs):
        x, t, captions = args[:3]
        step = state["step"]
        if step == 0:
            state["timestamps"]["denoise_start"] = time.monotonic()
        if not step_hashes:
            return
        if step == 0:
            for index, caption in enumerate(captions):
                record(f"prompt_embeds.{index}", caption)
        record(f"step{step}.timestep", t)
        record(f"step{step}.model_input", x[0])

    def transformer_post(module, args, kwargs, output):
        step = state["step"]
        if step_hashes:
            record(f"step{step}.model_output", output[0][0])
        elif step == STEPS - 1:
            torch.cuda.synchronize()  # the end of the denoise on the GPU, not of its launches
        state["timestamps"][f"step{step}_end"] = time.monotonic()
        state["step"] += 1

    handles.append(pipe.transformer.register_forward_pre_hook(transformer_pre, with_kwargs=True))
    handles.append(pipe.transformer.register_forward_hook(transformer_post, with_kwargs=True))

    blocks = [(f"noise_refiner.{i}", m) for i, m in enumerate(pipe.transformer.noise_refiner)]
    blocks += [(f"context_refiner.{i}", m) for i, m in enumerate(pipe.transformer.context_refiner)]
    blocks += [(f"layers.{i:02d}", m) for i, m in enumerate(pipe.transformer.layers)]
    for name, block in blocks:
        def block_post(module, args, output, name=name):
            if step_hashes and state["step"] in trace_steps:
                record(f"step{state['step']}.block.{name}", output)
        handles.append(block.register_forward_hook(block_post))

    original_prepare = pipe.prepare_latents

    def prepare_latents(*args, **kwargs):
        latents = original_prepare(*args, **kwargs)
        record("initial_latents", latents)
        return latents

    pipe.prepare_latents = prepare_latents

    original_decode = pipe.vae.decode

    def decode(latents, *args, **kwargs):
        state["timestamps"]["decode_start"] = time.monotonic()
        record("vae.decode_input", latents)
        result = original_decode(latents, *args, **kwargs)
        record("vae.decode_output", result[0] if isinstance(result, tuple) else result.sample)
        state["timestamps"]["decode_end"] = time.monotonic()
        return result

    pipe.vae.decode = decode

    def detach():
        for handle in handles:
            handle.remove()
        del pipe.prepare_latents  # back to the class methods
        del pipe.vae.decode

    state["detach"] = detach
    return state


def run_item(pipe, item, out, args, sampler):
    out.mkdir(parents=True, exist_ok=False)
    record = Recorder(out, args.save_tensors or bool(args.save_only), args.save_only)
    state = instrument(pipe, record, set(args.trace_steps), step_hashes=not args.no_step_hashes)

    def on_step_end(pipeline, step, timestep, tensors):
        if not args.no_step_hashes:
            record(f"step{step}.latents", tensors["latents"])
        return tensors

    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    generator = torch.Generator("cuda").manual_seed(item["seed"])
    with torch.inference_mode():
        result = pipe(prompt=item["prompt"], height=item["height"], width=item["width"],
                      num_inference_steps=STEPS, guidance_scale=GUIDANCE, generator=generator,
                      callback_on_step_end=on_step_end, callback_on_step_end_tensor_inputs=["latents"])
    torch.cuda.synchronize()
    finished = time.monotonic()
    state["detach"]()
    return finish_item(item, out, record, state, result.images[0], started, finished, sampler)


def finish_item(item, out, record, state, image, started, finished, sampler):
    """Save the image, record its pixels and build the manifest of one item."""
    image.save(out / "image.png")
    import numpy as np
    pixels = torch.from_numpy(np.asarray(image).copy())
    record("image.rgb8", pixels)
    record.flush()

    ts = state["timestamps"]
    phases = {
        "encode": (ts.get("encode_start"), ts.get("encode_end")),
        "denoise": (ts.get("denoise_start"), ts.get(f"step{state['step'] - 1}_end")),
        "decode": (ts.get("decode_start"), ts.get("decode_end")),
        "total": (started, finished),
    }
    step_ends = [ts[f"step{i}_end"] for i in range(state["step"])]
    step_starts = [ts["denoise_start"]] + step_ends[:-1]
    return {
        "item": item,
        "seconds": {name: round(b - a, 3) for name, (a, b) in phases.items() if a and b},
        "step_seconds": [round(b - a, 3) for a, b in zip(step_starts, step_ends)],
        "memory": {
            "torch_max_allocated_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            "torch_max_reserved_GiB": round(torch.cuda.max_memory_reserved() / 2**30, 3),
            "process_peak_rss_GiB": round(peak_rss_gib(), 3),
            "device_peak_MiB": {name: sampler.peak_between(a, b) for name, (a, b) in phases.items() if a and b},
        },
        "png_sha256": hashlib.sha256((out / "image.png").read_bytes()).hexdigest(),
        "tensors": record.tensors,
    }


def instrument_group(runtime, items, contexts, trace_steps, step_hashes=True):
    """Recording hooks for a group (``run_group``): the hooks on the shared modules record
    into the context of the image whose thread runs them. The text encoder runs in the
    group's first pass, once per distinct prompt: its tensors go to every image of that
    prompt; the images' own calls then reuse the pass's output and record nothing.
    ``step_hashes=False``: nothing is recorded during the denoise (``instrument``)."""
    from zimage_consumer import group
    handles = []

    def targets():
        worker = group.current()
        if worker is None:
            return []
        if isinstance(worker.tag, tuple):  # ("prompt", text): the text pass
            return [c for c, item in zip(contexts, items) if item["prompt"] == worker.tag[1]]
        return []

    def image():
        worker = group.current()
        return contexts[worker.tag] if worker is not None and isinstance(worker.tag, int) else None

    def text_pre(module, args, kwargs):
        for context in targets():
            context["record"]("text.input_ids", kwargs["input_ids"])
            context["record"]("text.attention_mask", kwargs["attention_mask"])
            context["state"]["timestamps"]["encode_start"] = time.monotonic()

    def text_post(module, args, kwargs, output):
        for context in targets():
            for index, hidden in enumerate(output.hidden_states):
                if hidden is not None:
                    context["record"](f"text.hidden_states.{index:02d}", hidden)
            context["state"]["timestamps"]["encode_end"] = time.monotonic()

    handles.append(runtime.text_encoder.register_forward_pre_hook(text_pre, with_kwargs=True))
    handles.append(runtime.text_encoder.register_forward_hook(text_post, with_kwargs=True))

    def transformer_pre(module, args, kwargs):
        context = image()
        x, t, captions = args[:3]
        record, state = context["record"], context["state"]
        step = state["step"]
        if step == 0:
            state["timestamps"]["denoise_start"] = time.monotonic()
        if not step_hashes:
            return
        if step == 0:
            for index, caption in enumerate(captions):
                record(f"prompt_embeds.{index}", caption)
        record(f"step{step}.timestep", t)
        record(f"step{step}.model_input", x[0])

    def transformer_post(module, args, kwargs, output):
        context = image()
        state = context["state"]
        if step_hashes:
            context["record"](f"step{state['step']}.model_output", output[0][0])
        elif state["step"] == STEPS - 1:
            torch.cuda.synchronize()  # the end of this image's denoise on the GPU
        state["timestamps"][f"step{state['step']}_end"] = time.monotonic()
        state["step"] += 1

    handles.append(runtime.transformer.register_forward_pre_hook(transformer_pre, with_kwargs=True))
    handles.append(runtime.transformer.register_forward_hook(transformer_post, with_kwargs=True))

    blocks = [(f"noise_refiner.{i}", m) for i, m in enumerate(runtime.transformer.noise_refiner)]
    blocks += [(f"context_refiner.{i}", m) for i, m in enumerate(runtime.transformer.context_refiner)]
    blocks += [(f"layers.{i:02d}", m) for i, m in enumerate(runtime.transformer.layers)]
    for name, block in blocks:
        def block_post(module, args, output, name=name):
            context = image()
            if step_hashes and context["state"]["step"] in trace_steps:
                context["record"](f"step{context['state']['step']}.block.{name}", output)
        handles.append(block.register_forward_hook(block_post))

    vae = runtime.vae
    original_decode = vae.decode

    def decode(latents, *args, **kwargs):
        context = image()
        context["state"]["timestamps"]["decode_start"] = time.monotonic()
        context["record"]("vae.decode_input", latents)
        result = original_decode(latents, *args, **kwargs)
        context["record"]("vae.decode_output", result[0] if isinstance(result, tuple) else result.sample)
        context["state"]["timestamps"]["decode_end"] = time.monotonic()
        return result

    vae.decode = decode

    def detach():
        for handle in handles:
            handle.remove()
        del vae.decode

    return detach


def run_group(runtime, items, outs, args, sampler):
    """Run ``items`` (one size) as one group; one manifest per item, as ``run_item`` makes."""
    contexts = []
    for item, out in zip(items, outs):
        out.mkdir(parents=True, exist_ok=False)
        contexts.append({"record": Recorder(out, args.save_tensors or bool(args.save_only), args.save_only),
                         "state": {"step": 0, "timestamps": {}}})
    detach = instrument_group(runtime, items, contexts, set(args.trace_steps), step_hashes=not args.no_step_hashes)

    def job(index):
        item, context = items[index], contexts[index]

        def run(pipe):
            original_prepare = pipe.prepare_latents

            def prepare_latents(*a, **k):
                latents = original_prepare(*a, **k)
                context["record"]("initial_latents", latents)
                return latents

            pipe.prepare_latents = prepare_latents

            def on_step_end(pipeline, step, timestep, tensors):
                if not args.no_step_hashes:
                    context["record"](f"step{step}.latents", tensors["latents"])
                return tensors

            generator = torch.Generator("cuda").manual_seed(item["seed"])
            result = pipe(prompt=item["prompt"], height=item["height"], width=item["width"],
                          num_inference_steps=STEPS, guidance_scale=GUIDANCE, generator=generator,
                          callback_on_step_end=on_step_end, callback_on_step_end_tensor_inputs=["latents"])
            torch.cuda.synchronize()
            context["finished"] = time.monotonic()
            return result.images[0]
        return run

    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    try:
        with torch.inference_mode():
            images = runtime.generate_group([item["prompt"] for item in items], [job(i) for i in range(len(items))])
    finally:
        detach()
    finished = time.monotonic()
    manifests = []
    for index, (item, out, context, image) in enumerate(zip(items, outs, contexts, images)):
        manifest = finish_item(item, out, context["record"], context["state"], image, started, finished, sampler)
        manifest["group"] = {"size": len(items), "index": index, "ids": [i["id"] for i in items],
                             "ready_seconds": round(context["finished"] - started, 3)}
        manifests.append(manifest)
    return manifests


def environment(args):
    import diffusers
    import transformers
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from zimage_consumer import provenance
    properties = torch.cuda.get_device_properties(0)
    conversion = args.snapshot / "CONVERSION.json"
    return {
        "runtime": args.runtime,
        "device": properties.name, "sm_count": properties.multi_processor_count,
        "device_memory_MiB": properties.total_memory >> 20, "gpu_uuid": provenance.gpu_uuid(),
        "driver": subprocess.run(["nvidia-smi", "--id", provenance.gpu_uuid() or "0",
                                  "--query-gpu=driver_version", "--format=csv,noheader"],
                                 capture_output=True, text=True).stdout.strip(),
        "code": provenance.code(), "model": provenance.snapshot(args.snapshot),
        "platform": platform.platform(), "python": sys.version.split()[0],
        "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "diffusers": diffusers.__version__, "transformers": transformers.__version__,
        "flags": {
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "matmul_bf16_reduced_precision": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "flash_sdp": torch.backends.cuda.flash_sdp_enabled(),
            "mem_efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "cudnn_sdp": torch.backends.cuda.cudnn_sdp_enabled(),
        },
        "env": {k: v for k, v in os.environ.items() if k.startswith(("PYTORCH_", "CUDA_", "CUBLAS", "NVIDIA_TF32"))},
        "snapshot": str(args.snapshot),
        "conversion_sha256": hashlib.sha256(conversion.read_bytes()).hexdigest() if conversion.exists() else None,
        "steps": STEPS, "guidance_scale": GUIDANCE,
    }


def expand_corpus(spec):
    """Every prompt at every resolution with the base seeds, extra seeds at 1024 only."""
    items = []
    for name, prompt in spec["prompts"].items():
        for resolution, (width, height) in spec["resolutions"].items():
            for seed in spec["seeds"]:
                items.append({"id": f"{name}-{resolution}-s{seed}", "prompt": prompt,
                              "width": width, "height": height, "seed": seed})
        for seed in spec.get("extra_seeds", {}).get(name, []):
            width, height = spec["resolutions"]["1024"]
            items.append({"id": f"{name}-1024-s{seed}", "prompt": prompt,
                          "width": width, "height": height, "seed": seed})
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--runtime", choices=["group", "sequential", "hybrid", "disk", "consumer"],
                        default="group")
    parser.add_argument("--offload-dir", type=Path,
                        help="disk: the staged group files (default: SNAPSHOT-offload; staged on first use)")
    parser.add_argument("--vram-budget-gib", type=float, default=5.5, help="consumer: whole-device budget")
    parser.add_argument("--io", choices=["direct", "buffered"], default="direct", help="consumer: file reads")
    parser.add_argument("--ram-cache-gib", type=float, default=0.0, help="consumer: pinned cache of weights")
    parser.add_argument("--ram-gib", type=float,
                        help="consumer: RAM budget of the whole process; the planner (zimage_consumer.budget) "
                             "sizes the cache for each image. Needs --machine")
    parser.add_argument("--machine", type=Path, help="consumer: machine profile from tools/calibrate.py")
    parser.add_argument("--mode", choices=["exact", "performance"], default="exact",
                        help="consumer with --ram-gib: performance lets the planner choose FP8 weights and the "
                             "tiled decode (not exact) when they save time")
    parser.add_argument("--fp8-dir", type=Path, help="performance: FP8 weights (default: SNAPSHOT-fp8)")
    parser.add_argument("--lossless-dir", type=Path,
                        help="consumer with --ram-gib: the planner chooses, for each image, between the bf16 "
                             "weights and these compressed ones (tools/convert_lossless.py; exact either way)")
    parser.add_argument("--slots", type=int, default=3, help="consumer: GPU buffers for streamed blocks")
    parser.add_argument("--dit-slots", type=int,
                        help="consumer: GPU buffers for streamed transformer blocks (default: --slots, or with "
                             "--ram-gib the planner's choice)")
    parser.add_argument("--resident", type=int, help="consumer: transformer blocks kept on the GPU")
    parser.add_argument("--cache-policy", choices=["adaptive", "dit-first", "planned"], default="adaptive",
                        help="consumer: what the RAM cache holds first")
    parser.add_argument("--transformer-dir", type=Path, help="consumer: other transformer weights (e.g. FP8)")
    parser.add_argument("--text-encoder-dir", type=Path, help="consumer: other text encoder weights (e.g. FP8)")
    parser.add_argument("--vae-tiling", choices=["auto", "off", "on", "exact"], default="auto",
                        help="consumer: tiled VAE decode (not exact); auto = only if the full decode does not fit; exact = full frame at any budget, overflowing to host RAM")
    parser.add_argument("--keep-gpu-memory", action="store_true",
                        help="consumer: keep the allocator's cached blocks between phases (no empty_cache)")
    parser.add_argument("--prompt-cache-entries", type=int, default=0,
                        help="consumer: text encoder outputs kept in memory (0: off)")
    parser.add_argument("--prompt-cache-dir", type=Path, help="consumer: directory for text encoder outputs")
    parser.add_argument("--max-rss-gib", type=float,
                        help="Fail (exit 2) after the first item whose process peak RSS exceeds this")
    parser.add_argument("--sdpa", choices=["default", "no-flash"], default="default",
                        help="Attention backends allowed (no-flash: a numerically different, equally valid run)")
    parser.add_argument("--items", nargs="*", help="Corpus ids (default: all)")
    parser.add_argument("--trace-steps", type=int, nargs="*", default=[0],
                        help="Steps whose 34 block outputs are recorded")
    parser.add_argument("--group", type=int, default=1,
                        help="consumer: run the items N at a time as one group (docs/multi-image.md); "
                             "the items of a group must share one size")
    parser.add_argument("--no-step-hashes", action="store_true",
                        help="Record nothing during the denoise (no synchronization, as in production); the "
                             "steps before the last are then timed as launched, not as run")
    parser.add_argument("--save-tensors", action="store_true")
    parser.add_argument("--save-only", nargs="+", metavar="PATTERN",
                        help="save only these tensors (fnmatch patterns), e.g. vae.decode_input")
    args = parser.parse_args()
    if args.sdpa == "no-flash":
        torch.backends.cuda.enable_flash_sdp(False)
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1, all_threads=True)  # stack dump on demand

    if args.ram_gib is not None and (args.machine is None or args.runtime != "consumer"):
        parser.error("--ram-gib needs --runtime consumer and --machine")
    if args.group < 1 or (args.group > 1 and args.runtime != "consumer"):
        parser.error("--group N needs N >= 1, and --runtime consumer above 1")
    if args.mode == "performance" and (args.ram_gib is None or args.transformer_dir or args.text_encoder_dir):
        parser.error("--mode performance needs --ram-gib, and chooses the weights itself")
    if args.lossless_dir and (args.ram_gib is None or args.transformer_dir or args.text_encoder_dir):
        parser.error("--lossless-dir needs --ram-gib, and chooses the weights itself")
    corpus = expand_corpus(json.loads(args.corpus.read_text(encoding="utf-8")))
    if args.items:
        by_id = {item["id"]: item for item in corpus}
        missing = [name for name in args.items if name not in by_id]
        if missing:
            parser.error(f"unknown items: {missing}")
        corpus = [by_id[name] for name in args.items]  # in the order given
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from zimage_consumer.provenance import gpu_uuid
    sampler = DeviceSampler(gpu_uuid())
    load_start = time.monotonic()
    runtime = None
    if args.runtime == "consumer":
        runtime = load_consumer(args.snapshot, args)
        pipe = runtime.pipeline
    else:
        pipe = load_reference(args.snapshot, args.runtime, args.offload_dir)
    load_seconds = time.monotonic() - load_start
    env = environment(args)
    planner = None
    fp8 = loaded = lossless = None
    directories = {}
    if args.ram_gib is not None:
        from zimage_consumer import budget
        planner = (budget.Inventory.from_snapshot(args.snapshot, args.transformer_dir, args.text_encoder_dir),
                   budget.Machine.load(args.machine))
        if args.mode == "performance":
            fp8 = budget.fp8_inventory(args.snapshot, args.fp8_dir)
            directories["fp8"] = args.fp8_dir or Path(str(args.snapshot) + "-fp8")
        if args.lossless_dir:
            lossless = budget.lossless_inventory(args.snapshot, args.lossless_dir)
            if lossless is None:
                sys.exit(f"{args.lossless_dir}: no complete compressed component (tools/convert_lossless.py)")
            directories["lossless"] = args.lossless_dir
    try:
        chunks = [corpus[i:i + args.group] for i in range(0, len(corpus), args.group)]
        position = 0
        for chunk in chunks:
            if len({(i["width"], i["height"]) for i in chunk}) > 1:
                sys.exit(f"--group: the items {[i['id'] for i in chunk]} do not share one size")
            outs = [args.output / item["id"] for item in chunk]
            plan = None
            rebuild = None
            if planner is not None:
                caption = max(runtime.caption_tokens(item["prompt"]) for item in chunk)
                first = chunk[0]
                try:
                    plan = budget.plan(*planner, first["width"], first["height"], args.vram_budget_gib, args.ram_gib,
                                       caption_tokens=caption, cached_now=runtime.cached_units(), mode=args.mode,
                                       fp8=fp8, loaded=loaded, prompt_cache_entries=args.prompt_cache_entries,
                                       slots=args.dit_slots, images=len(chunk), lossless=lossless)
                except budget.Infeasible as error:
                    # Recorded, so that a gate can tell an expected refusal from a missing run.
                    for item, out in zip(chunk, outs):
                        out.mkdir(parents=True, exist_ok=False)
                        (out / "refused.json").write_text(json.dumps(
                            {"item": item, "reason": error.reason, "needs": error.needs,
                             "vram_gib": args.vram_budget_gib, "ram_gib": args.ram_gib, "mode": args.mode,
                             "group": len(chunk)}, indent=1), encoding="utf-8")
                        print(f"{item['id']}: refused, does not fit: {error.reason}", flush=True)
                    continue
                if args.mode == "performance" or lossless is not None:
                    profile = plan["profile"]
                    weights = {"dit": profile["dit"], "text": profile["text"]}
                    if weights != (loaded or {"dit": "bf16", "text": "bf16"}):
                        # Other weights: a new runtime (the old one's caches are freed first).
                        rebuild = time.monotonic()
                        runtime.close()
                        runtime = pipe = None
                        gc.collect()
                        args.transformer_dir = (directories[profile["dit"]] / "transformer"
                                                if profile["dit"] != "bf16" else None)
                        args.text_encoder_dir = (directories[profile["text"]] / "text_encoder"
                                                 if profile["text"] != "bf16" else None)
                        runtime = load_consumer(args.snapshot, args)
                        pipe = runtime.pipeline
                        args.transformer_dir = args.text_encoder_dir = None
                        rebuild = time.monotonic() - rebuild
                        if loaded is None:  # the first weights of the process: part of the load
                            load_seconds += rebuild
                            rebuild = None
                    loaded = weights
                    runtime.vae_tiling = profile["decode"]
                runtime.configure_cache(plan["runtime"]["ram_cache_gib"] * 2**30, plan["runtime"]["dit_cache_blocks"])
                runtime.configure_slots(plan["runtime"]["slots"])
                print(budget.format_plan(plan), flush=True)
            if len(chunk) == 1:
                manifests = [run_item(pipe, chunk[0], outs[0], args, sampler)]
            else:
                manifests = run_group(runtime, chunk, outs, args, sampler)
            report = runtime.take_report() if runtime is not None else None
            for item, out, manifest in zip(chunk, outs, manifests):
                if plan is not None:
                    manifest["plan"] = plan
                if rebuild is not None:  # part of this image's time, as the plan counts it
                    manifest["seconds"]["rebuild"] = round(rebuild, 3)
                    manifest["seconds"]["total"] = round(manifest["seconds"]["total"] + rebuild, 3)
                manifest["environment"] = env
                manifest["load_seconds"] = round(load_seconds, 1)
                manifest["position_in_process"] = position
                position += 1
                if report is not None:
                    manifest["runtime_report"] = report  # the group's, in each of its manifests
                (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
                print(f"{item['id']}: {manifest['seconds']} png {manifest['png_sha256'][:16]}", flush=True)
            rss = manifests[-1]["memory"]["process_peak_rss_GiB"]
            if args.max_rss_gib is not None and rss > args.max_rss_gib:
                print(f"peak RSS {rss} GiB exceeds --max-rss-gib {args.max_rss_gib}", flush=True)
                sys.exit(2)
    finally:
        sampler.stop()


if __name__ == "__main__":
    main()
