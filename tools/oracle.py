"""The original pipeline with its weights offloaded to disk: a same-device reference on small machines.

``ZImagePipeline`` runs unmodified, with diffusers' own block-level group offloading and
``offload_to_disk_path``: each block group lives in a safetensors file and is read from disk
when the forward pass reaches it, on a transfer stream, as in the ``group`` runtime of
``tools/capture.py``. Only weight placement differs from the original, and weight placement
was shown not to change a bit (docs/references.md).

Three things are not diffusers' defaults, and all concern where the weights wait, not what is
computed:

- **One directory per component.** ``ZImagePipeline.enable_group_offload`` gives every
  component the same ``offload_to_disk_path``, and the file names come from the block names
  alone, so the text encoder's ``layers.0`` and the transformer's ``layers.0`` would share a
  file. diffusers writes a file only if it does not exist yet, so the second component would
  silently read the first one's weights. Each component gets its own directory here.
- **Staging, then an empty skeleton.** The first use loads each component with
  ``from_pretrained`` (bf16, as ``ZImagePipeline.from_pretrained(torch_dtype=bf16)`` does), lets
  diffusers write its groups to disk, and frees it before loading the next: the peak is one
  component, the transformer's 12.3 GB, not the 20 GB of the whole pipeline. Later processes
  build the components on the meta device and give every parameter and buffer the dtype and
  shape it had when staged. ``load`` checks that each of them belongs to a group, so every
  value the computation reads comes from the staged files.
- **Placeholders without memory.** Between two forward passes diffusers leaves in each tensor
  ``torch.empty_like(tensor, device="cpu")``. Nothing reads it, but on Windows an untouched
  allocation is still committed: with every group offloaded that is 19 GiB of commit charge,
  which a 24 GB laptop with a browser open may not have. ``ModuleGroup._offload_to_disk`` is
  wrapped to put a one-element CPU tensor expanded to the same shape and dtype there instead.
  (A meta tensor would take no memory either, but PyTorch refuses to swap a meta tensor's data
  for a CUDA one, which is how diffusers onloads.)

``stage.json`` records the library versions, the snapshot files and the group files. A
directory staged by another snapshot or other versions is refused: stage it again.

The directory is this tool's own. Staging refuses a directory that overlaps the snapshot,
or that holds anything but a previous stage. It writes into ``DIRECTORY.staging`` and
replaces the previous stage only once the new one has been checked, so an interrupted run
leaves the previous stage and everything else as they were. The previous stage is moved
to ``DIRECTORY.old`` for the swap; when the swap is interrupted between the two renames,
the next run moves it back before deleting anything.

``stage.json`` also records the SHA-256 of every group file. Loading and ``--check`` read
the group files again and refuse a stage whose bytes changed, even at the same size (about
20 GB to read: a minute or two). A stage recorded without digests is staged again.
"""

import argparse
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import time

import torch

COMPONENTS = ("text_encoder", "transformer", "vae")
STAGE_FILE = "stage.json"
MARKER = ".z-image-consumer-oracle"
CUDA = torch.device("cuda")
CPU = torch.device("cpu")
META = torch.device("meta")


def placeholder(tensor):
    """A CPU tensor of the same shape and dtype backed by one element: what an offloaded tensor holds."""
    return torch.empty((), dtype=tensor.dtype).expand(tensor.shape)


def light_placeholders():
    """Make diffusers' disk offload leave placeholders that take no memory (see the module docstring)."""
    from diffusers.hooks.group_offloading import ModuleGroup
    original = ModuleGroup._offload_to_disk
    if getattr(original, "light_placeholders", False):
        return

    def offload_to_disk(self):
        original(self)
        for tensor in self.tensor_to_key:
            tensor.data = placeholder(tensor.data)

    offload_to_disk.light_placeholders = True
    ModuleGroup._offload_to_disk = offload_to_disk


def versions():
    import diffusers
    import safetensors
    import transformers
    return {"torch": torch.__version__, "diffusers": diffusers.__version__,
            "transformers": transformers.__version__, "safetensors": safetensors.__version__}


def snapshot_files(snapshot, name):
    """Name, size and modification time of a component's files: enough to notice another snapshot."""
    return {str(path.relative_to(snapshot)).replace("\\", "/"): [path.stat().st_size, int(path.stat().st_mtime)]
            for path in sorted((snapshot / name).rglob("*")) if path.is_file()}


def component_class(snapshot, name):
    library, class_name = json.loads((snapshot / "model_index.json").read_text(encoding="utf-8"))[name]
    return getattr(importlib.import_module(library), class_name)


def offload(model, directory):
    """The call ZImagePipeline.enable_group_offload makes for each component, with this component's directory."""
    light_placeholders()
    kwargs = dict(onload_device=CUDA, offload_device=CPU, offload_type="block_level",
                  num_blocks_per_group=1, use_stream=True, offload_to_disk_path=str(directory))
    if hasattr(model, "enable_group_offload"):
        model.enable_group_offload(**kwargs)
    else:  # transformers models, as in DiffusionPipeline.enable_group_offload
        from diffusers.hooks import apply_group_offloading
        apply_group_offloading(module=model, **kwargs)


def tensor_layout(model):
    layout = {}
    for kind, items in (("param", model.named_parameters(remove_duplicate=False)),
                        ("buffer", model.named_buffers(remove_duplicate=False))):
        for name, tensor in items:
            layout[name] = [kind, str(tensor.dtype).removeprefix("torch."), list(tensor.shape)]
    # the attention backend a transformers model chose when it was built
    layout["config._attn_implementation"] = getattr(getattr(model, "config", None), "_attn_implementation", None)
    return layout


def inside(path, directory):
    return path == directory or directory in path.parents


def foreign_entries(directory):
    """What, in a directory, a stage of this tool would not hold."""
    allowed = {MARKER, STAGE_FILE, *COMPONENTS}
    foreign = [entry.name for entry in directory.iterdir() if entry.name not in allowed]
    for name in COMPONENTS:
        component = directory / name
        if component.is_file():
            foreign.append(name)
        elif component.is_dir():
            foreign += [f"{name}/{entry.name}" for entry in component.iterdir()
                        if not (entry.is_file() and entry.name.startswith("group_") and entry.suffix == ".safetensors")]
    return foreign


def check_target(snapshot, directory):
    """Refuse, before anything is written or deleted, a directory that is not ours to replace."""
    snapshot, directory = snapshot.resolve(), directory.resolve()
    if inside(directory, snapshot) or inside(snapshot, directory):
        raise SystemExit(f"{directory} overlaps the snapshot {snapshot}: choose another directory")
    if not directory.exists():
        return
    if not directory.is_dir():
        raise SystemExit(f"{directory} is a file")
    if not any(directory.iterdir()):
        return
    owned = (directory / MARKER).exists() or (directory / STAGE_FILE).exists()
    foreign = foreign_entries(directory)
    if not owned or foreign:
        raise SystemExit(f"{directory} holds files that are not a stage of this tool "
                         f"({(foreign or ['no stage record'])[:5]}): choose another directory")


def file_sha256(path, chunk=64 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def recover(snapshot, directory, log=print):
    """A swap interrupted between its two renames: the previous stage is in ``.old`` and the
    directory is gone. Move it back, before anything is deleted."""
    old = directory.with_name(directory.name + ".old")
    if old.exists() and not directory.exists():
        check_target(snapshot, old)
        os.replace(old, directory)
        log(f"restored the previous stage from {old}")


def stage(snapshot, directory, log=print):
    """Write every component's groups to disk with diffusers' own offloading, one component at a time."""
    check_target(snapshot, directory)
    recover(snapshot, directory, log)
    work = directory.with_name(directory.name + ".staging")
    old = directory.with_name(directory.name + ".old")
    # Leftovers of an interrupted run, ours by the same checks. After recover(), ".old" exists
    # only beside a directory in place: a swap that finished but was not cleaned up.
    for path in (work, old):
        check_target(snapshot, path)
        if path.exists():
            shutil.rmtree(path)
    work.mkdir(parents=True)
    (work / MARKER).touch()
    record = {"snapshot": str(snapshot.resolve()), "versions": versions(), "components": {}}
    for name in COMPONENTS:
        start = time.monotonic()
        model = component_class(snapshot, name).from_pretrained(snapshot / name, torch_dtype=torch.bfloat16)
        loaded = time.monotonic() - start
        layout = tensor_layout(model)
        offload(model, work / name)  # writes the group files
        del model
        gc.collect()
        groups = {path.name: [path.stat().st_size, file_sha256(path)]
                  for path in sorted((work / name).glob("*.safetensors"))}
        record["components"][name] = {"files": snapshot_files(snapshot, name), "tensors": layout, "groups": groups}
        log(f"staged {name}: {len(groups)} groups, {sum(size for size, _ in groups.values()) / 2**30:.2f} GiB "
            f"(load {loaded:.1f} s, total {time.monotonic() - start:.1f} s)")
    (work / STAGE_FILE).write_text(json.dumps(record, indent=1), encoding="utf-8")
    checked, reason = check_stage(snapshot, work)
    if checked is None:
        raise RuntimeError(f"the new stage in {work} does not check: {reason}")
    if directory.exists():
        os.replace(directory, old)
        try:
            os.replace(work, directory)
        except BaseException:
            os.replace(old, directory)  # if this fails too, recover() puts it back next time
            raise
        shutil.rmtree(old)
    else:
        os.replace(work, directory)
    return record


def check_stage(snapshot, directory):
    """The stage record, or the reason the directory cannot be used."""
    path = directory / STAGE_FILE
    if not path.exists():
        return None, "not staged"
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["versions"] != versions():
        return None, f"staged with {record['versions']}, running {versions()}"
    for name in COMPONENTS:
        component = record["components"][name]
        if component["files"] != snapshot_files(snapshot, name):
            return None, f"{name}: the snapshot's files differ from the staged ones"
        for group, recorded in component["groups"].items():
            if not isinstance(recorded, list):
                return None, "staged without the digests of the group files"
            size, digest = recorded
            file = directory / name / group
            if not file.exists() or file.stat().st_size != size:
                return None, f"{name}/{group} missing or changed"
            if file_sha256(file) != digest:
                return None, f"{name}/{group} changed (SHA-256)"
    return record, None


def skeleton(snapshot, name, layout):
    """The component on the meta device, each tensor with its staged dtype and shape."""
    cls = component_class(snapshot, name)
    with torch.device(META):
        if hasattr(cls, "load_config"):  # diffusers
            model = cls.from_config(cls.load_config(snapshot / name))
        else:  # transformers
            from transformers import AutoConfig
            model = cls._from_config(AutoConfig.from_pretrained(snapshot / name))
    built = tensor_layout(model)
    attention = "config._attn_implementation"
    chosen = built.pop(attention)
    if chosen != layout[attention]:
        raise RuntimeError(f"{name}: attention {chosen!r}, staged with {layout[attention]!r}")
    layout = {k: v for k, v in layout.items() if k != attention}
    if set(built) != set(layout) or any(built[k][0] != layout[k][0] or built[k][2] != layout[k][2] for k in built):
        raise RuntimeError(f"{name}: the model built from its config does not have the staged tensors")
    # New tensor objects (a meta tensor cannot take CPU data); tied tensors stay tied.
    replaced = {}
    for prefix, module in model.named_modules(remove_duplicate=False):
        for table in (module._parameters, module._buffers):
            for key, tensor in table.items():
                if tensor is None:
                    continue
                if id(tensor) not in replaced:
                    dtype = getattr(torch, layout[f"{prefix}.{key}" if prefix else key][1])
                    new = placeholder(torch.empty(tensor.shape, dtype=dtype, device=META))
                    if isinstance(tensor, torch.nn.Parameter):
                        new = torch.nn.Parameter(new, requires_grad=tensor.requires_grad)
                    replaced[id(tensor)] = (tensor, new)
                table[key] = replaced[id(tensor)][1]
    return model.eval()


def check_groups(name, model):
    """Every parameter and buffer is read from a group file before each forward pass that uses it."""
    from diffusers.hooks.group_offloading import _GROUP_OFFLOADING
    grouped = set()
    for module in model.modules():
        registry = getattr(module, "_diffusers_hook", None)
        hook = registry.get_hook(_GROUP_OFFLOADING) if registry is not None else None
        if hook is not None:
            grouped.update(id(tensor) for tensor in hook.group.tensor_to_key)
    loose = [key for key, tensor in [*model.named_parameters(remove_duplicate=False),
                                     *model.named_buffers(remove_duplicate=False)] if id(tensor) not in grouped]
    if loose:
        raise RuntimeError(f"{name}: not in any group file: {loose[:5]}")


def load(snapshot, directory, log=print):
    """ZImagePipeline over components read from the staged group files; stages them first if needed."""
    from diffusers import ZImagePipeline
    check_target(snapshot, directory)
    recover(snapshot, directory, log)
    record, reason = check_stage(snapshot, directory)
    if record is None:
        log(f"staging {directory} ({reason})")
        record = stage(snapshot, directory, log)
    components = {}
    for name in COMPONENTS:
        model = skeleton(snapshot, name, record["components"][name]["tensors"])
        offload(model, directory / name)  # the files exist: nothing is written
        check_groups(name, model)
        components[name] = model
    for name in ("scheduler", "tokenizer"):
        components[name] = component_class(snapshot, name).from_pretrained(snapshot / name)
    return ZImagePipeline(**components)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("directory", type=Path, help="where the group files go (about 20 GB)")
    parser.add_argument("--check", action="store_true", help="only say whether the directory can be used")
    args = parser.parse_args()
    if args.check:
        check_target(args.snapshot, args.directory)
        recover(args.snapshot, args.directory)
        record, reason = check_stage(args.snapshot, args.directory)
        print("ready" if record else f"not usable: {reason}")
        return
    stage(args.snapshot, args.directory)


if __name__ == "__main__":
    main()
