"""The registry of the models: what can be installed, from where, and what is installed now.

The app installs without weights; the user downloads them from the UI, per mode
(docs/models.md). Each **component** is one set of files in the models directory
(``models/`` by default): the base files every mode needs, a transformer or a text
encoder in one format. A **pack** is what one mode needs: the base, a transformer and a
text encoder among the pack's variants.

A component is **available** when its files are complete in their final place. The
download manager (``zimage_consumer/downloads.py``) puts a file there only after its
size and SHA-256 were checked, and writes the file that completes a component (an
index, or a conversion tool's marker) last, so a component is never seen half
installed. The checks here read sizes and headers, never whole files: they run at
every start and after every download. ``verify`` hashes the files, on request; a
component whose files Verify found wrong is recorded as **damaged** and is not available
until Install repairs it (docs/models.md).

Nothing here imports torch: the registry is read before anything touches the GPU.
"""

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import threading
import time

GB = 10**9
GiB = 2**30

TONGYI = "Tongyi-MAI/Z-Image-Turbo"
TONGYI_REVISION = "f332072aa78be7aecdf3ee76d5c247082da564a6"  # the pin of tools/fetch_weights.py
COMFY = "Comfy-Org/Z-Image-Turbo"
# Comfy-Org's file is pinned by its SHA-256 (docs/convrot.md, step 5); its repository's
# revision is not, until one is recorded here.
COMFY_REVISION = "main"
# Our own Hugging Face repository for the files made here (FP8, DF11). It does not exist
# yet: until it does, those components are converted locally from the bf16 originals.
# When it is created, set it to {"repo": "OWNER/NAME", "revision": "COMMIT"} and give
# each of those components its ``ours`` files with their sizes and SHA-256.
OURS = None

SNAPSHOT = "Z-Image-Turbo"
STATE_FILE = ".zic-models.json"  # what the manager installed and verified, in the models directory
STAGING = ".zic-staging"  # the manager's own partial files, in the models directory
KEEP_FREE = GiB  # the disk keeps at least this much free after a download

# Weight kinds the planner can choose (budget.plan). ConvRot runs through compiled blocks
# (compiled.CompiledBlocks): usable only once Triton is checked (``Registry.triton_ok``).
PLANNER_KINDS = ("bf16", "lossless", "fp8", "convrot")
EXACT_KINDS = ("bf16", "lossless")
ROLES = {"dit": "transformer", "text": "text_encoder"}


@dataclass(frozen=True)
class File:
    """One file of a component, as installed (``path`` relative to the models directory)."""
    path: str
    size: int = None  # None: made here, its size is known only once made
    sha256: str = None  # of the installed file; None: no pinned digest
    git_blob: str = None  # a git file of a Hub repository: the blob id the Hub publishes
    remote: str = None  # its path in the source repository; None: made here
    remote_size: int = None  # downloaded in another form (float32), then converted: the download's size
    remote_sha256: str = None  # ... and its SHA-256
    remote_git_blob: str = None  # ... or its git blob id

    def remote_digest(self):
        """("sha256" or "git", digest) the download is checked against; None: unchecked."""
        if self.remote_sha256:
            return "sha256", self.remote_sha256
        if self.remote_git_blob:
            return "git", self.remote_git_blob
        if self.remote_size is None:  # downloaded as it is installed
            if self.sha256:
                return "sha256", self.sha256
            if self.git_blob:
                return "git", self.git_blob
        return None


@dataclass(frozen=True)
class Source:
    """Where a component comes from.

    ``hub``: files of a Hugging Face repository at a revision; ``step`` says what is done
    to them: None (installed as they are), ``cast_bf16`` (float32 shards cast to bf16,
    as tools/fetch_weights.py does), ``import_comfy`` (tools/import_comfy_int8.py).
    ``convert``: made here by a tool from other components (``requires``)."""
    kind: str
    repo: str = None
    revision: str = None
    step: str = None
    tool: str = None  # convert: the tool under tools/
    args: tuple = ()  # convert: its arguments; {snapshot} and {models} are replaced
    requires: tuple = ()  # components that must be available first

    def describe(self):
        if self.kind == "hub":
            return f"{self.repo}" + {"cast_bf16": " (float32, cast to bf16 here)",
                                     "import_comfy": " (imported with tools/import_comfy_int8.py)"}.get(self.step, "")
        return f"local conversion from {', '.join(self.requires)} (tools/{self.tool})"


@dataclass(frozen=True)
class Component:
    id: str
    title: str
    pack: str  # base, exact or performance
    role: str  # base, dit or text
    kind: str  # bf16, lossless, fp8, convrot (base: None)
    directory: str  # relative to the models directory
    files: tuple  # File; for a conversion, the files it makes (sizes approximate)
    sources: tuple  # Source, preferred first
    disk_bytes: int  # what it takes once installed
    note: str = ""
    needs: tuple = ()  # other components it needs to run (not to install)

    @property
    def download_files(self):
        return [f for f in self.files if f.remote]


def _f(path, size, sha256=None, git_blob=None, remote=None, **more):
    return File(path, size, sha256, git_blob, remote if remote is not None else path.split("/", 1)[1], **more)


S = SNAPSHOT
BASE_FILES = (
    _f(f"{S}/model_index.json", 467, git_blob="570c63a7c5580f63d0a8ed622324f50015dcf914"),
    _f(f"{S}/scheduler/scheduler_config.json", 173, git_blob="2349bc43351afa730341d07dd44fce4ace1c4257"),
    _f(f"{S}/tokenizer/merges.txt", 1671853, git_blob="31349551d90c7606f325fe0f11bbb8bd5fa0d7c7"),
    _f(f"{S}/tokenizer/tokenizer.json", 11422654,
       "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
    _f(f"{S}/tokenizer/tokenizer_config.json", 9732, git_blob="417d038a63fa3de29cfde265caedae14d1a58d92"),
    _f(f"{S}/tokenizer/vocab.json", 2776833, git_blob="4783fe10ac3adce15ac8f358ef5462739852c569"),
    _f(f"{S}/transformer/config.json", 473, git_blob="c579190a5e03d602a2fd9647221c9d0d9441f150"),
    _f(f"{S}/text_encoder/config.json", 726, git_blob="e49eccdc32f36da9c09cfa0e737084f9e0105e5e"),
    _f(f"{S}/text_encoder/generation_config.json", 239, git_blob="20a8a9156fc8c3f25295ca067f61fdf120d517c5"),
    _f(f"{S}/vae/config.json", 805, git_blob="894fa30ac1950cef422189d2d4cef11043c62875"),
    _f(f"{S}/vae/diffusion_pytorch_model.safetensors", 167666902,
       "f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3"),
)
TRANSFORMER_INDEX = "transformer/diffusion_pytorch_model.safetensors.index.json"
TRANSFORMER_BF16_FILES = (
    _f(f"{S}/transformer/diffusion_pytorch_model-00001-of-00003.safetensors", 4986858288,
       "d951913d91e986f773fdc91068c899bb05e509c35d3b966a42cc2d09615fd1ab", remote_size=9973693184,
       remote_sha256="95facd593e2549e8252acb571c653d57f7ddb7f1060d4e81712f152555a88804"),
    _f(f"{S}/transformer/diffusion_pytorch_model-00002-of-00003.safetensors", 4986868776,
       "3a729995f12c2167215e8034320e5888caad95290feb6a95245b3095f7baeae7", remote_size=9973714824,
       remote_sha256="a4bbe43ee184a1fb5af4b412d27555f532893bdc3165b1149e304ed82b5d7015"),
    _f(f"{S}/transformer/diffusion_pytorch_model-00003-of-00003.safetensors", 2336146728,
       "f55225d74a9e0d8208c8a5f9c9e22e35af00caac150b67316e4205f579de15ef", remote_size=4672282880,
       remote_sha256="aba4e37a590e63210878160a718d916d80398f4e1f78ab6c9b2b2a00d92769fa"),
    # Last: it completes the component. Its total_size is rewritten for the bf16 shards
    # (tools/fetch_weights.py): the Hub's file has another digest.
    _f(f"{S}/{TRANSFORMER_INDEX}", 48968, "636853b50f38193b962aff0da4cf3e919f5ddca1d57684f32d7479bbe8fe540b",
       remote_size=48969, remote_git_blob="a3cadc1ed28e334ef58d4e6bbda107e25168ef47"),
)
TRANSFORMER_INDEX_BLOB = "a3cadc1ed28e334ef58d4e6bbda107e25168ef47"  # the Hub's index, before the rewrite
TEXT_BF16_FILES = (
    _f(f"{S}/text_encoder/model-00001-of-00003.safetensors", 3957900840,
       "328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223"),
    _f(f"{S}/text_encoder/model-00002-of-00003.safetensors", 3987450520,
       "6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5"),
    _f(f"{S}/text_encoder/model-00003-of-00003.safetensors", 99630640,
       "7ca841ee75b9c61267c0c6148fd8d096d3d21b6d3e161256a9b878154f91fc52"),
    _f(f"{S}/text_encoder/model.safetensors.index.json", 32819, git_blob="95c0a0059df040d75dc6c396b174382cf61d2f91"),
)
COMFY_FILE = "split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors"
# ConvRot's own small files, which a repair writes again here without the import: the
# snapshot's transformer config, copied, and the index made from the shards' headers.
CONVROT_OWN = ("config.json", Path(TRANSFORMER_INDEX).name)
# A converted copy's own small file, which a repair writes again from the base snapshot
# without the conversion (third re-review of 0.2.0, P1): its config, copied by the tool.
COPY_OWN = ("config.json",)
INDEX_ESTIMATE = 10**6  # bytes an index written again may take, when none was recorded
# What the engine's inventory reads in a transformer's config.json (budget.Inventory):
# a config without them is not a usable component (re-review of 0.2.0, finding 4).
TRANSFORMER_CONFIG_KEYS = ("n_layers", "n_refiner_layers")
COMFY_SHA256 = "be517ebd47c912a5626a588e1aeea43e6be4a43c0cdcd2b48a2a780d9f358635"


def _made(directory, sizes):
    """Files a tool makes in ``directory``: (name, approximate size); no remote, no digest."""
    return tuple(File(f"{directory}/{name}", size) for name, size in sizes)


COMPONENTS = (
    Component("base", "Base files", "base", "base", None, S, BASE_FILES,
              (Source("hub", TONGYI, TONGYI_REVISION),), 184 * 10**6,
              "VAE, tokenizer, scheduler and configs: every mode needs them"),
    Component("transformer-bf16", "Transformer, bf16 (original)", "exact", "dit", "bf16", f"{S}/transformer",
              TRANSFORMER_BF16_FILES, (Source("hub", TONGYI, TONGYI_REVISION, step="cast_bf16"),), 12_310_000_000,
              "published in float32 (24.6 GB): each shard is downloaded and cast to bf16 here, one at a time"),
    Component("transformer-df11", "Transformer, bf16 compressed (DF11)", "exact", "dit", "lossless",
              f"{S}-lossless/transformer",
              _made(f"{S}-lossless/transformer", (("diffusion_pytorch_model-00001-of-00003.safetensors", 3350648204),
                                                  ("diffusion_pytorch_model-00002-of-00003.safetensors", 3339133092),
                                                  ("diffusion_pytorch_model-00003-of-00003.safetensors", 1576052580),
                                                  ("config.json", None), ("CONVERSION_LOSSLESS.json", 131519))),
              (Source("convert", tool="convert_lossless.py", args=("{snapshot}", "{models}/" + S + "-lossless",
                                                                    "--component", "transformer"),
                      requires=("base", "transformer-bf16")),), 8_270_000_000,
              "the same bits as bf16 in two thirds of the bytes, decoded on the GPU by a kernel compiled with NVRTC "
              "(docs/compression.md)"),
    Component("text-encoder-bf16", "Text encoder, bf16 (original)", "exact", "text", "bf16", f"{S}/text_encoder",
              TEXT_BF16_FILES, (Source("hub", TONGYI, TONGYI_REVISION),), 8_045_014_819),
    Component("transformer-convrot", "Transformer, int8 ConvRot", "performance", "dit", "convrot",
              f"{S}-convrot/transformer",
              (File(f"{S}-convrot/transformer/diffusion_pytorch_model-00001-of-00003.safetensors", 2551109888),
               File(f"{S}-convrot/transformer/diffusion_pytorch_model-00002-of-00003.safetensors", 2551145840),
               File(f"{S}-convrot/transformer/diffusion_pytorch_model-00003-of-00003.safetensors", 1196833224),
               # Written by the import too: the snapshot's transformer config, copied, and the
               # index of the shards (from their headers). The runtime reads both.
               File(f"{S}-convrot/transformer/config.json"),
               File(f"{S}-convrot/{TRANSFORMER_INDEX}"),
               File(f"{S}-convrot/transformer/CONVERSION_INT8.json", 104058),
               # Downloaded into the staging area only: Comfy-Org's file, and the Hub's index,
               # whose shard names the import follows.
               File(f"{STAGING}/transformer-convrot/z_image_turbo_int8_convrot.safetensors", 6201001296,
                    COMFY_SHA256, remote=COMFY_FILE),
               File(f"{STAGING}/transformer-convrot/snapshot/{TRANSFORMER_INDEX}", 48969,
                    git_blob=TRANSFORMER_INDEX_BLOB, remote=TRANSFORMER_INDEX)),
              (Source("hub", COMFY, COMFY_REVISION, step="import_comfy", requires=("base",)),), 6_299_200_000,
              "Comfy-Org's ConvRot file (6.2 GB), imported into our layout (10 s, about 7 GB of RAM); runs through "
              "torch.compile, which needs triton (the panel installs and checks it)", needs=("triton",)),
    Component("text-encoder-fp8", "Text encoder, FP8", "performance", "text", "fp8", f"{S}-fp8/text_encoder",
              _made(f"{S}-fp8/text_encoder", (("model-00001-of-00003.safetensors", 2368989016),
                                              ("model-00002-of-00003.safetensors", 1995070656),
                                              ("model-00003-of-00003.safetensors", 49848072),
                                              ("config.json", None), ("CONVERSION_FP8.json", 97830))),
              (Source("convert", tool="convert_fp8.py", args=("{snapshot}", "{models}/" + S + "-fp8", "--component",
                                                               "text_encoder"),
                      requires=("base", "text-encoder-bf16")),), 4_414_000_000),
    Component("transformer-fp8", "Transformer, FP8", "performance", "dit", "fp8", f"{S}-fp8/transformer",
              _made(f"{S}-fp8/transformer", (("diffusion_pytorch_model-00001-of-00003.safetensors", 2507106248),
                                             ("diffusion_pytorch_model-00002-of-00003.safetensors", 2495424856),
                                             ("diffusion_pytorch_model-00003-of-00003.safetensors", 1169020032),
                                             ("config.json", None), ("CONVERSION_FP8.json", 112985))),
              (Source("convert", tool="convert_fp8.py", args=("{snapshot}", "{models}/" + S + "-fp8", "--component",
                                                               "transformer"),
                      requires=("base", "transformer-bf16")),), 6_172_000_000,
              "optional: the performance mode's transformer without Triton (converted from the original until "
              "our repository publishes it)"),
)
BY_ID = {c.id: c for c in COMPONENTS}

# What each mode needs: the base, one transformer and one text encoder of these, in the
# order of preference for a new download.
PACKS = {
    "exact": {"title": "Exact", "dit": ("transformer-df11", "transformer-bf16"), "text": ("text-encoder-bf16",)},
    # ConvRot (Comfy-Org's file, imported) and the original text encoder: no transformer
    # original. The FP8 transformer and text encoder are optional extras: they are
    # converted from the originals until our repository publishes them (OURS).
    "performance": {"title": "Performance", "dit": ("transformer-convrot",), "text": ("text-encoder-bf16",),
                    "extras": ("transformer-fp8", "text-encoder-fp8")},
}


def component(id_):
    try:
        return BY_ID[id_]
    except KeyError:
        raise ValueError(f"unknown component {id_!r}") from None


def source_of(comp):
    """The source a download uses now: our repository when it publishes the component,
    otherwise the first of the registry's."""
    return comp.sources[0]


def download_bytes(comp):
    """Bytes downloaded for this component alone (its requirements not counted)."""
    source = source_of(comp)
    if source.kind != "hub":
        return 0
    return sum(f.remote_size or f.size or 0 for f in comp.download_files)


def part_path(root, comp, file):
    """Where the manager keeps the partial download of ``file`` (downloads.Manager._part)."""
    return Path(root) / STAGING / comp.id / (file.remote.replace("/", "__") + ".part")


def staging_peak_bytes(comp):
    """The most the staging area holds at once while this component installs."""
    source = source_of(comp)
    if source.kind != "hub":
        return 0
    if source.step == "cast_bf16":  # one float32 shard at a time
        return max(f.remote_size or 0 for f in comp.download_files)
    if source.step == "import_comfy":  # the downloads stay until the import is done
        return sum(f.size or 0 for f in comp.download_files)
    return 0  # moved into place one by one


# ---- what is installed ---------------------------------------------------------------------


class Registry:
    """The components' state in one models directory."""

    def __init__(self, models_dir="models"):
        self.root = Path(models_dir)

    @property
    def snapshot(self):
        return self.root / SNAPSHOT

    def path(self, file):
        return self.root / (file.path if isinstance(file, File) else file)

    def complete(self, id_):
        """Its files complete in their final place (sizes and headers)."""
        comp = component(id_)
        try:
            return bool(_CHECKS[comp.kind](self, comp))
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def damaged(self, records=None):
        """{component id: {path: problem}} of the components a Verify found wrong, until
        an Install repairs them."""
        records = self.records() if records is None else records
        return {id_: record["damaged"] for id_, record in records.items()
                if id_ in BY_ID and isinstance(record, dict) and record.get("damaged")}

    def available(self, id_):
        """Complete, and not found damaged by a Verify."""
        component(id_)
        return id_ not in self.damaged() and self.complete(id_)

    def installed(self):
        """The ids of the available components."""
        return {c.id for c in COMPONENTS if self.available(c.id)}

    def partial_bytes(self, comp):
        """Bytes of an interrupted install of ``comp`` that a new one resumes from: its
        partial downloads (``*.part``), and the downloads an import keeps in the staging
        area at their size, which a Resume reuses once their digests are checked
        (``downloads.Manager._install_import``). The third re-review of 0.2.0 found a
        Resume of ConvRot refused for the 6.2 GB already staged, counted again."""
        directory = self.root / STAGING / comp.id
        if not directory.is_dir():
            return 0
        held = sum(p.stat().st_size for p in directory.rglob("*.part") if p.is_file())
        for file in comp.download_files:
            path = self.path(file)
            if file.path.startswith(STAGING) and file.size and path.is_file() and path.stat().st_size == file.size:
                held += file.size
        return held

    def state(self, id_, installed=None):
        comp = component(id_)
        installed = self.installed() if installed is None else installed
        record = self.records().get(comp.id, {})
        damaged = sorted(record.get("damaged") or ())
        if comp.id in installed:
            status = "available"
        elif damaged or self.partial_bytes(comp) or any(self.path(f).exists() for f in comp.files
                                                        if not f.path.startswith(STAGING)):
            status = "partial"
        else:
            status = "missing"
        source = source_of(comp)
        return {"id": comp.id, "title": comp.title, "pack": comp.pack, "role": comp.role, "kind": comp.kind,
                "state": status, "disk_bytes": comp.disk_bytes, "download_bytes": download_bytes(comp),
                "partial_bytes": self.partial_bytes(comp), "source": source.describe(),
                "requires": list(source.requires), "needs": list(comp.needs), "note": comp.note,
                "planner": comp.kind in PLANNER_KINDS or comp.kind is None, "usable": self.usable(comp),
                "verified": record.get("verified"), "installed_at": record.get("installed"),
                "damaged": damaged}

    # ---- packs ----

    def triton_ok(self):
        """Triton installed and checked with this PyTorch (the manager's record)."""
        from . import triton_setup
        return triton_setup.state(self.records().get("triton"))["state"] == "available"

    def usable(self, comp):
        """Whether the planner can use ``comp`` once installed: ConvRot needs Triton checked."""
        return comp.kind in PLANNER_KINDS and ("triton" not in comp.needs or self.triton_ok())

    def usable_kinds(self, installed=None):
        """{"dit": {kind: component id}, "text": {...}} of the available weights the planner can use."""
        installed = self.installed() if installed is None else installed
        found = {"dit": {}, "text": {}}
        if "base" not in installed:
            return found
        for comp in COMPONENTS:
            if comp.id in installed and comp.role in found and self.usable(comp):
                found[comp.role].setdefault(comp.kind, comp.id)
        return found

    def mode_ready(self, mode, installed=None):
        """Whether the mode can run: the base, and a transformer and a text encoder it may use."""
        kinds = self.usable_kinds(installed)
        allowed = EXACT_KINDS if mode == "exact" else PLANNER_KINDS
        return all(any(k in allowed for k in kinds[role]) for role in ("dit", "text"))

    def pack_plan(self, pack, installed=None):
        """The components to install, dependencies first, for the mode of ``pack`` to run."""
        installed = set(self.installed() if installed is None else installed)
        spec = PACKS[pack]
        wanted = ["base"]
        for role in ("dit", "text"):
            choices = [component(i) for i in spec[role]]
            if not choices:
                continue
            if any(c.id in installed for c in choices if c.kind in PLANNER_KINDS):
                continue  # installed (ConvRot may still wait for Triton: not a download)
            # A variant whose repair is local (its config written again from the base);
            # otherwise the first that installs without another weight component; failing
            # that, the last (the original).
            direct = [c for c in choices if self.local_repair(c)] or \
                [c for c in choices if not set(source_of(c).requires) - {"base"}]
            first = direct[0] if direct else choices[-1]
            wanted.append(first.id)
        return self.resolve(wanted, installed)

    def resolve(self, ids, installed=None):
        """``ids`` and what they require, in install order, without what is available."""
        installed = set(self.installed() if installed is None else installed)
        order = []

        def visit(id_, path=()):
            if id_ in path:
                raise ValueError(f"circular requirement: {' -> '.join(path + (id_,))}")
            if id_ in installed or id_ in order:
                return
            for required in self.requires(component(id_)):
                visit(required, path + (id_,))
            order.append(id_)

        for id_ in ids:
            component(id_)
            visit(id_)
        return order

    def requires(self, comp):
        """What installing ``comp`` needs first: the base alone for a local repair (a copy's
        config written again from it), otherwise its source's requirements."""
        return ("base",) if self.local_repair(comp) else source_of(comp).requires

    def snapshot_done(self):
        """The snapshot's files recorded as done in its CONVERSION.json (tools/fetch_weights.py's
        record, which the manager keeps), as registry paths."""
        try:
            manifest = read_json(self.snapshot / "CONVERSION.json")
        except (OSError, ValueError):
            return set()
        if not isinstance(manifest, dict) or \
                (manifest.get("repo"), manifest.get("revision")) != (TONGYI, TONGYI_REVISION):
            return set()
        files = manifest.get("files")
        return {f"{SNAPSHOT}/{name}" for name, record in (files if isinstance(files, dict) else {}).items()
                if isinstance(record, dict) and record.get("done")}

    def in_place(self, file, done=None):
        """A downloaded file an install keeps rather than making it again: in its final
        place at its size, and recorded as done (``done``: ``snapshot_done()``). The
        install still hashes it before keeping it."""
        path = self.path(file)
        if file.size is None or not path.is_file() or path.stat().st_size != file.size:
            return False
        return file.path in (self.snapshot_done() if done is None else done)

    def install_bytes(self, comp, done=None, full=False):
        """(how much more the disk holds once ``comp`` is installed, the most it holds more
        at once meanwhile), counted from what is on the disk now: the files still to make,
        less what their partial downloads hold. A file in place counts for nothing (the
        external review of 0.2.0 found a resume refused with 10 GB free, the two shards
        already cast counted again with the largest float32 one).

        ConvRot whose own small files alone are to be written again (``local_repair``) costs
        their bytes, not the import's (the re-review of 0.2.0 found a 473-byte config
        refused without 13.57 GB free); ``full``: the import's cost all the same (the
        manager checks it again before the import runs, when the repair cannot be local)."""
        source = source_of(comp)
        if not full and (own := self.local_repair(comp)):
            cost = sum(self.own_file_bytes(comp, file) for file in own)
            return cost, cost
        partial = self.partial_bytes(comp)
        if source.kind == "hub" and source.step in (None, "cast_bf16"):
            done = self.snapshot_done() if done is None else done
            left = [f for f in comp.download_files if not self.in_place(f, done)]
            if source.step is None:  # each file downloaded into staging, then moved into place
                new = max(0, sum(f.size or 0 for f in left) - partial)
                return new, new
            # One file at a time: its download, and its cast beside it until the download goes.
            added = peak = 0
            for file in left:
                held = part_path(self.root, comp, file)
                held = held.stat().st_size if held.is_file() else 0
                peak = max(peak, added + max(0, (file.remote_size or 0) - held) + (file.size or 0))
                added += (file.size or 0) - held
            return max(0, added), max(0, peak)
        # A conversion or an import, made whole again: its output, and the downloads the
        # staging area holds until the import is done, less what is there already.
        new = max(0, comp.disk_bytes - partial)
        return new, max(0, comp.disk_bytes + staging_peak_bytes(comp) - partial)

    def plan_bytes(self, ids, full=()):
        """(download bytes, disk bytes once installed, the most the disk needs at once
        beyond what is there now) of installing ``ids`` in order. ``full``: ids priced as a
        whole import even when a local repair is possible (``install_bytes``)."""
        download = disk = added = peak = 0
        done = self.snapshot_done()
        for id_ in ids:
            comp = component(id_)
            download += download_bytes(comp)
            new, most = self.install_bytes(comp, done, full=id_ in full)
            peak = max(peak, added + most)
            added += new
            disk += comp.disk_bytes
        return download, disk, peak

    def local_repair(self, comp, records=None):
        """A copy's own small files that a repair writes again here, without the import
        or the conversion: ConvRot's ``CONVROT_OWN``, a DF11 or FP8 copy's ``COPY_OWN``
        (its config, from the base snapshot: third re-review of 0.2.0, P1). Those missing,
        recorded as damaged, or not matching the base snapshot's config or their record
        (``own_file_problem``). None when the repair cannot be local: another file (a
        shard, the marker) missing, recorded as damaged or at another size than recorded,
        or nothing of its own to write. Reads the small files and the shards' headers,
        never a shard's tensors: the manager hashes the shards before it writes
        (``downloads.Manager._repair_local``)."""
        own_names = own_files(comp)
        if not own_names:
            return None
        record = (self.records() if records is None else records).get(comp.id)
        record = record if isinstance(record, dict) else {}
        recorded = record.get("files") if isinstance(record.get("files"), dict) else {}
        damaged = set(record.get("damaged") or ())
        own = []
        for file in comp.files:
            if file.path.startswith(STAGING):
                continue
            path = self.path(file)
            if Path(file.path).name not in own_names:
                size = (recorded.get(file.path) or {}).get("size")
                if file.path in damaged or not path.is_file() or (size is not None and path.stat().st_size != size):
                    return None
            elif file.path in damaged or not path.is_file() or own_file_problem(self, comp, path,
                                                                                recorded.get(file.path)):
                own.append(file)
        return own or None

    def own_file_bytes(self, comp, file):
        """What one of a copy's own files takes once written again: its recorded size, the
        snapshot's config's, or an estimate for an index."""
        size = (((self.records().get(comp.id) or {}).get("files") or {}).get(file.path) or {}).get("size")
        if size is not None:
            return size
        if Path(file.path).name == "config.json":
            config = self.snapshot / ROLES[comp.role] / "config.json"
            return config.stat().st_size if config.is_file() else INDEX_ESTIMATE
        return INDEX_ESTIMATE

    def summary(self):
        """What the UI shows: every component's state, and per pack whether its mode runs
        and what it would download."""
        installed = self.installed()
        packs = {}
        for name, spec in PACKS.items():
            plan = self.pack_plan(name, installed)
            download, disk, peak = self.plan_bytes(plan)
            packs[name] = {"title": spec["title"], "ready": self.mode_ready(name, installed), "plan": plan,
                           "download_bytes": download, "disk_bytes": disk, "peak_bytes": peak,
                           "components": ["base", *spec["dit"], *spec["text"]],
                           "extras": list(spec.get("extras", ())),
                           "needs_triton": any(component(i).needs and i in installed and not self.usable(component(i))
                                               for i in spec["dit"])}
        return {"root": str(self.root), "components": [self.state(c.id, installed) for c in COMPONENTS],
                "packs": packs, "planner_kinds": list(PLANNER_KINDS)}

    # ---- records ----

    def records(self):
        try:
            data = read_json(self.root / STATE_FILE)
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def record(self, id_, **fields):
        """Update the manager's record of one component."""
        self.update(lambda data: data.setdefault(id_, {}).update(fields))

    def update(self, change):
        """Read, change (``change(data)``, in place) and replace ``.zic-models.json`` under
        a lock shared by every process on this models directory (the page's server, the
        command line), reading it again once the lock is held: two processes recording
        different components both keep their records. (Found in 0.2.0's external review:
        each process wrote back what it had read before the other's write.)"""
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / STATE_FILE
        with file_lock(self.root / (STATE_FILE + ".lock")):
            try:
                data = read_json(path)
            except ValueError:  # not JSON: replaced by what is recorded from now on
                data = None
            data = data if isinstance(data, dict) else {}
            change(data)
            write_json(path, data, indent=1, sort_keys=True)

    def verify(self, id_, progress=None, cancelled=None):
        """Hash the installed files of a component against, in this order: their pinned
        digests; the digests recorded when this manager made them; the per-tensor digests
        the conversion tool wrote into its marker (a directory converted before the
        manager kept records); ConvRot's config and index, against the snapshot's config
        and the shards' headers. A file with none of these cannot be checked.

        Returns ``{"ok": bool, "files": {path: problem or None}, "unchecked": [paths]}``:
        ``ok`` when no file was found wrong. The time is recorded as verified only when
        every file was checked and found right."""
        comp = component(id_)
        recorded = self.records().get(comp.id, {}).get("files", {})
        marker_name = MARKERS.get(comp.kind)
        marker = None
        problems, unchecked = {}, []
        for file in comp.files:
            if file.path.startswith(STAGING):
                continue
            path = self.path(file)
            if not path.is_file():
                problems[file.path] = "missing"
                continue
            if path.name in own_files(comp):  # a copy's config (and ConvRot's index)
                problems[file.path] = own_file_problem(self, comp, path, recorded.get(file.path))
                continue
            if file.git_blob:
                actual, expected = git_blob_sha1(path), file.git_blob
            elif file.sha256 or recorded.get(file.path, {}).get("sha256"):
                actual = file_sha256(path, progress=progress, cancelled=cancelled)
                expected = file.sha256 or recorded[file.path]["sha256"]
            elif marker_name and path.name == marker_name:
                problems[file.path] = None  # the record the shards are checked against
                continue
            elif marker_name and path.suffix == ".safetensors":
                if marker is None:
                    marker = _marker_tensors(self.path(comp.directory) / marker_name)
                problem, missing = tensor_digests(path, marker, progress=progress, cancelled=cancelled)
                problems[file.path] = problem
                if missing and not problem:
                    unchecked.append(file.path)
                continue
            else:
                problems[file.path] = None
                unchecked.append(file.path)
                continue
            problems[file.path] = None if actual == expected else \
                f"digest {actual[:12]}… differs from {expected[:12]}…"
        ok = not any(problems.values())
        if ok and not unchecked:
            self.record(comp.id, verified=_now())
        return {"ok": ok, "files": problems, "unchecked": unchecked}


def _now():
    return datetime.now().isoformat(timespec="seconds")


# ---- shared JSON documents: one writer at a time, atomic replacement -----------------------

LOCK_TIMEOUT = 120  # seconds a process waits for another's update of a shared record


def try_lock(handle):
    """An exclusive lock on an open file, without waiting; False when another holds it
    (another process, or another handle in this one)."""
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def unlock(handle):
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


@contextmanager
def file_lock(path, timeout=LOCK_TIMEOUT):
    """Hold the lock file ``path``, waiting for another holder (TimeoutError after
    ``timeout`` seconds). Kept short: one read, change and write of a small document."""
    handle = open(path, "a+b")
    try:
        deadline = time.monotonic() + timeout
        while not try_lock(handle):
            if time.monotonic() > deadline:
                raise TimeoutError(f"{path}: held by another process for {timeout} s")
            time.sleep(0.01)
        try:
            yield
        finally:
            unlock(handle)
    finally:
        handle.close()


def _retry_sharing(action, tries=100):
    """``action()``, again while Windows refuses it because another process has the file
    open for a moment (a reader of the document being replaced)."""
    for attempt in range(tries):
        try:
            return action()
        except PermissionError:
            if os.name != "nt" or attempt == tries - 1:
                raise
            time.sleep(0.02)


def read_json(path):
    """A JSON document, or None when there is none. ValueError when it is not JSON."""
    try:
        text = _retry_sharing(lambda: Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    return json.loads(text)


def write_json(path, data, **dump):
    """Replace ``path`` whole: written under a name of this process and thread, then
    renamed over it (two writers never share a temporary file)."""
    path = Path(path)
    temporary = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")
    try:
        temporary.write_text(json.dumps(data, **dump), encoding="utf-8", newline="\n")
        _retry_sharing(lambda: os.replace(temporary, path))
    finally:
        temporary.unlink(missing_ok=True)


def file_sha256(path, chunk=8 << 20, progress=None, cancelled=None):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
            if progress:
                progress(len(block))
            if cancelled and cancelled():
                raise InterruptedError("cancelled")
    return digest.hexdigest()


# The marker a conversion tool writes last, by kind; each holds the SHA-256 of the bytes of
# every tensor it wrote (tools/convert_fp8.py, convert_int8.py, import_comfy_int8.py:
# "sha256"; tools/convert_lossless.py: "source_sha256" for a tensor stored as it is,
# "parts_sha256" over the parts of one stored compressed, in compress.PARTS order).
MARKERS = {"fp8": "CONVERSION_FP8.json", "lossless": "CONVERSION_LOSSLESS.json", "convrot": "CONVERSION_INT8.json"}


def _marker_tensors(path):
    try:
        tensors = json.loads(Path(path).read_text(encoding="utf-8")).get("tensors")
    except (OSError, ValueError, AttributeError):
        return {}
    return tensors if isinstance(tensors, dict) else {}


def tensor_digests(path, tensors, progress=None, cancelled=None):
    """Check the tensors of one safetensors file against a marker's digests (``tensors``,
    by name). Returns (problem or None, how many tensors had no digest to compare)."""
    from .weights import PACKED_PARTS, PACKED_SUFFIX, CorruptCheckpoint, read_header
    try:
        refs = read_header(path)
    except (CorruptCheckpoint, OSError, ValueError) as error:
        return f"unreadable: {error}", 0
    groups = {}  # logical name -> [refs] in the order they are hashed
    for name, ref in refs.items():
        if PACKED_SUFFIX in name:
            base, part = name.rsplit(PACKED_SUFFIX, 1)
            groups.setdefault(base, {})[part] = ref
        else:
            groups[name] = {None: ref}
    missing = 0
    with open(path, "rb") as handle:
        for name, parts in groups.items():
            entry = tensors.get(name) or {}
            if None in parts:
                expected, order = entry.get("sha256") or entry.get("source_sha256"), [parts[None]]
                if "parts_sha256" in entry:  # recorded as compressed, stored as it is
                    return f"{name}: stored uncompressed, recorded compressed", missing
            else:
                expected = entry.get("parts_sha256")
                if set(parts) != set(PACKED_PARTS):
                    return f"{name}: parts {sorted(parts)} of a compressed tensor", missing
                order = [parts[p] for p in PACKED_PARTS]
            if not expected:
                missing += 1
                continue
            digest = hashlib.sha256()
            for ref in order:
                handle.seek(ref.offset)
                left = ref.nbytes
                while left:
                    block = handle.read(min(left, 8 << 20))
                    if not block:
                        return f"{name}: truncated", missing
                    digest.update(block)
                    left -= len(block)
                    if progress:
                        progress(len(block))
                    if cancelled and cancelled():
                        raise InterruptedError("cancelled")
            actual = digest.hexdigest()
            if actual != expected:
                return f"{name}: digest {actual[:12]}… differs from the recorded {expected[:12]}…", missing
    return None, missing


def git_blob_sha1(path):
    """The id git gives a file's content (tools/fetch_weights.py)."""
    digest = hashlib.sha1(f"blob {os.path.getsize(path)}\0".encode())
    with open(path, "rb") as handle:
        while block := handle.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


# ---- completeness checks (sizes and headers only) ---------------------------------------


def _sizes_match(registry, comp, files=None):
    for file in files if files is not None else comp.files:
        path = registry.path(file)
        if not path.is_file() or (file.size is not None and path.stat().st_size != file.size):
            return False
    return True


def _check_base(registry, comp):
    return _sizes_match(registry, comp)


def _check_bf16(registry, comp):
    """Every shard and the index at their installed sizes (the index, written last, is
    what completes it), and the headers readable."""
    if not _sizes_match(registry, comp):
        return False
    from .weights import index_directory
    return bool(index_directory(registry.path(comp.directory), packed=False))


def _check_lossless(registry, comp):
    from . import budget
    directory = registry.path(comp.directory)
    return budget.lossless_component(registry.snapshot, directory.parent, directory.name) is not None


def _check_fp8(registry, comp):
    from . import budget
    directory = registry.path(comp.directory)
    return budget.fp8_component(registry.snapshot, directory.parent, directory.name) is not None


def _check_convrot(registry, comp):
    """The runtime's check, and every file the import writes there: its config and its
    index too (0.2.0's external review: without its config.json ConvRot was called
    available and verified, and the engine failed to build its inventory)."""
    if not all(registry.path(f).is_file() for f in comp.files if not f.path.startswith(STAGING)):
        return False
    return int8_component(registry.path(comp.directory), rotate=256, snapshot=registry.snapshot) is not None


def int8_component(directory, rotate=None, *, snapshot):
    """A complete W8A8 directory (tools/convert_int8.py or tools/import_comfy_int8.py):
    ``CONVERSION_INT8.json`` (written last) with the rotation asked for, its
    ``config.json`` the transformer config of ``snapshot`` (``copy_config_problem``), every
    tensor the marker records in the shards there, and every shard of the index there
    with a readable header. None otherwise.

    Without the index, the shards that remain are not the measure of completeness: the
    marker lists every tensor the tool wrote (re-review of 0.2.0, finding 4: with the
    index and one shard removed the planner still offered ConvRot)."""
    from .weights import index_directory
    directory = Path(directory)
    try:
        record = json.loads((directory / "CONVERSION_INT8.json").read_text(encoding="utf-8"))
        if rotate is not None and (record.get("policy") or {}).get("rotate") != rotate:
            return None
        if copy_config_problem(snapshot, directory, "transformer"):
            return None
        refs = index_directory(directory, packed=False)
        tensors = record.get("tensors")
        if isinstance(tensors, dict) and any(name not in refs for name in tensors):
            return None
        for index in directory.glob("*.index.json"):
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            if any(name not in refs or Path(refs[name].path).name != shard for name, shard in weight_map.items()):
                return None
    except (OSError, ValueError, KeyError, AttributeError):
        return None
    return directory if refs else None


def transformer_config_ok(config):
    """A transformer config the engine's inventory can read: the layer counts it needs,
    as non-negative integers."""
    return isinstance(config, dict) and all(
        isinstance(config.get(key), int) and not isinstance(config.get(key), bool) and config[key] >= 0
        for key in TRANSFORMER_CONFIG_KEYS)


def copy_config_problem(snapshot, directory, name):
    """The problem of the ``config.json`` of a converted copy of the snapshot's ``name``
    ("transformer" or "text_encoder") in ``directory``, or None.

    The runtime builds the model from the copy's own config (``ConsumerRuntime``), and a
    conversion tool copies the snapshot's: the copy's must hold the same JSON as the base
    snapshot's ``name/config.json``, a file of the base pack, there even when the bf16
    shards are not; a transformer's must also hold what the inventory reads. Keys alone
    are not enough: the third re-review of 0.2.0 (P1) had a DF11 copy whose config said
    one layer instead of two pass Verify and be planned as exact. One decision, for the
    registry, Verify, the planner (``budget.fp8_component``, ``lossless_component``,
    ``int8_component``), Repair and the runtime."""
    if snapshot is None:
        return "no base snapshot to compare it with"
    try:
        expected = json.loads((Path(snapshot) / name / "config.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return f"the base snapshot has no {name} config"
    except (OSError, ValueError) as error:
        return f"the base snapshot's {name} config is unreadable ({type(error).__name__})"
    try:
        actual = json.loads((Path(directory) / "config.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return "missing"
    except (OSError, ValueError) as error:
        return f"unreadable ({type(error).__name__})"
    # Constructors distinguish integer sizes from floats and booleans, including inside lists.
    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
        return f"differs from the base snapshot's {name} config"
    if name == "transformer" and not transformer_config_ok(actual):
        return f"lacks {', '.join(TRANSFORMER_CONFIG_KEYS)}"
    return None


def own_files(comp):
    """The names of the small files of ``comp`` that a repair writes again here (``Registry.local_repair``)."""
    if comp.kind == "convrot" and source_of(comp).step == "import_comfy":
        return CONVROT_OWN
    if comp.kind in ("lossless", "fp8") and source_of(comp).kind == "convert":
        return COPY_OWN
    return ()


def own_file_problem(registry, comp, path, record=None):
    """The problem of one of a copy's own files in place (``own_files``), or None: a config
    that is not the base snapshot's (``copy_config_problem``), or a file whose bytes differ
    from the digest recorded when the manager made it; with no digest recorded, ConvRot's
    index against its shards' headers."""
    if path.name == "config.json":
        problem = copy_config_problem(registry.snapshot, path.parent, ROLES[comp.role])
        if problem:
            return problem
    expected = (record or {}).get("sha256")
    if expected:
        try:
            actual = file_sha256(path)
        except OSError as error:
            return f"unreadable: {error}"
        return None if actual == expected else f"digest {actual[:12]}… differs from {expected[:12]}…"
    if path.name != "config.json":
        return _convrot_own_file(registry, comp, path)
    return None


def int8_index_bytes(directory, shards):
    """The index tools/import_comfy_int8.py writes for ``shards`` (file names in
    ``directory``), from their headers: the shards in name order, each one's tensors in
    name order, and the total of their bytes."""
    from .weights import read_header
    weight_map, total = {}, 0
    for shard in sorted(shards):
        refs = read_header(Path(directory) / shard)
        for name in sorted(refs):
            weight_map[name] = shard
            total += refs[name].nbytes
    return json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2).encode("utf-8")


def _convrot_own_file(registry, comp, path):
    """ConvRot's index with no digest recorded (an import made before the manager recorded
    them), against its shards' headers. The problem, or None."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        shards = [Path(f.path).name for f in comp.files
                  if f.path.endswith(".safetensors") and not f.path.startswith(STAGING)]
        expected = json.loads(int8_index_bytes(path.parent, shards))
        if data.get("weight_map") != expected["weight_map"]:
            return "its weight map differs from the shards' headers"
    except (OSError, ValueError, KeyError, AttributeError) as error:
        return f"unreadable: {error}"
    return None


# By kind: a component is complete when its files are at their sizes (base), or when the
# check the runtime itself uses says so.
_CHECKS = {None: _check_base, "bf16": _check_bf16, "lossless": _check_lossless, "fp8": _check_fp8,
           "convrot": _check_convrot}


# ---- what the engine sees ------------------------------------------------------------------


@dataclass
class Weights:
    """The weights a planner may use, per role: kind -> directory."""
    dit: dict = field(default_factory=dict)
    text: dict = field(default_factory=dict)

    def allowed(self):
        return {"dit": set(self.dit), "text": set(self.text)}


def planner_weights(snapshot, fp8_dir=None, lossless_dir=None, lossless=True, convrot_dir=None):
    """The complete weights the planner may choose from, wherever they are (the engine's
    own directories, which the command line may point elsewhere than the registry).
    ConvRot is listed when complete; whether Triton lets the planner use it is the
    caller's to check. ConvRot imported by the model manager must also hold every file
    the manager recorded for it (``managed_complete``).

    A component the model manager recorded as damaged (a Verify found a file wrong,
    ``Registry.damaged``) is left out even when its files look complete: none when the
    base files are damaged."""
    from . import budget
    snapshot = Path(snapshot)
    fp8_dir = Path(fp8_dir) if fp8_dir else Path(str(snapshot) + "-fp8")
    lossless_dir = Path(lossless_dir) if lossless_dir else Path(str(snapshot) + "-lossless")
    convrot_dir = Path(convrot_dir) if convrot_dir else Path(str(snapshot) + "-convrot")
    found = Weights()
    damaged = damaged_directories(snapshot.parent)
    if _resolved(snapshot) in damaged:
        return found

    def usable(directory):
        return directory is not None and _resolved(directory) not in damaged

    if usable(convrot_component(snapshot, convrot_dir / "transformer")):
        found.dit["convrot"] = convrot_dir / "transformer"
    for role, name in ROLES.items():
        kinds = getattr(found, role)
        if bf16_component(snapshot, name) and usable(snapshot / name):
            kinds["bf16"] = snapshot / name
        if lossless and usable(directory := budget.lossless_component(snapshot, lossless_dir, name)):
            kinds["lossless"] = directory
        if usable(directory := budget.fp8_component(snapshot, fp8_dir, name)):
            kinds["fp8"] = directory
    return found


def convrot_component(snapshot, directory):
    """``directory`` when it holds a complete ConvRot transformer for ``snapshot``: its
    import complete with the rotation the runtime uses (``int8_component``), and, when the
    model manager installed it, every file its record lists (``managed_complete``) and
    none recorded as damaged. None otherwise; the engine's choice, and the planner's
    command line's for ``--convrot-dir`` (third re-review of 0.2.0). Whether Triton lets the planner use it is the caller's to check."""
    directory = Path(directory)
    if int8_component(directory, rotate=256, snapshot=snapshot) is None or \
            not managed_complete(Path(snapshot).parent, directory) or \
            _resolved(directory) in damaged_directories(Path(snapshot).parent):
        return None
    return directory


def _resolved(path):
    try:
        return Path(path).resolve()
    except OSError:
        return Path(path).absolute()


def managed_complete(models_dir, directory):
    """Whether ``directory``, when it is the directory of a component the model manager
    installed in ``models_dir``, holds every file its record lists. True for a directory
    the manager did not install (the command line's own), or with no record."""
    try:
        registry = Registry(models_dir)
        target = _resolved(directory)
        records = registry.records()
        for comp in COMPONENTS:
            files = (records.get(comp.id) or {}).get("files") if isinstance(records.get(comp.id), dict) else None
            if not isinstance(files, dict) or _resolved(registry.path(comp.directory)) != target:
                continue
            if any(not registry.path(name).is_file() for name in files if not name.startswith(STAGING)):
                return False
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False
    return True


def damaged_directories(models_dir):
    """The directories of the components recorded as damaged in ``models_dir``."""
    try:
        registry = Registry(models_dir)
        return {_resolved(registry.path(BY_ID[id_].directory)) for id_ in registry.damaged()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return set()


def bf16_component(snapshot, name):
    """The snapshot's bf16 component, when complete: its index (the last file a download
    writes) and every shard it names, with readable headers."""
    from .weights import index_directory
    directory = Path(snapshot) / name
    try:
        indexes = list(directory.glob("*.index.json"))
        if not indexes:
            return None
        refs = index_directory(directory, packed=False)
        for index in indexes:
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            if any(key not in refs or Path(refs[key].path).name != shard for key, shard in weight_map.items()):
                return None
    except (OSError, ValueError, KeyError):
        return None
    return directory if refs else None


def missing_for(mode, registry):
    """What the UI says when ``mode`` cannot run: the bytes to download and the components."""
    plan = registry.pack_plan(mode)
    download, disk, _ = registry.plan_bytes(plan)
    return {"pack": mode, "components": plan, "download_GB": round(download / GB, 1), "disk_GB": round(disk / GB, 1)}


def base_ready(snapshot):
    """The base files in ``snapshot`` (any directory with the snapshot's layout), at their sizes."""
    snapshot = Path(snapshot)
    for file in BASE_FILES:
        path = snapshot / file.path.split("/", 1)[1]
        if not path.is_file() or path.stat().st_size != file.size:
            return False
    return True
