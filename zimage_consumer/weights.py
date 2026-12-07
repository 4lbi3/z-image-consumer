"""Locate checkpoint tensors inside safetensors files without loading them."""

from dataclasses import dataclass
import json
from pathlib import Path
import struct

import torch

DTYPES = {"F8_E4M3": torch.float8_e4m3fn, "BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32,
          "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8}
PACKED_SUFFIX = ".lossless."  # compress.SUFFIX: tensor X compressed is stored as X.lossless.<part>
PACKED_PARTS = ("lut", "tiles", "lengths", "words", "sm")  # compress.PARTS


@dataclass(frozen=True)
class TensorRef:
    name: str
    path: str
    offset: int  # absolute byte offset of the tensor data in the file
    nbytes: int
    dtype: torch.dtype
    shape: tuple


@dataclass(frozen=True)
class PackedRef:
    """A bf16 tensor stored compressed (``compress.py``): its logical name, shape and
    size, and the file tensors of its parts. ``path`` and ``offset`` are those of its
    first part, for what only needs to tell tensors apart."""

    name: str
    shape: tuple
    parts: tuple  # TensorRef per part, in PACKED_PARTS order
    dtype: torch.dtype = torch.bfloat16

    @property
    def nbytes(self):  # the decoded tensor
        numel = 1
        for size in self.shape:
            numel *= size
        return numel * 2

    @property
    def path(self):
        return self.parts[0].path

    @property
    def offset(self):
        return self.parts[0].offset

    @property
    def file_bytes(self):
        return sum(part.nbytes for part in self.parts)


class CorruptCheckpoint(ValueError):
    pass


def read_header(path):
    """Tensor locations of a safetensors file, refused unless the file holds every byte they need.

    As the format requires, the tensors' byte ranges must follow one another from the start of
    the data and end exactly at the end of the file, each as long as its shape and dtype say.
    """
    size = Path(path).stat().st_size
    with open(path, "rb") as handle:
        prefix = handle.read(8)
        if len(prefix) < 8:
            raise CorruptCheckpoint(f"{path}: {size} bytes, not a safetensors file")
        length = struct.unpack("<Q", prefix)[0]
        if length > size - 8:
            raise CorruptCheckpoint(f"{path}: header of {length} bytes in a file of {size}: truncated")
        try:
            header = json.loads(handle.read(length))
        except ValueError as error:
            raise CorruptCheckpoint(f"{path}: unreadable header ({error})") from None
    header.pop("__metadata__", None)
    base = 8 + length
    refs, ranges = {}, []
    for name, entry in header.items():
        start, end = entry["data_offsets"]
        dtype = DTYPES.get(entry["dtype"])
        if dtype is None:
            raise CorruptCheckpoint(f"{path}: {name} has dtype {entry['dtype']}")
        expected = torch.Size(entry["shape"]).numel() * torch.empty((), dtype=dtype).element_size()
        if not 0 <= start <= end or end - start != expected:
            raise CorruptCheckpoint(f"{path}: {name} spans {start}..{end}, its shape and dtype need {expected} bytes")
        ranges.append((start, end, name))
        refs[name] = TensorRef(name, str(path), base + start, end - start, dtype, tuple(entry["shape"]))
    position = 0
    for start, end, name in sorted(ranges):
        if start != position:
            raise CorruptCheckpoint(f"{path}: {name} starts at {start}, the previous tensor ends at {position}")
        position = end
    if base + position != size:
        raise CorruptCheckpoint(f"{path}: the tensors end at byte {base + position}, the file has {size}"
                                + (": truncated" if base + position > size else ""))
    return refs


def index_directory(directory, packed=True):
    """All tensors of every ``*.safetensors`` file in a directory, by checkpoint name.

    A compressed tensor's parts are gathered into one ``PackedRef`` under the tensor's own
    name (``packed=False``: the parts as they are in the files)."""
    refs = {}
    for path in sorted(Path(directory).glob("*.safetensors")):
        for name, ref in read_header(path).items():
            if name in refs:
                raise ValueError(f"{name} appears in two files")
            refs[name] = ref
    return gather_packed(refs) if packed else refs


def gather_packed(refs):
    """``refs`` with the parts of every compressed tensor replaced by its ``PackedRef``."""
    groups = {}
    for name in refs:
        base, found, part = name.rpartition(PACKED_SUFFIX)
        if found and part in PACKED_PARTS:
            groups.setdefault(base, {})[part] = refs[name]
    if not groups:
        return refs
    out = {name: ref for name, ref in refs.items() if name.rpartition(PACKED_SUFFIX)[0] not in groups}
    for base, parts in groups.items():
        missing = [p for p in PACKED_PARTS if p not in parts]
        if missing:
            raise CorruptCheckpoint(f"{base}: compressed tensor without its parts {missing}")
        if base in out:
            raise CorruptCheckpoint(f"{base}: stored both compressed and as it is")
        sm = parts["sm"]
        if sm.dtype != torch.uint8 or len({p.path for p in parts.values()}) != 1:
            raise CorruptCheckpoint(f"{base}: malformed compressed tensor")
        out[base] = PackedRef(base, sm.shape, tuple(parts[p] for p in PACKED_PARTS))
    return out
