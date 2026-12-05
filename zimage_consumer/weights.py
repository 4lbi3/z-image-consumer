"""Locate checkpoint tensors inside safetensors files without loading them."""

from dataclasses import dataclass
import json
from pathlib import Path
import struct

import torch

DTYPES = {"F8_E4M3": torch.float8_e4m3fn, "BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "I64": torch.int64}


@dataclass(frozen=True)
class TensorRef:
    name: str
    path: str
    offset: int  # absolute byte offset of the tensor data in the file
    nbytes: int
    dtype: torch.dtype
    shape: tuple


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


def index_directory(directory):
    """All tensors of every ``*.safetensors`` file in a directory, by checkpoint name."""
    refs = {}
    for path in sorted(Path(directory).glob("*.safetensors")):
        for name, ref in read_header(path).items():
            if name in refs:
                raise ValueError(f"{name} appears in two files")
            refs[name] = ref
    return refs
