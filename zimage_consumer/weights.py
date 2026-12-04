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


def read_header(path):
    with open(path, "rb") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(length))
    header.pop("__metadata__", None)
    base = 8 + length
    refs = {}
    for name, entry in header.items():
        start, end = entry["data_offsets"]
        refs[name] = TensorRef(name, str(path), base + start, end - start, DTYPES[entry["dtype"]], tuple(entry["shape"]))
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
