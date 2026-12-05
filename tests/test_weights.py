"""Checkpoint headers and streamed reads: a short file is an error, never bytes from a reused buffer."""

import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from zimage_consumer.streaming import Reader, Stats, Unit
from zimage_consumer.weights import CorruptCheckpoint, read_header


def raw_safetensors(path, header, data):
    blob = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + data)


class Header(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_valid_file(self):
        path = self.tmp / "ok.safetensors"
        save_file({"a": torch.ones(3, dtype=torch.bfloat16), "b": torch.zeros(2, 2)}, str(path))
        refs = read_header(path)
        self.assertEqual(refs["a"].nbytes, 6)
        self.assertEqual(refs["b"].nbytes, 16)

    def test_refused(self):
        cases = {
            # 16 bytes declared (8 bf16), 8 present: the case of the review
            "truncated": ({"w": {"dtype": "BF16", "shape": [8], "data_offsets": [0, 16]}}, b"\0" * 8),
            "shape and range disagree": ({"w": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 16]}}, b"\0" * 16),
            "gap between tensors": ({"a": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]},
                                     "b": {"dtype": "BF16", "shape": [2], "data_offsets": [8, 12]}}, b"\0" * 12),
            "overlapping tensors": ({"a": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]},
                                     "b": {"dtype": "BF16", "shape": [2], "data_offsets": [4, 8]}}, b"\0" * 8),
            "trailing bytes": ({"w": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}, b"\0" * 6),
            "unknown dtype": ({"w": {"dtype": "Q4", "shape": [2], "data_offsets": [0, 4]}}, b"\0" * 4),
        }
        for name, (header, data) in cases.items():
            with self.subTest(name):
                path = self.tmp / f"{name}.safetensors"
                raw_safetensors(path, header, data)
                with self.assertRaises(CorruptCheckpoint):
                    read_header(path)
        short = self.tmp / "short.safetensors"
        short.write_bytes(b"\x10\0\0")
        with self.assertRaises(CorruptCheckpoint):
            read_header(short)
        header_cut = self.tmp / "header_cut.safetensors"
        header_cut.write_bytes(struct.pack("<Q", 1000) + b"{}")
        with self.assertRaises(CorruptCheckpoint):
            read_header(header_cut)


class Module(torch.nn.Module):
    def __init__(self, sizes):
        super().__init__()
        for name, size in sizes.items():
            self.register_parameter(name, torch.nn.Parameter(torch.empty(size, dtype=torch.bfloat16)))


def host_buffer(nbytes):
    """Page-aligned host memory, as unbuffered reads need: pinned if CUDA is there."""
    if torch.cuda.is_available():
        return torch.empty(nbytes, dtype=torch.uint8).pin_memory()
    return torch.empty(nbytes, dtype=torch.uint8)


class StreamedRead(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def make(self, sizes):
        path = self.tmp / "w.safetensors"
        tensors = {name: torch.arange(size, dtype=torch.float32).to(torch.bfloat16) + index
                   for index, (name, size) in enumerate(sizes.items())}
        save_file(tensors, str(path))
        refs = read_header(path)
        unit = Unit("u", Module(sizes), refs)
        return path, tensors, unit

    def modes(self):
        return ["buffered", "direct"] if torch.cuda.is_available() else ["buffered"]

    def test_last_block_with_padding_reads_whole(self):
        # 3000 bf16 values: the file ends inside a 4096-byte block, the span is longer than the file.
        path, tensors, unit = self.make({"w": 3000})
        self.assertGreater(unit.spans[0][2], path.stat().st_size - unit.spans[0][1])
        for mode in self.modes():
            with self.subTest(mode):
                host = host_buffer(unit.host_bytes)
                host.fill_(0xAB)
                reader = Reader(mode)
                reader.read(unit, host, Stats())
                reader.close()
                ref, offset, _ = unit.raw[0]
                values = host[offset:offset + ref.nbytes].view(torch.bfloat16)
                self.assertTrue(torch.equal(values, tensors["w"]))

    def test_file_truncated_after_indexing_is_an_error(self):
        path, _, unit = self.make({"a": 1000, "w": 3000})
        size = path.stat().st_size
        with open(path, "r+b") as handle:  # cut into the last tensor, as a damaged copy would
            handle.truncate(size - 4000)
        for mode in self.modes():
            with self.subTest(mode):
                host = host_buffer(unit.host_bytes)
                host.fill_(0xAB)  # what a reused staging buffer holds
                reader = Reader(mode)
                with self.assertRaises(OSError):
                    reader.read(unit, host, Stats())
                reader.close()


if __name__ == "__main__":
    unittest.main()
