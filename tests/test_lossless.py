"""Compressed weights end to end on the CPU: converter, index, unit layout, and the decode
in place inside a slot (simulated with the CPU decoder), byte for byte against the bf16 unit."""

import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import torch
from safetensors.torch import save_file

from zimage_consumer import budget, compress, streaming
from zimage_consumer.streaming import Reader, Stats, Unit
from zimage_consumer.weights import CorruptCheckpoint, PackedRef, index_directory

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("convert_lossless", ROOT / "tools" / "convert_lossless.py")
convert_lossless = importlib.util.module_from_spec(spec)
spec.loader.exec_module(convert_lossless)


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = torch.nn.Parameter(torch.empty(320, dtype=torch.bfloat16), requires_grad=False)
        self.q = torch.nn.Parameter(torch.empty(320, 256, dtype=torch.bfloat16), requires_grad=False)
        self.bias = torch.nn.Parameter(torch.empty(256, dtype=torch.float32), requires_grad=False)
        self.out = torch.nn.Parameter(torch.empty(256, 640, dtype=torch.bfloat16), requires_grad=False)
        self.small = torch.nn.Parameter(torch.empty(64, 64, dtype=torch.bfloat16), requires_grad=False)


class Overlap(AssertionError):
    pass


def cpu_decode_into(out, parts, stream=None):
    """``compress.decode_into`` on the CPU: reads the parts where they are in the buffer.
    On the GPU a decode whose output overlaps its own parts races with itself: refused."""
    compress.check_parts(out, parts)
    low, high = out.data_ptr(), out.data_ptr() + out.numel() * out.element_size()
    for t in parts.values():
        if t.data_ptr() < high and low < t.data_ptr() + t.numel() * t.element_size():
            raise Overlap("the output overlaps the parts it is decoded from")
    bits = compress.decode_cpu({p: t.view({"lut": torch.int16, "tiles": torch.int64, "lengths": torch.int16,
                                           "words": torch.int32, "sm": torch.uint8}[p]) for p, t in parts.items()})
    out.view(torch.int16).copy_(bits.to(torch.int32).to(torch.int16))


def place(unit, host, size, packed=None):
    """The buffer a streamed (or resident) load produces, on the CPU."""
    buffer = torch.full((size,), 0xCD, dtype=torch.uint8)
    with mock.patch.object(streaming.compress, "decode_into", cpu_decode_into):
        streaming.copy_unit(unit, host, buffer, packed)
    return buffer


class Lossless(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        torch.manual_seed(0)
        self.tensors = {
            "layers.0.norm": torch.randn(320).to(torch.bfloat16),
            "layers.0.q": (torch.randn(320, 256) * 0.02).to(torch.bfloat16),
            "layers.0.bias": torch.randn(256),
            "layers.0.out": (torch.randn(256, 640) * 0.05).to(torch.bfloat16),
            "layers.0.small": torch.randn(64, 64).to(torch.bfloat16),
            "x_embedder.weight": (torch.randn(256, 256) * 0.02).to(torch.bfloat16),
        }
        source = self.tmp / "snap" / "transformer"
        source.mkdir(parents=True)
        save_file(self.tensors, str(source / "model.safetensors"))
        # The transformer's config as the snapshot has it: one layer (layers.0), no refiner.
        (source / "config.json").write_text('{"n_layers": 1, "n_refiner_layers": 0}')
        self.source = source

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def convert(self):
        argv = ["convert_lossless.py", str(self.tmp / "snap"), "--component", "transformer", "--keep-free-gib", "0"]
        with mock.patch("sys.argv", argv), mock.patch("builtins.print"):
            convert_lossless.main()
        return self.tmp / "snap-lossless" / "transformer"

    def test_conversion_record_and_index(self):
        target = self.convert()
        record = json.loads((target / convert_lossless.MARKER).read_text())
        self.assertEqual(record["format"], compress.FORMAT)
        self.assertEqual(record["summary"]["compressed_tensors"], 2)  # q and out: the others stay
        for name, entry in record["tensors"].items():
            self.assertEqual(entry.get("decoded_sha256", entry["source_sha256"]), entry["source_sha256"])
        refs = index_directory(target)
        self.assertEqual(set(refs), set(self.tensors))
        self.assertIsInstance(refs["layers.0.q"], PackedRef)
        self.assertEqual(refs["layers.0.q"].shape, (320, 256))
        self.assertEqual(refs["layers.0.q"].nbytes, 320 * 256 * 2)
        self.assertNotIsInstance(refs["x_embedder.weight"], PackedRef)  # outside the blocks
        self.assertNotIsInstance(refs["layers.0.small"], PackedRef)  # fewer than 65536 values
        raw = index_directory(target, packed=False)
        self.assertIn("layers.0.q.lossless.words", raw)
        # The parts of one tensor follow one another in the file, in the source's order.
        names = sorted(raw, key=lambda n: raw[n].offset)
        q = names.index("layers.0.q.lossless.lut")
        self.assertEqual(names[q:q + 5], [f"layers.0.q.lossless.{p}" for p in compress.PARTS])

    def test_slot_and_resident_hold_the_bf16_bytes(self):
        target = self.convert()
        plain = index_directory(self.source)
        packed = index_directory(target)
        block = Block()
        names = [n for n, _ in block.named_parameters()]
        reference = Unit("dit.layers.0", block, {n: plain[f"layers.0.{n}"] for n in names})
        unit = Unit("dit.layers.0", block, {n: packed[f"layers.0.{n}"] for n in names})
        self.assertEqual(unit.device_bytes, reference.device_bytes)
        self.assertEqual(unit.device_offsets, reference.device_offsets)
        self.assertLess(unit.host_bytes, reference.host_bytes)
        self.assertLess(unit.weight_bytes, reference.weight_bytes)
        self.assertLess(unit.slot_bytes, unit.device_bytes + unit.packed_bytes)  # decoded in place
        self.assertEqual(len(unit.decodes), 2)

        def load(u):
            host = torch.zeros(u.host_bytes, dtype=torch.uint8)
            reader = Reader("buffered")
            reader.read(u, host, Stats())
            reader.close()
            return host

        expected = place(reference, load(reference), reference.device_bytes)
        host = load(unit)
        # A slot larger than this unit needs, as a slot shared with larger units is.
        for size in (unit.slot_bytes, unit.slot_bytes + 4096):
            slot = place(unit, host, size)
            for name, offset in reference.device_offsets.items():
                n = plain[name].nbytes
                self.assertTrue(torch.equal(slot[offset:offset + n], expected[offset:offset + n]), name)
        resident = place(unit, host, unit.device_bytes, torch.zeros(unit.packed_bytes, dtype=torch.uint8))
        for name, offset in reference.device_offsets.items():
            n = plain[name].nbytes
            self.assertTrue(torch.equal(resident[offset:offset + n], expected[offset:offset + n]), name)

    def test_a_slot_one_alignment_short_is_refused(self):
        # Negative control: decoding in place needs the slack the unit asks for.
        target = self.convert()
        packed = index_directory(target)
        block = Block()
        unit = Unit("dit.layers.0", block, {n: packed[f"layers.0.{n}"] for n, _ in block.named_parameters()})
        host = torch.zeros(unit.host_bytes, dtype=torch.uint8)
        Reader("buffered").read(unit, host, Stats())
        place(unit, host, unit.slot_bytes)
        unit.slot_bytes -= streaming.DEVICE_ALIGN
        with self.assertRaises(Overlap):
            place(unit, host, unit.slot_bytes)

    def test_incomplete_parts_are_refused(self):
        target = self.convert()
        raw = index_directory(target, packed=False)
        from safetensors.torch import load_file
        tensors = load_file(str(target / "model.safetensors"))
        del tensors["layers.0.out.lossless.lengths"]
        save_file(tensors, str(target / "model.safetensors"))
        self.assertIn("layers.0.out.lossless.lengths", raw)
        with self.assertRaises(CorruptCheckpoint):
            index_directory(target)

    def test_the_planner_sizes_a_unit_as_the_runtime_does(self):
        target = self.convert()
        packed = index_directory(target)
        block = Block()
        refs = {n: packed[f"layers.0.{n}"] for n, _ in block.named_parameters()}
        unit = Unit("dit.layers.0", block, refs)
        item = budget._item("dit.layers.0", list(refs.values()))
        self.assertEqual((item.host_bytes, item.device_bytes, item.slot),
                         (unit.host_bytes, unit.device_bytes, unit.slot_bytes))
        self.assertGreater(item.slot, item.device_bytes)
        self.assertEqual(item.decode_bytes, sum(r.nbytes for r in refs.values() if isinstance(r, PackedRef)))
        plain = index_directory(self.source)
        bf16 = budget._item("dit.layers.0", [plain[f"layers.0.{n}"] for n in refs])
        self.assertEqual((bf16.slot, bf16.decode_bytes), (bf16.device_bytes, 0))

    def test_only_a_complete_copy_is_offered(self):
        target = self.convert()
        snapshot, copy = self.tmp / "snap", self.tmp / "snap-lossless"
        self.assertEqual(budget.lossless_component(snapshot, copy, "transformer"), target)
        marker = target / convert_lossless.MARKER
        record = json.loads(marker.read_text())
        marker.write_text(json.dumps({**record, "format": "zic-lossless-bf16/0"}))
        self.assertIsNone(budget.lossless_component(snapshot, copy, "transformer"))  # another format
        marker.write_text(json.dumps(record))
        from safetensors.torch import load_file
        tensors = load_file(str(target / "model.safetensors"))
        del tensors["x_embedder.weight"]
        save_file(tensors, str(target / "model.safetensors"))
        self.assertIsNone(budget.lossless_component(snapshot, copy, "transformer"))  # a tensor missing
        marker.unlink()
        self.assertIsNone(budget.lossless_component(snapshot, copy, "transformer"))  # not finished

    def test_a_source_that_changes_is_caught(self):
        # Negative control: the converter's own check compares the decoded bytes with the source.
        decode = compress.decode_cpu
        with mock.patch.object(convert_lossless.compress, "decode_cpu", lambda c: decode(c) ^ 1):
            with self.assertRaises(AssertionError):
                self.convert()
        self.assertFalse((self.tmp / "snap-lossless" / "transformer" / convert_lossless.MARKER).exists())


if __name__ == "__main__":
    unittest.main()
