"""The review's second-priority fixes.

- A PNG's metadata reaches the page only through a typed schema (``server.public_metadata``)
  and the page writes it with ``textContent``.
- The seed travels as a decimal string: 2^63 - 1 survives the round trip.
- A partial FP8 conversion is never offered, and never stops the bf16 weights.
- The RAM default is what is available now, not raised to a floor; the prompt cache is
  in the RAM peak.
- The transformer's sequence is padded as diffusers pads it (272x272: 320 image tokens).
- The persistent prompt cache key changes with the weights' contents and the numeric
  environment.
"""

import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import torch
from safetensors.torch import save_file

from zimage_consumer import budget, runtime as runtime_module
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import synthetic  # noqa: E402
from zimage_consumer.engine import Engine, Request
from zimage_consumer.server import public_metadata, request_view

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "models" / "Z-Image-Turbo"
MACHINE = ROOT / "logs" / "laptop-calibrated3.json"
GiB = 2**30

GOOD = {"request": {"prompt": "a cat", "width": 1024, "height": 1024, "seed": 9223372036854775807,
                    "vram_gib": 5.5, "ram_gib": 9.0, "mode": "exact"},
        "profile": {"dit": "bf16", "text": "bf16", "decode": "exact"}, "exact": True,
        "pixels_sha256": "ab" * 32, "seconds": {"total": 35.1}, "predicted_seconds": 33.0,
        "memory": {}, "steps": 8, "guidance_scale": 0.0, "created": "2026-12-05T10:00:00"}


def variant(path, value):
    data = json.loads(json.dumps(GOOD))
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return data


class Metadata(unittest.TestCase):
    def test_good_metadata_passes_with_the_seed_as_text(self):
        clean = public_metadata(GOOD)
        self.assertEqual(clean["request"]["seed"], "9223372036854775807")
        self.assertEqual(clean["profile"], GOOD["profile"])
        self.assertNotIn("memory", clean)

    def test_markup_where_a_value_belongs_is_refused(self):
        attack = '<img src=x onerror="alert(1)">'
        for path in (("request", "mode"), ("request", "width"), ("request", "seed"), ("profile", "dit"),
                     ("profile", "decode"), ("pixels_sha256",), ("seconds", "total"), ("exact",)):
            with self.subTest(path=path):
                self.assertIsNone(public_metadata(variant(path, attack)))

    def test_missing_or_wrong_shapes_are_refused(self):
        self.assertIsNone(public_metadata(None))
        self.assertIsNone(public_metadata({}))
        self.assertIsNone(public_metadata(variant(("request",), "x")))
        self.assertIsNone(public_metadata(variant(("exact",), 1)))

    def test_a_prompt_is_text_and_stays_text(self):
        clean = public_metadata(variant(("request", "prompt"), "<b>cat</b>"))
        self.assertEqual(clean["request"]["prompt"], "<b>cat</b>")  # the page sets it with textContent

    def test_the_page_never_puts_metadata_in_markup(self):
        page = (ROOT / "zimage_consumer" / "ui" / "index.html").read_text(encoding="utf-8")
        show = page[page.index("function showImage"):page.index("// ---- start")]
        self.assertNotIn("innerHTML", show)
        self.assertNotIn("insertAdjacentHTML", show)


class Seed(unittest.TestCase):
    def test_largest_seed_round_trip(self):
        request = Request.from_dict({"prompt": "a cat", "seed": "9223372036854775807"})
        self.assertEqual(request.seed, 2**63 - 1)
        self.assertEqual(request_view(request)["seed"], "9223372036854775807")
        self.assertEqual(json.loads(json.dumps(request_view(request)))["seed"], "9223372036854775807")

    def test_bad_seeds_are_refused(self):
        for seed in ("9223372036854775808", "-1", "1e3", "12.5", 12.5, True, "", "0x10"):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                Request.from_dict({"prompt": "a cat", "seed": seed})

    def test_whole_numbers_still_accepted(self):
        self.assertEqual(Request.from_dict({"prompt": "a cat", "seed": 7}).seed, 7)
        self.assertEqual(Request.from_dict({"prompt": "a cat", "seed": 7.0}).seed, 7)


# The transformer config of the tiny snapshot and of its copies (models.copy_config_problem).
TINY_CONFIG = '{"n_layers": 2, "n_refiner_layers": 0}'


def tiny_snapshot(root):
    """A snapshot with the base files' transformer config only, for ``tiny_component``'s copies."""
    (root / "snap" / "transformer").mkdir(parents=True, exist_ok=True)
    (root / "snap" / "transformer" / "config.json").write_text(TINY_CONFIG, encoding="utf-8")
    return root / "snap"


def tiny_component(directory, marker=True, drop_shard=False, truncate=False):
    directory.mkdir(parents=True)
    (directory / "config.json").write_text(TINY_CONFIG, encoding="utf-8")
    weight_map = {}
    for index in range(2):
        name = f"model-0000{index + 1}-of-00002.safetensors"
        save_file({f"layer.{index}.weight": torch.ones(4, 4)}, str(directory / name))
        weight_map[f"layer.{index}.weight"] = name
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
    if drop_shard:
        (directory / "model-00002-of-00002.safetensors").unlink()
    if truncate:
        path = directory / "model-00002-of-00002.safetensors"
        path.write_bytes(path.read_bytes()[:-8])
    if marker:
        (directory / "CONVERSION_FP8.json").write_text("{}", encoding="utf-8")


class PartialFp8(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_complete_component(self):
        tiny_component(self.tmp / "transformer")
        snapshot = tiny_snapshot(self.tmp)
        self.assertEqual(budget.fp8_component(snapshot, self.tmp, "transformer"), self.tmp / "transformer")

    def test_incomplete_components_are_not_offered(self):
        for name, options in (("running", {"marker": False}), ("lost", {"drop_shard": True}),
                              ("cut", {"truncate": True})):
            with self.subTest(name=name):
                tiny_component(self.tmp / name / "transformer", **options)
                self.assertIsNone(budget.fp8_component(tiny_snapshot(self.tmp), self.tmp / name, "transformer"))
                self.assertIsNone(budget.fp8_inventory(SNAPSHOT, self.tmp / name))

    @unittest.skipUnless((SNAPSHOT / "transformer").is_dir() and MACHINE.exists(), "needs the weights")
    def test_only_the_complete_component_is_planned(self):
        fp8_dir = Path(str(SNAPSHOT) + "-fp8")
        if not (fp8_dir / "transformer" / "CONVERSION_FP8.json").exists():
            self.skipTest("needs the FP8 transformer")
        real = budget.fp8_component

        def only_transformer(snapshot, directory, component):
            return real(snapshot, directory, component) if component == "transformer" else None

        with mock.patch.object(budget, "fp8_component", only_transformer):
            fp8 = budget.fp8_inventory(SNAPSHOT, fp8_dir)
        self.assertTrue(fp8.dit_fp8)
        self.assertFalse(fp8.text_fp8)
        inventory = budget.Inventory.from_snapshot(SNAPSHOT)
        machine = budget.Machine.load(MACHINE)
        result = budget.plan(inventory, machine, 1024, 1024, 5.5, 16.0, mode="performance", fp8=fp8)
        offered = {(a["dit"], a["text"]) for a in result["alternatives"]}
        self.assertTrue(offered)
        self.assertTrue(all(text == "bf16" for _, text in offered))
        # Exact mode never looks at the FP8 weights.
        self.assertTrue(budget.plan(inventory, machine, 1024, 1024, 5.5, 16.0)["exact"])


class RamDefaults(unittest.TestCase):
    def engine(self):
        engine = Engine.__new__(Engine)
        engine.machine = budget.Machine(device_total=6 * GiB, context_bytes=1 * GiB)
        engine.runtime = None
        return engine

    def test_two_gib_available_is_not_raised_to_four(self):
        memory = mock.Mock(available=2 * GiB, total=16 * GiB)
        with mock.patch("psutil.virtual_memory", return_value=memory), \
                mock.patch.object(torch.cuda, "mem_get_info", return_value=(5 * GiB, 6 * GiB)), \
                mock.patch.object(torch.cuda, "memory_reserved", return_value=0):
            self.assertEqual(self.engine().defaults()["ram_gib"], 1.0)

    def test_prompt_cache_is_in_the_ram_peak(self):
        inventory, machine = synthetic.inventory(), synthetic.laptop()  # no weights needed
        peaks = [budget.evaluate(inventory, machine, 1024, 1024, 5.5, 0, 0, prompt_cache_entries=n)
                 ["memory"]["ram_peak_MiB"] for n in (0, 16, 1000)]
        self.assertEqual(peaks[1] - peaks[0], 16 * budget.PROMPT_CACHE_BYTES // 2**20)
        self.assertEqual(peaks[2] - peaks[0], 1000 * budget.PROMPT_CACHE_BYTES // 2**20)
        low = budget.plan(inventory, machine, 1024, 1024, 5.5, 8.0, prompt_cache_entries=0)
        high = budget.plan(inventory, machine, 1024, 1024, 5.5, 8.0, prompt_cache_entries=1000)
        self.assertLess(high["layout"]["ram_cache_MiB"], low["layout"]["ram_cache_MiB"])


class SyntheticInventory(unittest.TestCase):
    @unittest.skipUnless((SNAPSHOT / "transformer").is_dir(), "needs the weights' headers")
    def test_matches_the_snapshot(self):
        self.assertEqual(synthetic.inventory(), budget.Inventory.from_snapshot(SNAPSHOT))


class Padding(unittest.TestCase):
    def test_tokens_padded_as_diffusers(self):
        self.assertEqual(budget.dit_tokens(272, 272, 1), 320 + 32)
        self.assertEqual(budget.dit_tokens(1024, 1024, 100), 4096 + 128)

    def test_runtime_counts_as_the_planner(self):
        source = Path(runtime_module.__file__).read_text(encoding="utf-8")
        line = next(l for l in source.splitlines() if l.strip().startswith("image_tokens = "))
        x = [torch.empty(16, 1, 34, 34)]  # 272x272 latents
        self.assertEqual(eval(line.split("=", 1)[1], {"x": x}), 320)


class PromptCacheKey(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.path = self.tmp / "text_encoder" / "model.safetensors"
        self.path.parent.mkdir()
        save_file({"w": torch.ones(2)}, str(self.path))
        from zimage_consumer.weights import index_directory
        self.refs = index_directory(self.path.parent)
        self.environment = {"torch": "2.10", "cuda": "13.0", "device": "RTX 3060"}

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def identity(self):
        with mock.patch.object(runtime_module, "numeric_environment", lambda: dict(self.environment)):
            return runtime_module.prompt_cache_identity(self.refs, self.tmp)

    def test_same_weights_same_environment_same_key(self):
        self.assertEqual(self.identity(), self.identity())

    def test_other_environment_other_key(self):
        before = self.identity()
        self.environment["cuda"] = "12.8"
        self.assertNotEqual(self.identity(), before)

    def test_rewritten_weights_other_key(self):
        before = self.identity()
        save_file({"w": torch.zeros(2)}, str(self.path))  # same layout, other contents
        stat = self.path.stat()
        os.utime(self.path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
        self.assertNotEqual(self.identity(), before)

    def test_replaced_file_with_a_stale_record_other_key(self):
        # The file is replaced by another with the same layout, its times copied over,
        # and CONVERSION.json still records the old digest.
        record = {"files": {"text_encoder/model.safetensors": {"sha256": "1" * 64}}}
        (self.tmp / "CONVERSION.json").write_text(json.dumps(record), encoding="utf-8")
        before = self.identity()
        other = self.tmp / "other.safetensors"
        save_file({"w": torch.zeros(2)}, str(other))
        stat = self.path.stat()
        os.utime(other, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        os.replace(other, self.path)
        self.assertEqual(self.path.stat().st_mtime_ns, stat.st_mtime_ns)
        self.assertNotEqual(self.identity(), before)

    def test_recorded_sha256_is_part_of_the_identity(self):
        record = {"files": {"text_encoder/model.safetensors": {"sha256": "1" * 64}}}
        (self.tmp / "CONVERSION.json").write_text(json.dumps(record), encoding="utf-8")
        before = self.identity()
        record["files"]["text_encoder/model.safetensors"]["sha256"] = "2" * 64
        (self.tmp / "CONVERSION.json").write_text(json.dumps(record), encoding="utf-8")
        self.assertNotEqual(self.identity(), before)


if __name__ == "__main__":
    unittest.main()
