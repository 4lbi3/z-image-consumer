"""External review 0.2.0, item 12: with ConvRot as the only transformer (the performance
pack alone), ``App.minimum()`` probes with the inventories and constraints of the real
plan, so the page's Least preset finds a VRAM and then a RAM budget that fit. Weights'
sizes from ``tests/data`` (synthetic.py); the engine is built without its weights."""

from collections import OrderedDict
from dataclasses import replace
import math
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from zimage_consumer import budget, models, server
from zimage_consumer.engine import Engine

import synthetic


def performance_pack_engine():
    root = Path(tempfile.mkdtemp())
    engine = Engine.__new__(Engine)
    engine.root = root
    engine.snapshot = root / models.SNAPSHOT
    engine.fp8_dir, engine.lossless_dir = root / "fp8", root / "lossless"
    engine.convrot_dir = root / "convrot"
    engine.lossless_wanted = True
    engine.compile_dir = root / ".zic-compile"
    engine.compiled_keys = set()
    found = models.Weights(dit={"convrot": root / "c"}, text={"bf16": root / "e"})
    convrot = replace(synthetic.convrot(), compiled=False)
    with mock.patch.object(models, "planner_weights", return_value=found), \
            mock.patch.object(budget.Inventory, "from_snapshot", side_effect=lambda s, d=None, t=None: replace(convrot)), \
            mock.patch.object(Engine, "triton_ready", return_value=True):
        engine.refresh_weights()
    engine.machine = synthetic.laptop()
    engine.prompt_cache = (16, None)
    engine.runtime = engine.loaded = None
    engine.cached_now = set()
    engine.encoded = OrderedDict()
    engine.caption_tokens = lambda prompt: 128
    engine.vram_free_gib = lambda: 6.0
    engine.ram_room_gib = lambda: 64.0  # the host's free RAM is not the limit here (the admission reads it)
    engine.compiled_cached = lambda: set()
    return engine


class LeastPreset(unittest.TestCase):
    def setUp(self):
        self.engine = performance_pack_engine()
        self.addCleanup(shutil.rmtree, self.engine.root, True)
        self.assertEqual(self.engine.allowed["dit"], {"convrot"})
        self.app = server.App.__new__(server.App)
        self.app.engine = self.engine
        self.settings = {"prompt": "a cat", "mode": "performance", "width": 1024, "height": 1024,
                         "vram_gib": 5.5, "ram_gib": 8.0}

    def plan(self):
        return self.app.plan(dict(self.settings))

    def test_the_minimum_is_found_with_convrot_alone(self):
        answer = self.plan()
        self.assertTrue(answer["ok"], answer.get("reason"))
        self.assertIn("vram", answer["minimum"])
        self.assertIn("ram", answer["minimum"])
        self.assertAlmostEqual(answer["minimum"]["vram"], 2.32, delta=0.3)

    def test_the_preset_applied_in_sequence_fits(self):
        # The page: VRAM first (rounded up to 0.1), a new plan, then RAM (rounded up to 0.5).
        minimum = self.plan()["minimum"]
        self.settings["vram_gib"] = math.ceil(minimum["vram"] * 10) / 10
        answer = self.plan()
        self.assertTrue(answer["ok"], answer.get("reason"))
        self.settings["ram_gib"] = math.ceil(answer["minimum"]["ram"] * 2) / 2
        answer = self.plan()
        self.assertTrue(answer["ok"], answer.get("reason"))
        self.assertEqual(answer["profile"]["dit"], "convrot")
        # And it is the least: 0.1 GiB of VRAM less does not fit.
        self.settings["vram_gib"] = round(self.settings["vram_gib"] - 0.1, 1)
        self.assertFalse(self.plan()["ok"])


if __name__ == "__main__":
    unittest.main()
