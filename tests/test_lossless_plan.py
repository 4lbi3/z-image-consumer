"""The planner with the compressed weights (docs/compression.md): it chooses, image by
image, between the bf16 weights and their exact compressed copy, counting the GPU
decode of every load and the longer streaming slots; the engine then loads the
weights it chose."""

from pathlib import Path
import sys
import unittest
from unittest import mock

from zimage_consumer import budget
from zimage_consumer.engine import Engine, Request

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synthetic  # noqa: E402

BF16 = {"dit": "bf16", "text": "bf16"}
LOSSLESS = {"dit": "lossless", "text": "bf16"}


class Planner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bf16, cls.lossless = synthetic.inventory(), synthetic.lossless()
        cls.vast, cls.laptop = synthetic.vast(), synthetic.laptop()

    def plan(self, size, vram, ram, machine=None, **options):
        return budget.plan(self.bf16, machine or self.vast, size, size, vram, ram, lossless=self.lossless, **options)

    def test_the_inventory_knows_its_weights(self):
        self.assertEqual((self.lossless.weights("dit"), self.lossless.weights("text")), ("lossless", "bf16"))
        self.assertEqual(self.bf16.weights("dit"), "bf16")
        for unit in self.lossless.dit + self.lossless.refiners:
            self.assertLess(unit.host_bytes, 0.7 * unit.device_bytes)
            self.assertGreater(unit.slot, unit.device_bytes)
            self.assertGreater(unit.decode_bytes, 0.99 * unit.device_bytes)

    def test_each_image_gets_the_faster_weights_both_exact(self):
        # The VAST's timings (docs/evidence/compression/timing-vast.txt): compressed
        # 30% faster at 512² with 5.5 GiB / 6 GiB (disk-bound), 1-3% slower at 1024² with
        # RAM (at 8 GiB the two are equal).
        small, large = self.plan(512, 5.5, 6), self.plan(1024, 5.5, 12)
        self.assertEqual(small["profile"], {"dit": "lossless", "text": "bf16", "decode": "exact"})
        self.assertEqual(large["profile"]["dit"], "bf16")
        for result in (small, large):
            self.assertTrue(result["exact"])
            self.assertEqual({a["dit"] for a in result["alternatives"]}, {"bf16", "lossless"})
            self.assertEqual({a["decode"] for a in result["alternatives"]}, {"exact"})  # the exact mode
        times = {a["dit"]: a["total"] for a in small["alternatives"]}
        self.assertLess(times["lossless"], 0.8 * times["bf16"])
        # Without a compressed copy the plan is the bf16 one, as before.
        alone = budget.plan(self.bf16, self.vast, 512, 512, 5.5, 6)
        self.assertEqual([a["dit"] for a in alone["alternatives"]], ["bf16"])
        self.assertEqual(alone["seconds"]["total"], times["bf16"])

    def test_measured_changes_are_predicted(self):
        # Mean totals after the first image on the VAST, bf16 then compressed (the same
        # runs): the predicted change within 5 points of the measured one.
        measured = {(512, 5.5, 6): (13.77, 9.33), (512, 5.5, 4): (18.32, 12.91), (512, 4.5, 8): (11.14, 8.85),
                    (512, 5.5, 12): (8.71, 7.95), (1024, 5.5, 8): (24.51, 24.47), (1024, 4.0, 6): (24.39, 25.10),
                    (1024, 5.5, 12): (23.92, 24.20)}
        for (size, vram, ram), (bf16, lossless) in measured.items():
            a = budget.plan(self.bf16, self.vast, size, size, vram, ram)["seconds"]["total"]
            b = budget.plan(self.lossless, self.vast, size, size, vram, ram)["seconds"]["total"]
            self.assertAlmostEqual(b / a - 1, lossless / bf16 - 1, delta=0.05, msg=(size, vram, ram))

    def test_the_decode_is_paid_at_every_load(self):
        # A GPU that decodes slowly (1 GB/s: 0.36 s a block): the bf16 weights win.
        slow = budget.Machine(**{**vars(self.vast), "decode_Bps": 1e9})
        self.assertEqual(self.plan(512, 5.5, 6, machine=slow)["profile"]["dit"], "bf16")
        units = [("cache", 240e6, 0.05, False, 0.004)] * 20
        free = budget.simulate([u[:4] for u in units], 3, self.vast)[-1]
        paid = budget.simulate(units, 3, self.vast)[-1]
        self.assertGreater(paid, free)
        # Compute-bound (copies far shorter than the blocks): the decodes beside the
        # blocks delay them by machine.decode_contention of their time.
        busy = [("cache", 10e6, 0.2, False, 0.004)] * 20
        delay = budget.simulate(busy, 3, self.vast)[-1] - budget.simulate([u[:4] for u in busy], 3, self.vast)[-1]
        bound = 19 * 0.004 * self.vast.decode_contention  # every decode after the first beside a block
        self.assertGreater(delay, 0.6 * bound)
        self.assertLessEqual(delay, bound + 1e-9)
        # Resident blocks are decoded once, when they are loaded.
        item = self.lossless.dit[0]
        self.assertAlmostEqual(budget._sequential_loads([item], {item.name}, self.vast),
                               item.host_bytes / self.vast.h2d_Bps + self.vast.lossless_seconds(item))

    def test_the_longer_slots_are_charged(self):
        extra = max(u.slot for u in self.lossless.dit + self.lossless.refiners) - max(
            u.device_bytes for u in self.lossless.dit + self.lossless.refiners)
        self.assertGreater(extra, 50 * 2**20)
        for slots in (1, 2, 3):
            a = budget.evaluate(self.bf16, self.vast, 1024, 1024, 5.5, 0, 0, slots=slots)["layout"]
            b = budget.evaluate(self.lossless, self.vast, 1024, 1024, 5.5, 0, 0, slots=slots)["layout"]
            self.assertEqual(a["slots"], b["slots"])
            self.assertAlmostEqual(a["available_MiB"] - b["available_MiB"], slots * extra / 2**20, delta=1)
        least = (budget.minimum_vram_gib(self.lossless, self.vast, 1024, 1024)
                 - budget.minimum_vram_gib(self.bf16, self.vast, 1024, 1024))
        self.assertAlmostEqual(least, extra / 2**30, places=6)

    def test_other_weights_cost_a_rebuild(self):
        # Other weights: a rebuild, and the RAM cache starts empty. On the VAST at 512²,
        # 5.5 / 6, compressed is faster by 4 s, less than that.
        self.assertEqual(self.plan(512, 5.5, 6)["profile"]["dit"], "lossless")
        self.assertEqual(self.plan(512, 5.5, 6, loaded=BF16)["profile"]["dit"], "bf16")
        self.assertEqual(self.plan(512, 5.5, 6, loaded=LOSSLESS)["profile"]["dit"], "lossless")
        # On the laptop it saves 10 s: worth the switch, whose rebuild is counted.
        switched = self.plan(512, 5.5, 6, machine=self.laptop, loaded=BF16)
        self.assertEqual(switched["profile"]["dit"], "lossless")
        self.assertEqual(switched["seconds"]["rebuild"], self.laptop.rebuild_s)
        self.assertNotIn("rebuild", self.plan(512, 5.5, 6, machine=self.laptop, loaded=LOSSLESS)["seconds"])

    def test_groups_choose_jointly(self):
        # A group of 512² images is compute-bound on the VAST: the compressed weights
        # save the reads but the decodes slow the blocks, so a group of 8 keeps bf16 (of 4,
        # the two are equal).
        self.assertEqual(self.plan(512, 5.5, 6)["profile"]["dit"], "lossless")
        self.assertEqual(self.plan(512, 5.5, 6, images=8)["bound"], "compute")
        self.assertEqual(self.plan(512, 5.5, 6, images=8)["profile"]["dit"], "bf16")
        # On the laptop (slower disk and PCIe) the compressed weights still win there.
        self.assertEqual(self.plan(512, 5.5, 6, machine=self.laptop, images=4)["profile"]["dit"], "lossless")
        # The groups after the first find the first one's weights: no second rebuild.
        chosen = budget.plan_group(self.bf16, self.laptop, 512, 512, 5.5, 6, 3, max_group=1, lossless=self.lossless,
                                   loaded=BF16)
        self.assertEqual([p["profile"]["dit"] for p in chosen["plans"]], ["lossless"] * len(chosen["plans"]))
        self.assertEqual(chosen["plans"][0]["seconds"].get("rebuild"), self.laptop.rebuild_s)
        for later in chosen["plans"][1:]:
            self.assertNotIn("rebuild", later["seconds"])

    def test_performance_mode_with_both(self):
        fp8 = synthetic.inventory()  # no FP8 conversion: only bf16, compressed and tiles
        result = self.plan(512, 5.5, 6, mode="performance", fp8=fp8)
        self.assertEqual(result["profile"]["dit"], "lossless")
        self.assertTrue(result["exact"])
        self.assertEqual(budget.profile_code(result["profile"]), "c")
        self.assertTrue(budget.is_exact({"dit": "lossless", "text": "lossless", "decode": "exact"}))
        self.assertFalse(budget.is_exact({"dit": "lossless", "text": "fp8", "decode": "exact"}))


class EngineWeights(unittest.TestCase):
    def engine(self):
        engine = Engine.__new__(Engine)
        engine.runtime = None
        engine.loaded = None
        engine.snapshot = Path("snap")
        engine.fp8_dir, engine.lossless_dir = Path("snap-fp8"), Path("snap-lossless")
        engine.prompt_cache, engine.io = (0, None), "direct"
        engine.machine = synthetic.laptop()
        engine.cached_now, engine.encoded = set(), {}
        return engine

    def test_the_engine_loads_the_planned_weights(self):
        engine = self.engine()
        plan = {"profile": {"dit": "lossless", "text": "bf16", "decode": "exact"},
                "runtime": {"ram_cache_gib": 1.0, "dit_cache_blocks": 2, "slots": 3}}
        with mock.patch("zimage_consumer.runtime.ConsumerRuntime") as runtime:
            engine._runtime_for(plan, Request("a cat", 512, 512, 42, 5.5, 6.0, "exact"))
        options = runtime.call_args.kwargs
        self.assertEqual(options["transformer_dir"], Path("snap-lossless") / "transformer")
        self.assertIsNone(options["text_encoder_dir"])
        self.assertEqual(engine.loaded, {"dit": "lossless", "text": "bf16"})

    def test_switching_between_exact_weights_is_planned_not_forced(self):
        engine = self.engine()
        engine.runtime = mock.Mock()
        exact = Request("a cat", 512, 512, 42, 5.5, 6.0, "exact")
        engine.loaded = LOSSLESS
        self.assertFalse(engine._fresh(exact))  # the planner prices a switch itself
        engine.loaded = {"dit": "fp8", "text": "bf16"}
        self.assertTrue(engine._fresh(exact))  # FP8 weights are never kept in the exact mode
        engine.loaded = {"dit": "convrot", "text": "bf16"}
        self.assertTrue(engine._fresh(exact))  # nor ConvRot's


if __name__ == "__main__":
    unittest.main()
