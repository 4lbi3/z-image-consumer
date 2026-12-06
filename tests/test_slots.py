"""The transformer's streaming slots: the planner chooses how many, within the budget,
and the runtime uses what it chose."""

from pathlib import Path
import sys
import unittest
from unittest import mock

from zimage_consumer import budget
from zimage_consumer.engine import Engine, Request
from zimage_consumer.runtime import ConsumerRuntime

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synthetic  # noqa: E402

GiB = 2**30
MiB = 2**20
SIZES = (512, 1024, 1536, 2048)
VRAMS = (2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 5.8)
RAMS = (4, 6, 8, 12, 16)


def plans(inventory, machine, **options):
    for size in SIZES:
        for vram in VRAMS:
            for ram in RAMS:
                try:
                    yield size, vram, ram, budget.plan(inventory, machine, size, size, vram, ram, **options)
                except budget.Infeasible:
                    continue


class PlannerSlots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inventory, cls.machine = synthetic.inventory(), synthetic.laptop()
        cls.plans = list(plans(cls.inventory, cls.machine))

    def test_plan_never_exceeds_the_budget(self):
        """Slots, resident blocks, the base, the work buffer and the activation reserve fit
        the allocator cap; the RAM peak fits the RAM budget; for every count chosen."""
        blocks = self.inventory.dit + self.inventory.refiners
        unit = max(u.device_bytes for u in blocks)
        work = max(u.work_bytes for u in blocks) + max(u.dequant_bytes for u in blocks)
        chosen = set()
        for size, vram, ram, result in self.plans:
            layout = result["layout"]
            cap = budget.allocator_cap(vram, self.machine.context_bytes)
            weights = self.inventory.base.device_bytes + (layout["slots"] + layout["resident_blocks"]) * unit + work
            with self.subTest(size=size, vram=vram, ram=ram):
                self.assertIn(layout["slots"], (1, 2, 3))
                self.assertEqual(result["runtime"]["slots"], layout["slots"])
                if layout["available_MiB"] >= 0:  # the runtime's reserve for the activations fits
                    self.assertLessEqual(weights + budget.activation_reserve(layout["tokens"]), cap)
                else:  # near the minimum: one slot, nothing resident, the measured activations fit
                    self.assertEqual((layout["slots"], layout["resident_blocks"]), (1, 0))
                    self.assertLessEqual(weights + self.machine.activation_bytes(layout["tokens"]), cap)
                self.assertLessEqual(result["memory"]["ram_peak_MiB"] * MiB + budget.RAM_MARGIN, ram * GiB)
                self.assertLessEqual(layout["resident_blocks"], len(self.inventory.dit))
            chosen.add(layout["slots"])
        self.assertEqual(chosen, {1, 2, 3})  # the grid covers every count

    def test_fewer_slots_only_when_faster_by_the_margin(self):
        relative, absolute = budget.SLOT_MARGIN
        checked = 0
        for size, vram, ram, result in self.plans[::3]:
            forced = {}
            for count in (1, 2, 3):
                trial = budget.plan(self.inventory, self.machine, size, size, vram, ram, slots=count)
                if trial["layout"]["slots"] == count:
                    forced[count] = trial["seconds"]["total"]
            chosen = result["layout"]["slots"]
            total = result["seconds"]["total"]
            with self.subTest(size=size, vram=vram, ram=ram, chosen=chosen, forced=forced):
                self.assertAlmostEqual(total, forced[chosen], places=6)
                for count, seconds in forced.items():
                    if count > chosen:  # a larger count was given up: the smaller is faster by the margin
                        self.assertLess(total, seconds * (1 - relative) - absolute + 1e-6)
                        checked += 1
                    elif count < chosen:  # a smaller count was not faster by the margin
                        self.assertGreaterEqual(seconds, total * (1 - relative) - absolute - 1e-6)
        self.assertGreater(checked, 0)

    def test_disk_bound_takes_fewer_slots_compute_bound_keeps_three(self):
        def slots(size, vram, ram):
            return budget.plan(self.inventory, self.machine, size, size, vram, ram)["layout"]["slots"]
        self.assertLess(slots(512, 5.5, 6), 3)  # the laptop's disk is the limit
        self.assertEqual(slots(1024, 5.5, 8), 3)  # compute: the overlap matters more
        self.assertEqual(slots(1536, 5.5, 8), 3)

    def test_the_measured_best_on_the_vast(self):
        """docs/evidence/slots: 512² and 1024² on the VAST under the laptop's limits, every
        count measured. The planner takes the fastest, or one within 2% of it."""
        machine = synthetic.vast()
        for size, vram, ram, measured in ((512, 5.5, 6, (2,)), (512, 4.5, 8, (2,)), (512, 5.5, 4, (1, 2)),
                                          (1024, 5.5, 8, (3, 2)), (512, 5.5, 12, (3,))):
            with self.subTest(size=size, vram=vram, ram=ram):
                result = budget.plan(self.inventory, machine, size, size, vram, ram)
                self.assertIn(result["layout"]["slots"], measured)

    def test_forced_count_is_kept(self):
        for count in (1, 2, 3):
            result = budget.plan(self.inventory, self.machine, 1024, 1024, 5.5, 8, slots=count)
            self.assertEqual(result["layout"]["slots"], count)

    def test_a_slot_fewer_is_a_resident_block_more(self):
        three = budget.plan(self.inventory, self.machine, 1024, 1024, 5.5, 8, slots=3)["layout"]
        one = budget.plan(self.inventory, self.machine, 1024, 1024, 5.5, 8, slots=1)["layout"]
        self.assertEqual(one["resident_blocks"], three["resident_blocks"] + 2)

    def test_one_staging_buffer_frees_its_ram(self):
        two = budget.evaluate(self.inventory, self.machine, 1024, 1024, 5.5, 0, 0, staging=2)
        one = budget.evaluate(self.inventory, self.machine, 1024, 1024, 5.5, 0, 0, staging=1)
        freed = two["memory"]["ram_peak_MiB"] - one["memory"]["ram_peak_MiB"]
        self.assertAlmostEqual(freed, self.inventory.staging_unit // MiB, delta=1)


class Simulation(unittest.TestCase):
    """The prefetch depth the simulation gives each slot count."""

    def machine(self):
        return budget.Machine(disk_Bps=2e9, h2d_Bps=5e9)

    def test_one_slot_serializes_copy_and_compute(self):
        nbytes, compute = 400_000_000, 0.5  # copy 80 ms, read 200 ms, compute 500 ms
        units = [("disk", nbytes, compute)] * 6
        one = budget.simulate(units, 1, self.machine(), steps=2)
        three = budget.simulate(units, 3, self.machine(), steps=2)
        self.assertAlmostEqual(one[1] - one[0], 6 * (compute + 0.08), places=6)
        self.assertAlmostEqual(three[1] - three[0], 6 * compute, places=6)

    def test_disk_bound_does_not_need_slots(self):
        nbytes, compute = 400_000_000, 0.01  # the disk is the limit: 200 ms a unit
        units = [("disk", nbytes, compute)] * 6
        for slots in (1, 2, 3):
            ends = budget.simulate(units, slots, self.machine(), steps=3)
            self.assertAlmostEqual(ends[2] - ends[1], 6 * 0.2, places=6)

    def test_a_sync_stops_the_loader_after_its_slots(self):
        """While the Python thread waits for the GPU, the loader fills the free slots and
        stops: with one slot it reads one unit ahead, with three, three."""
        units = [("resident", 0, 1.0, True)] + [("disk", 400_000_000, 0.01)] * 4
        one = budget.simulate(units, 1, self.machine(), steps=3)
        three = budget.simulate(units, 3, self.machine(), steps=3)
        self.assertAlmostEqual((one[2] - one[1]) - (three[2] - three[1]), 0.4, places=6)
        unsynced = budget.simulate([units[0][:3]] + units[1:], 1, self.machine(), steps=3)
        self.assertLess(unsynced[2] - unsynced[1] + 0.3, one[2] - one[1])

    def test_the_steady_step_syncs_at_the_context_refiner(self):
        """From the second step on, the Python thread waits for the GPU after the noise
        refiners (the context refiners check their inputs); not in the first step."""
        inventory, machine = synthetic.inventory(), synthetic.laptop()
        calls = []
        original = budget.simulate

        def record(units, *args, **kwargs):
            calls.append(units)
            return original(units, *args, **kwargs)

        with mock.patch.object(budget, "simulate", record):
            budget.evaluate(inventory, machine, 512, 512, 5.5, 0, 0)
        text, first, steady = calls
        last_noise_refiner = len(inventory.refiners) - 1
        self.assertFalse(any(len(u) > 3 and u[3] for u in first))
        self.assertEqual([i for i, u in enumerate(steady) if len(u) > 3 and u[3]], [last_noise_refiner])

    def test_one_staging_buffer_serializes_read_and_copy(self):
        nbytes, compute = 400_000_000, 0.01
        units = [("disk", nbytes, compute)] * 6
        ends = budget.simulate(units, 3, self.machine(), steps=3, staging=1)
        self.assertAlmostEqual(ends[2] - ends[1], 6 * (0.2 + 0.08), places=6)


class RuntimeSlots(unittest.TestCase):
    def bare(self):
        runtime = ConsumerRuntime.__new__(ConsumerRuntime)
        runtime.slots = runtime.dit_slots = 3
        return runtime

    def test_configure_slots_is_the_transformers_only(self):
        runtime = self.bare()
        runtime.configure_slots(1)
        self.assertEqual(runtime.dit_slots, 1)
        self.assertEqual(runtime.slots, 3)  # the text encoder keeps its slots
        with self.assertRaises(ValueError):
            runtime.configure_slots(0)

    def test_engine_applies_the_planned_slots(self):
        engine = Engine.__new__(Engine)
        engine.runtime = mock.Mock()
        engine.loaded = {"dit": "bf16", "text": "bf16"}
        plan = {"profile": {"dit": "bf16", "text": "bf16", "decode": "exact"},
                "runtime": {"ram_cache_gib": 1.0, "dit_cache_blocks": 2, "slots": 1}}
        engine._runtime_for(plan, Request("a cat", 512, 512, 42, 5.5, 6.0, "exact"))
        engine.runtime.configure_slots.assert_called_once_with(1)


if __name__ == "__main__":
    unittest.main()
