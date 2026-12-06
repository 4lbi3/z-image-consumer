"""One VRAM contract: the planner and the runtime give PyTorch's allocator the same cap,
and neither accepts a budget the GPU cannot give."""

from pathlib import Path
import sys
import unittest
from unittest import mock

import torch

from zimage_consumer import budget
from zimage_consumer.engine import Engine, Request
from zimage_consumer.runtime import ConsumerRuntime

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synthetic  # noqa: E402

GiB = 2**30
MiB = 2**20


def shared_gpu(own_context=1 * GiB, others=1 * GiB, total=6 * GiB, reserved=0):
    """CUDA counters of a 6 GiB card where another program holds ``others``."""
    free = total - own_context - others - reserved
    return [mock.patch.object(torch.cuda, "mem_get_info", return_value=(free, total)),
            mock.patch.object(torch.cuda, "memory_reserved", return_value=reserved)]


def bare_runtime(machine, total, measured_outside):
    """``ConsumerRuntime.set_vram_budget`` as __init__ prepares it, without weights or a GPU."""
    runtime = ConsumerRuntime.__new__(ConsumerRuntime)
    runtime.options = {"overhead_margin_mib": budget.OVERHEAD_MARGIN_MIB}
    runtime.device_total = total
    runtime.outside_bytes = measured_outside
    runtime.context_bytes = machine.context_bytes  # what Engine and capture.py --machine pass
    runtime.cap_allocator = False
    return runtime


class SharedGpu(unittest.TestCase):
    def setUp(self):
        self.machine = budget.Machine(device_total=6 * GiB, context_bytes=1 * GiB)
        self.engine = Engine.__new__(Engine)
        self.engine.machine = self.machine
        self.engine.runtime = None
        for patch in shared_gpu():
            patch.start()
            self.addCleanup(patch.stop)

    def test_default_budget_counts_other_programs_once(self):
        self.assertEqual(self.engine.defaults()["vram_gib"], 4.8)  # 6 - 1 (other program) - 0.2
        self.assertEqual(self.engine.vram_free_gib(), 5.0)

    def test_runtime_cap_is_the_planned_cap(self):
        vram = self.engine.defaults()["vram_gib"]
        planned = budget.allocator_cap(vram, self.machine.context_bytes)
        self.assertEqual(planned // MiB, int(3.425 * 1024))  # the review's planner figure
        runtime = bare_runtime(self.machine, 6 * GiB, measured_outside=2 * GiB)
        runtime.set_vram_budget(vram)
        self.assertEqual(runtime.allocator_cap, planned)  # before the fix: 1 GiB less (2.425 GiB)

    def test_budget_beyond_what_is_free_now_is_refused_before_planning(self):
        request = Request("a cat", 1024, 1024, 42, 5.5, 9.0, "exact")
        with self.assertRaises(budget.Infeasible) as refusal:
            self.engine.plan(request)
        self.assertEqual(refusal.exception.needs, {"vram_GiB": 5.0})


class PhysicalLimits(unittest.TestCase):
    def test_runtime_refuses_more_than_the_device(self):
        machine = budget.Machine(device_total=6 * GiB, context_bytes=1 * GiB)
        runtime = bare_runtime(machine, 6 * GiB, 1 * GiB)
        with self.assertRaises(ValueError):
            runtime.set_vram_budget(6.5)
        with self.assertRaises(ValueError):
            runtime.set_vram_budget(1.2)  # nothing left beside the context and the margin

    def test_planner_refuses_more_than_the_device(self):
        inventory = synthetic.inventory()
        machine = budget.Machine(device_total=6 * GiB, context_bytes=1 * GiB)
        with self.assertRaises(budget.Infeasible):
            budget.plan(inventory, machine, 512, 512, 6.5, 12.0)

    def test_minimum_runs_the_text_encoder(self):
        """At the announced minimum, the text encoder has at least one slot (the review's 256x256 case)."""
        inventory, machine = synthetic.inventory(), synthetic.laptop()
        for width, height in ((256, 256), (1024, 1024), (2048, 2048)):
            least = budget.minimum_vram_gib(inventory, machine, width, height)
            cap = budget.allocator_cap(least, machine.context_bytes)
            unit = max(u.device_bytes for u in inventory.text)
            slots = budget.text_slots(cap, unit, budget._text_work(inventory))
            with self.subTest(size=(width, height)):
                self.assertGreaterEqual(slots, 1)
                # with three slots, as the runtime used to take, it would not fit at 256x256
                if (width, height) == (256, 256):
                    self.assertLess(cap - budget.TEXT_RESERVE, 3 * unit + 64 * MiB)


if __name__ == "__main__":
    unittest.main()


class WindowsDeviceView(unittest.TestCase):
    """On Windows CUDA does not see other programs: the driver's count is used."""

    def view(self, readings, reserved=0, before_uuid="GPU-x"):
        from zimage_consumer import engine as engine_module
        if callable(readings):
            used = readings
        else:
            readings = iter(readings)
            used = lambda uuid: next(readings)  # noqa: E731
        patches = [mock.patch.object(engine_module, "device_used_bytes", used),
                   mock.patch.object(engine_module, "_uuid_before_cuda", lambda: before_uuid),
                   mock.patch("zimage_consumer.provenance.gpu_uuid", lambda: "GPU-x"),
                   mock.patch.object(torch.cuda, "init", lambda: None),
                   mock.patch.object(torch.cuda, "mem_get_info", return_value=(5 * GiB, 6 * GiB)),
                   mock.patch.object(torch.cuda, "memory_reserved", return_value=reserved)]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        return engine_module.DeviceView(windows=True)

    def test_other_program_is_seen(self):
        # 1121 MiB in use before this process, 97 MiB of context after, then the same.
        view = self.view([1121 * MiB, 1218 * MiB, 1218 * MiB])
        self.assertEqual(view.base, 97 * MiB)
        self.assertEqual(view.others_bytes(), 1121 * MiB)

    def test_another_gpu_read_first_is_not_taken_as_this_process(self):
        # Two GPUs; the one read before the context (GPU-y, idle) is not the one CUDA opened
        # (GPU-x: 2 GiB held by another program, then 97 MiB of context).
        counts = {"GPU-y": 0, "GPU-x": 2 * GiB + 97 * MiB}
        view = self.view(lambda uuid: counts[uuid], before_uuid="GPU-y")
        self.assertEqual(view.base, 0)
        self.assertGreaterEqual(view.others_bytes(), 2 * GiB)  # never fewer than the others hold

    def test_own_allocations_are_not_others(self):
        view = self.view([0, 97 * MiB, 97 * MiB + 2 * GiB], reserved=0)
        with mock.patch.object(torch.cuda, "memory_reserved", return_value=2 * GiB):
            self.assertEqual(view.others_bytes(), 0)

    def test_engine_defaults_leave_room_on_windows(self):
        view = self.view([1121 * MiB, 1218 * MiB, 1218 * MiB, 1218 * MiB, 1218 * MiB])
        engine = Engine.__new__(Engine)
        engine.machine = budget.Machine(device_total=6 * GiB, context_bytes=1013 * MiB)
        engine.runtime = None
        engine.device_view = view
        # CUDA's own count on Windows: 1013 MiB in use whatever the others hold.
        with mock.patch.object(torch.cuda, "mem_get_info", return_value=(6 * GiB - 1013 * MiB, 6 * GiB)):
            self.assertLessEqual(engine.defaults()["vram_gib"], 4.8)
            self.assertLessEqual(engine.vram_free_gib(), 4.91)
