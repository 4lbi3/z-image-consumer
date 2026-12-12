"""External review 0.2.0, item 2: a transformer phase whose start fails (a read error on
the base block, or an error once its loader runs) or whose loader fails on a resident
block leaves no loader thread and no GPU slot behind, and the next image of the process
starts normally."""

import threading
import unittest
from unittest import mock

import torch

from zimage_consumer import runtime as runtime_module
from zimage_consumer import streaming
from zimage_consumer.runtime import ConsumerRuntime


class FakeSlot:
    live = 0

    def __init__(self, nbytes):
        FakeSlot.live += 1
        self.buffer = torch.zeros(1, dtype=torch.uint8)
        self.free_event = None


class FakeUnit:
    """A transformer block with compressed weights (``decodes``), sizes in bytes."""

    def __init__(self, name):
        self.name = name
        self.device_bytes = self.host_bytes = self.weight_bytes = 16
        self.slot_bytes = 32
        self.packed_bytes = 8
        self.work_bytes = self.dequant_temp_bytes = 0
        self.decodes = [object()]
        self.quantized = False
        self.bound = False

    def bind(self, buffer, work=None):
        self.bound = True

    def unbind(self):
        self.bound = False


class FakeEngine:
    """``Engine.load_resident`` without CUDA; fails on the unit named ``fail``."""

    def __init__(self, fail=None):
        self.fail = fail
        self.lock = threading.Lock()

    def fetch(self, unit):
        raise OSError(5, f"read error on {unit.name} (injected)")

    def load_resident(self, unit, work=None, bind=True):
        if unit.name == self.fail:
            raise OSError(5, f"read error on {unit.name} (injected)")
        if bind:
            unit.bind(None, work)
        return torch.zeros(1, dtype=torch.uint8)


def loader_threads():
    return sum(t.name == "weight-loader" and t.is_alive() for t in threading.enumerate())


class FailedTransformerStart(unittest.TestCase):
    def setUp(self):
        self.phases = []
        phases = self.phases

        class Recorded(streaming.StreamPhase):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                phases.append(self)

        FakeSlot.live = 0
        for patch in (mock.patch.object(streaming, "Slot", FakeSlot),
                      mock.patch.object(runtime_module, "StreamPhase", Recorded),
                      mock.patch.object(runtime_module, "_work_buffer", lambda units: None),
                      mock.patch.object(runtime_module.budget, "transformer_layout",
                                        lambda *a, **k: {"slots": 2, "resident": 3}),
                      mock.patch.object(torch.cuda, "Event", mock.Mock),
                      mock.patch.object(torch.cuda, "synchronize", lambda *a, **k: None),
                      mock.patch.object(torch.cuda, "empty_cache", lambda *a, **k: None)):
            patch.start()
            self.addCleanup(patch.stop)

    def runtime(self, fail):
        runtime = ConsumerRuntime.__new__(ConsumerRuntime)
        runtime.engine = FakeEngine(fail)
        runtime.dit = runtime.text = None
        runtime.group = runtime.step_cache = runtime.compiled = runtime.resident_override = None
        runtime.refiners = []
        runtime.plans = []
        runtime.block_seconds = {}
        runtime.release_memory = False
        runtime.cache_policy = "planned"
        runtime.dit_cache_need = 0
        runtime.allocator_cap = 1 << 30
        runtime.dit_slots = 2
        runtime.reserve = (0, 0)
        runtime.dit_base = FakeUnit("dit.base")
        runtime.dit_step_units = [FakeUnit(f"dit.layers.{i}") for i in range(6)]
        runtime.refiner_units = [FakeUnit("dit.context_refiner.0")]
        return runtime

    def begin(self, runtime):
        x = [torch.zeros(16, 1, 64, 64)]
        runtime._begin_transformer(x, [[0] * 20])

    def check_nothing_left(self, runtime, before):
        for phase in self.phases:
            phase.thread.join(timeout=5)
            self.assertEqual((phase.slots, phase.residents), ([], {}), "the failed phase still holds its GPU buffers")
        self.assertEqual(loader_threads(), before, "a weight-loader thread outlived the failed start")
        self.assertIsNone(runtime.dit)
        self.assertFalse(runtime.dit_base.bound)
        self.assertFalse(any(u.bound for u in runtime.dit_step_units))
        # What the engine does after a failed image: drop the runtime (nothing left to stop).
        runtime.stop_loaders()
        # The next image of the same process.
        runtime.engine = FakeEngine()
        self.begin(runtime)
        self.assertEqual(loader_threads(), before + 1)
        self.assertTrue(runtime.dit_base.bound)
        runtime.abort()
        self.phases[-1].thread.join(timeout=5)
        self.assertEqual(loader_threads(), before)
        self.assertIsNone(runtime.dit)

    def test_an_error_on_the_base_block(self):
        before, runtime = loader_threads(), self.runtime("dit.base")
        with self.assertRaises(OSError):
            self.begin(runtime)
        self.check_nothing_left(runtime, before)

    def test_an_error_after_the_loader_started(self):
        before, runtime = loader_threads(), self.runtime(None)
        with mock.patch.object(torch.cuda, "Event", mock.Mock(side_effect=OSError(5, "injected"))):
            with self.assertRaises(OSError):
                self.begin(runtime)
        self.assertEqual(len(self.phases), 1)
        self.check_nothing_left(runtime, before)

    def test_an_error_on_a_resident_block(self):
        before, runtime = loader_threads(), self.runtime(None)
        self.begin(runtime)
        stream, resident = runtime.dit["stream"], next(iter(runtime.dit["resident"]))
        stream.extend([resident])
        with self.assertRaises(RuntimeError):
            stream.arrive(resident)  # what its block's hook calls
        runtime.abort()
        self.check_nothing_left(runtime, before)


if __name__ == "__main__":
    unittest.main()
