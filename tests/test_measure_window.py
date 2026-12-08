"""External review 0.2.0, note on the measurement window: an image's memory peaks are
measured from before its runtime is built (``Engine._runtime_for``), for one image and
for a group, so that a cold request's whole peak is seen; and the report names the GPU
metric (the PyTorch allocator's reserved peak)."""

from collections import OrderedDict
from pathlib import Path
import sys
import threading
import unittest
from unittest import mock

import torch

from zimage_consumer import engine as engine_module
from zimage_consumer.engine import Engine, Request

sys.path.insert(0, str(Path(__file__).resolve().parent))  # run as tests.test_measure_window too
import synthetic  # noqa: E402
from test_group import FakePipe, FakeRuntime  # noqa: E402


class Window(unittest.TestCase):
    def setUp(self):
        self.events = []
        events = self.events
        engine = Engine.__new__(Engine)
        engine.machine, engine.inventory, engine.fp8 = synthetic.laptop(), synthetic.inventory(), None
        engine.prompt_cache, engine.io = (16, None), "direct"
        engine.runtime = engine.loaded = None
        engine.cached_now, engine.encoded = set(), OrderedDict()
        engine.lock, engine.busy, engine.device_view = threading.Lock(), False, None
        engine.vram_free_gib = lambda: 6.0
        engine.caption_tokens = lambda prompt: 128
        fake = FakeRuntime()
        fake.pipeline = FakePipe(fake.calls)
        fake.pipeline.text_encoder, fake.pipeline.transformer = fake.text_encoder, fake.transformer

        def runtime_for(plan, request):
            events.append("runtime built")
            engine.runtime, engine.loaded = fake, dict(engine_module.BF16)
            return 0.0

        engine._runtime_for = runtime_for
        self.engine = engine

        class Sampler(engine_module.PeakRss):
            def __init__(self, *args, **kwargs):
                events.append("rss sampler started")
                super().__init__(*args, **kwargs)

        for patch in (mock.patch.object(engine_module, "generator", lambda seed: torch.Generator().manual_seed(seed)),
                      mock.patch.object(engine_module, "PeakRss", Sampler),
                      mock.patch.object(torch.cuda, "synchronize", lambda *a, **k: None),
                      mock.patch.object(torch.cuda, "reset_peak_memory_stats",
                                        lambda *a, **k: events.append("cuda peak reset")),
                      mock.patch.object(torch.cuda, "max_memory_allocated", lambda *a, **k: 0),
                      mock.patch.object(torch.cuda, "max_memory_reserved", lambda *a, **k: 3 * 2**30)):
            patch.start()
            self.addCleanup(patch.stop)

    def check(self, results):
        built = self.events.index("runtime built")
        self.assertLess(self.events.index("cuda peak reset"), built)
        self.assertLess(self.events.index("rss sampler started"), built)
        for result in results:
            memory = result.memory
            self.assertEqual(memory["gpu_peak_metric"], "torch.cuda.max_memory_reserved")
            self.assertEqual(memory["gpu_peak_GiB"], 3.0)
            self.assertEqual(memory["measured_from"], "before the runtime")
            # docs/performance.md#host-ram-what-the-figures-measure: what the RSS peak is, what the process held at
            # the start of the window, and the private memory beside it.
            self.assertEqual(memory["rss_metric"], engine_module.RSS_METRIC)
            self.assertLessEqual(memory["process_rss_start_GiB"], memory["process_rss_peak_GiB"])
            self.assertGreater(memory["process_private_peak_GiB"], 0)

    def test_one_image(self):
        self.check([self.engine.generate(Request("a cat", 512, 512, 7, 5.5, 8.0))])

    def test_a_group(self):
        requests = [Request(prompt, 512, 512, 7, 5.5, 8.0) for prompt in ("a cat", "a dog")]
        self.check(self.engine.generate_group(requests))

    def test_a_failed_build_stops_the_sampler(self):
        def failing(plan, request):
            raise RuntimeError("could not build the runtime (injected)")

        self.engine._runtime_for = failing
        before = sum(t.name == "rss" and t.is_alive() for t in threading.enumerate())
        with self.assertRaises(RuntimeError):
            self.engine.generate(Request("a cat", 512, 512, 7, 5.5, 8.0))
        self.assertEqual(sum(t.name == "rss" and t.is_alive() for t in threading.enumerate()), before)


if __name__ == "__main__":
    unittest.main()


class Measures(unittest.TestCase):
    """docs/performance.md#host-ram-what-the-figures-measure: the RSS peak and the private peak, per system."""

    def test_the_private_part(self):
        from types import SimpleNamespace as NS
        windows = NS(rss=8 << 30, private=7 << 30)  # psutil on Windows: working set, commit
        linux = NS(rss=8 << 30, shared=3 << 30)
        other = NS(rss=8 << 30)
        self.assertEqual(engine_module._private_bytes(windows), 7 << 30)
        self.assertEqual(engine_module._private_bytes(linux), 5 << 30)
        self.assertEqual(engine_module._private_bytes(other), 8 << 30)

    def test_the_sampler_keeps_the_start_and_the_private_peak(self):
        import time
        sampler = engine_module.PeakRss(interval=0.01)
        start, private = sampler.start, sampler.private_peak
        transient = bytearray(256 << 20)
        for offset in range(0, len(transient), 4096):
            transient[offset] = 1
        time.sleep(0.2)
        del transient
        sampler.stop()
        self.assertEqual(sampler.start, start)  # the first sample, not moved by the peak
        self.assertGreater(sampler.peak - start, 200 << 20)
        self.assertGreater(sampler.private_peak - private, 200 << 20)

    def test_the_report(self):
        from types import SimpleNamespace as NS
        GiB = 2**30
        rss = NS(start=5 * GiB, peak=8 * GiB, private_peak=7 * GiB)
        with mock.patch.object(torch.cuda, "max_memory_reserved", lambda *a, **k: 3 * GiB),                 mock.patch.object(torch.cuda, "max_memory_allocated", lambda *a, **k: 2 * GiB):
            memory = engine_module._memory_report({"ram_cache_MiB": 1024}, rss)
            peaks = engine_module._peaks(rss)
        self.assertEqual((memory["process_rss_start_GiB"], memory["process_rss_peak_GiB"],
                          memory["process_private_peak_GiB"]), (5.0, 8.0, 7.0))
        self.assertEqual((peaks["process_rss_peak_GiB"], peaks["process_private_peak_GiB"]), (8.0, 7.0))

    def test_the_metric_is_named(self):
        self.assertEqual(engine_module.RSS_METRIC, "working set" if engine_module.os.name == "nt" else "rss")
