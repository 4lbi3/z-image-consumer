"""RAM the process holds when an image starts (docs/performance.md#host-ram-what-the-figures-measure): what earlier
work left and the process has not given back is released before the image, and what
is still held beyond the plan's figures is counted in the plan, so that an image
cannot start over its budget because of the one before it (0.2.0: an SSIM run in the
same process left ~0.9 GiB, and the next image's RSS peak was 8.56 GiB at 5.5 / 8)."""

from collections import OrderedDict
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

from zimage_consumer import budget
from zimage_consumer import engine as engine_module
from zimage_consumer.engine import Engine, Request

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synthetic  # noqa: E402

GiB, MiB = 2**30, 2**20


def make_engine(cache_bytes=None, prompts=0):
    engine = Engine.__new__(Engine)
    engine.machine, engine.inventory, engine.fp8 = synthetic.laptop(), synthetic.inventory(), None
    engine.prompt_cache, engine.io = (16, None), "direct"
    engine.runtime = None if cache_bytes is None else SimpleNamespace(engine=SimpleNamespace(cache_bytes=cache_bytes))
    engine.loaded = None
    engine.cached_now, engine.encoded = set(), OrderedDict((f"p{i}", True) for i in range(prompts))
    engine.lock, engine.busy, engine.device_view = threading.Lock(), False, None
    engine.vram_free_gib = lambda: 6.0
    engine.caption_tokens = lambda prompt: 128
    return engine


def rss_at(gib):
    return mock.patch.object(engine_module, "_rss_gib", lambda: gib)


class Held(unittest.TestCase):
    def test_what_the_plan_does_not_count(self):
        engine = make_engine(cache_bytes=5 * GiB, prompts=10)
        base = engine.machine.base_rss / GiB
        prompts = 10 * budget.PROMPT_CACHE_BYTES / GiB
        with rss_at(base + 5 + prompts + 1.0):
            self.assertAlmostEqual(engine.held_extra() / GiB, 1.0, places=3)

    def test_noise_is_not_counted(self):
        engine = make_engine(cache_bytes=5 * GiB)
        base = engine.machine.base_rss / GiB
        with rss_at(base + 5 + 0.1):
            self.assertEqual(engine.held_extra(), 0)
        with rss_at(base + 4.0):  # less than counted: Windows trimmed the working set
            self.assertEqual(engine.held_extra(), 0)

    def test_without_a_runtime_all_above_the_base_counts(self):
        # At start and after drop_runtime there is no cache and no prompt in RAM: the RSS
        # beyond base_rss is held (0.2.0's Codex review: this returned 0 at 20 GiB).
        engine = make_engine(prompts=10)  # names left in encoded count nothing without a runtime
        base = engine.machine.base_rss / GiB
        with rss_at(20.0):
            self.assertAlmostEqual(engine.held_extra() / GiB, 20.0 - base, places=3)
        with rss_at(base + 0.1):
            self.assertEqual(engine.held_extra(), 0)
        with rss_at(base - 1.0):  # a process that has not built its runtime yet holds less
            self.assertEqual(engine.held_extra(), 0)


class Counted(unittest.TestCase):
    def plan(self, held, ram=8.0, vram=5.5):
        engine = make_engine()
        with mock.patch.object(engine, "held_extra", return_value=held):
            return engine.plan(Request("a cat", 1024, 1024, 7, vram, ram))

    def test_the_plan_leaves_room_for_it(self):
        free, held = self.plan(0), self.plan(GiB)
        self.assertEqual(free["memory"]["held_MiB"], 0)
        self.assertEqual(held["memory"]["held_MiB"], 1024)
        for plan in (free, held):  # both within the budget, the margin included
            self.assertLessEqual(plan["memory"]["ram_peak_MiB"] * MiB + budget.RAM_MARGIN, 8 * GiB)
        # The held GiB is in the peak: the RAM cache gave it up.
        self.assertLess(held["layout"]["ram_cache_MiB"], free["layout"]["ram_cache_MiB"] - 900)

    def test_too_much_held_is_refused(self):
        with self.assertRaises(budget.Infeasible):
            self.plan(6 * GiB)


class Released(unittest.TestCase):
    def check(self, call, plan_name):
        engine = make_engine()
        events = []

        def plan(*args, **kwargs):
            events.append("plan")
            raise RuntimeError("stop here")

        setattr(engine, plan_name, plan)
        with mock.patch.object(engine_module, "release_host_memory", lambda: events.append("release")):
            with self.assertRaises(RuntimeError):
                call(engine)
        self.assertEqual(events, ["release", "plan"])

    def test_before_an_image(self):
        self.check(lambda e: e._generate(Request("a cat", 512, 512, 7, 5.5, 8.0), lambda event: None, None), "plan")

    def test_before_a_group(self):
        requests = [Request(p, 512, 512, 7, 5.5, 8.0) for p in ("a cat", "a dog")]
        self.check(lambda e: e._generate_group(requests, lambda event: None, None), "plan_group")

    def test_it_runs_here(self):
        engine_module.release_host_memory()


class CacheRuntime:
    """A runtime's RAM cache: its size, and what configure_cache was told."""

    def __init__(self, events, held):
        self.events, self.ram_cache_bytes = events, held

    def close(self):
        self.events.append("close")

    def configure_cache(self, ram_cache_bytes, dit_cache_blocks):
        self.events.append(("cache", ram_cache_bytes))
        self.ram_cache_bytes = ram_cache_bytes

    def cached_units(self):
        return {"block-0"}


class ShrunkFirst(unittest.TestCase):
    """The plan keeps a smaller cache than the runtime holds: it is given back before the
    image's measure starts, so the image does not start over its plan."""

    PLAN = {"profile": {"dit": "convrot", "text": "bf16", "decode": "exact"},
            "runtime": {"ram_cache_gib": 4.0, "dit_cache_blocks": 2}}

    def engine(self, held, loaded=None):
        engine = make_engine()
        self.events = []
        engine.runtime = CacheRuntime(self.events, held)
        engine.loaded = loaded or {"dit": "convrot", "text": "bf16"}
        return engine

    def test_given_back_before_the_measure(self):
        engine = self.engine(5 * GiB)
        engine.plan = lambda request: self.PLAN

        def start():
            self.events.append("measure")
            raise RuntimeError("stop here")

        engine._start_measure = start
        with mock.patch.object(engine_module, "release_host_memory", lambda: None):
            with self.assertRaises(RuntimeError):
                engine._generate(Request("a cat", 512, 512, 7, 5.5, 8.0), lambda event: None, None)
        self.assertEqual(self.events, [("cache", 4 * GiB), "measure"])
        self.assertEqual(engine.cached_now, {"block-0"})

    def test_a_larger_cache_waits_for_the_image(self):
        engine = self.engine(3 * GiB)
        engine._shrink_cache(self.PLAN)
        self.assertEqual(self.events, [])

    def test_other_weights_close_the_runtime_before_the_measure(self):
        # 0.2.0's Codex review: on a switch of weights the outgoing cache stayed resident
        # into the next image's measure (9.84 GiB at the start of an 8 GiB image).
        engine = self.engine(5 * GiB, loaded={"dit": "bf16", "text": "bf16"})
        engine.plan = lambda request: self.PLAN

        def start():
            self.events.append("measure")
            raise RuntimeError("stop here")

        engine._start_measure = start
        with mock.patch.object(engine_module, "release_host_memory", lambda: self.events.append("release")):
            with self.assertRaises(RuntimeError):
                engine._generate(Request("a cat", 512, 512, 7, 5.5, 8.0), lambda event: None, None)
        self.assertEqual(self.events, ["release", "close", "release", "measure"])
        self.assertIsNone(engine.runtime)
        self.assertIsNone(engine.loaded)
        self.assertEqual(engine.cached_now, set())

    def test_a_group_closes_it_too(self):
        engine = self.engine(5 * GiB, loaded={"dit": "bf16", "text": "bf16"})
        engine.plan_group = lambda requests: self.PLAN

        def start():
            self.events.append("measure")
            raise RuntimeError("stop here")

        engine._start_measure = start
        requests = [Request(p, 512, 512, 7, 5.5, 8.0) for p in ("a cat", "a dog")]
        with mock.patch.object(engine_module, "release_host_memory", lambda: None):
            with self.assertRaises(RuntimeError):
                engine._generate_group(requests, lambda event: None, None)
        self.assertEqual(self.events, ["close", "measure"])


if __name__ == "__main__":
    unittest.main()
