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

    def test_without_a_runtime_the_planner_counts_the_rss(self):
        # At start and after drop_runtime there is no cache and no prompt in RAM: the
        # planner is given the RSS itself (0.2.0's Codex review: nothing was counted at
        # 20 GiB; external review 5: base_rss, staging included, was subtracted from it).
        engine = make_engine(prompts=10)  # names left in encoded count nothing without a runtime
        with rss_at(20.0):
            self.assertEqual(engine.held_extra(), 0)
            machine, held, options = engine._held()
        self.assertIs(machine, engine.machine)
        self.assertEqual(options, {"cold_rss": 20 * GiB})


def cold_plan(engine, rss, width=512, ram=6.0, mode="exact", count=1):
    requests = [Request(f"prompt {i}", width, width, 7, 5.5, ram, mode) for i in range(count)]
    with rss_at(rss):
        return engine.plan_group(requests)


class ColdStaging(unittest.TestCase):
    """External review 5, P1-1: ``Machine.base_rss`` includes the runtime's two pinned
    staging buffers. A process without a runtime has not allocated them yet, so the
    planner reserves them on top of its RSS now."""

    def test_the_reviewers_case_is_refused(self):
        # The laptop's profile, 5.60 GiB held before any runtime, a 6 GiB budget, 512²
        # exact: admitted before (5,876 MiB planned), and the bf16 runtime's 690 MiB of
        # staging took the process to 6.27 GiB before its cache filled.
        engine = make_engine()
        staging = engine.inventory.staging_bytes
        self.assertGreater(staging, 600 * MiB)
        with self.assertRaises(budget.Infeasible) as refused:
            cold_plan(engine, 5.60)
        self.assertGreaterEqual(refused.exception.needs["ram_GiB"] * GiB, 5.60 * GiB + staging + budget.RAM_MARGIN)

    def test_the_peak_is_at_least_the_rss_and_the_staging(self):
        engine = make_engine()
        staging = engine.inventory.staging_bytes
        for rss in (3.0, 4.5, 5.6):
            plan = cold_plan(engine, rss, ram=14.0)
            memory = plan["memory"]
            self.assertGreaterEqual(memory["ram_peak_MiB"] * MiB + MiB, rss * GiB + staging)
            self.assertAlmostEqual(memory["held_MiB"], (rss * GiB + staging - engine.machine.base_rss) / MiB,
                                   delta=1)
            self.assertLessEqual(memory["ram_peak_MiB"] * MiB + budget.RAM_MARGIN, 14 * GiB)

    def test_a_fresh_process_below_the_baseline_adds_nothing(self):
        # A process that has not built its runtime yet and holds less than base_rss less
        # the staging: base_rss alone is the plan's process, as before.
        engine = make_engine()
        cold = (engine.machine.base_rss - engine.inventory.staging_bytes) / GiB
        plan = cold_plan(engine, cold - 0.5)
        reference = budget.plan(engine.inventory, engine.machine, 512, 512, 5.5, 6.0,
                                **engine._plan_options([Request("prompt 0", 512, 512, 7, 5.5, 6.0)], True))
        self.assertEqual(plan["memory"]["held_MiB"], 0)
        self.assertEqual(plan["memory"]["ram_peak_MiB"], reference["memory"]["ram_peak_MiB"])

    def test_each_profile_reserves_its_own_staging(self):
        # The staging of the weights the plan chooses: its largest unit, its buffer count.
        inventory, machine = synthetic.inventory(), synthetic.laptop()
        rss = 5 * GiB
        for staging in (1, 2, 3):
            warm = budget.evaluate(inventory, machine, 512, 512, 5.5, 0, 0, staging=staging)
            cold = budget.evaluate(inventory, machine, 512, 512, 5.5, 0, 0, staging=staging, cold_rss=rss)
            added = cold["memory"]["ram_peak_MiB"] - warm["memory"]["ram_peak_MiB"]
            base = machine.base_rss + (staging - budget.STAGING) * inventory.staging_unit
            self.assertAlmostEqual(added, (rss + staging * inventory.staging_unit - base) / MiB, delta=1)
            self.assertAlmostEqual(cold["memory"]["held_MiB"], added, delta=1)

    def test_the_performance_profiles_reserve_it_too(self):
        bf16, convrot, machine = synthetic.inventory(), synthetic.convrot(), synthetic.laptop()
        options = {"mode": "performance", "convrot": convrot, "allowed": {"dit": {"convrot"}, "text": {"bf16"}}}
        rss = 5 * GiB
        plan = budget.plan(bf16, machine, 1024, 1024, 5.5, 14.0, cold_rss=rss, **options)
        self.assertEqual(plan["profile"]["dit"], "convrot")
        staging = budget.STAGING * bf16.mixed(convrot, bf16).staging_unit
        self.assertAlmostEqual(plan["memory"]["held_MiB"], (rss + staging - machine.base_rss) / MiB, delta=1)
        self.assertGreaterEqual(plan["memory"]["ram_peak_MiB"] * MiB + MiB, rss + staging)
        # Refused where the RSS and the staging leave no room for the margin.
        tight = round((rss + staging) / GiB + 0.1, 2)
        with self.assertRaises(budget.Infeasible):
            budget.plan(bf16, machine, 1024, 1024, 5.5, tight, cold_rss=rss, **options)
        budget.plan(bf16, machine, 1024, 1024, 5.5, tight, **options)  # without the RSS it fits


class GroupChoice(unittest.TestCase):
    """External review 5, P2-6: ``group_size`` plans with the same held RAM as the group's
    own plan, so the group it chooses is one ``plan_group`` accepts (before: four 1024²
    images at 5.70 GiB held and a 6 GiB budget were chosen as one group, then refused)."""

    REQUESTS = [Request(f"prompt {i}", 1024, 1024, 7, 5.5, 6.0) for i in range(4)]

    def size_at(self, engine, rss):
        """The group ``group_size`` chooses at this RSS (0: none fits), checked against
        the group's own plan."""
        with rss_at(rss):
            try:
                size = engine.group_size(self.REQUESTS)
            except budget.Infeasible:
                with self.assertRaises(budget.Infeasible):  # not even one fits, as the plan says
                    engine.plan_group(self.REQUESTS[:1])
                return 0
            engine.plan_group(self.REQUESTS[:size])  # accepted
            return size

    def check(self, engine, low, high):
        """Every MiB of held RSS across the step from a group of 4 to none: the groups
        between them span a few MiB only (one image's bytes each)."""
        self.assertEqual(self.size_at(engine, low), 4)
        self.assertEqual(self.size_at(engine, high), 0)
        while high - low > 1 / 1024:  # the last RSS that still runs something
            middle = (low + high) / 2
            low, high = (middle, high) if self.size_at(engine, middle) else (low, middle)
        sizes = {self.size_at(engine, low - mib / 1024) for mib in range(-4, 48)}
        self.assertTrue(sizes & {1, 2, 3}, sizes)
        # Before external review 5 the choice ignored the held RAM: four there, refused.
        options = engine._plan_options(self.REQUESTS, engine._fresh(self.REQUESTS[0]))
        with rss_at(low):
            self.assertEqual(budget.plan_group(engine.inventory, engine.machine, 1024, 1024, 5.5, 6.0, 4,
                                               **options)["group"], 4)

    def test_without_a_runtime(self):
        self.check(make_engine(), 3.0, 6.0)

    def test_with_a_runtime(self):
        engine = make_engine(cache_bytes=0)
        engine.loaded = {"dit": "bf16", "text": "bf16"}
        base = engine.machine.base_rss / GiB
        self.check(engine, base, base + 4.0)


class CommandLineGroups(unittest.TestCase):
    """A group refused when it starts (the memory free changed since it was chosen) is
    chosen again among smaller ones; one image refused ends the command."""

    class Result:
        seconds, plan, exact, pixels_sha256 = {"total": 1.0}, {"seconds": {"total": 1.0}}, True, "0" * 64

        def save(self, out):
            return out / "image.png"

    class Engine:
        def __init__(self, sizes, fits):
            self.sizes, self.fits, self.asked, self.ran = list(sizes), fits, [], []

        def defaults(self):
            return {"vram_gib": 5.5, "ram_gib": 6.0}

        def group_size(self, requests, max_group):
            self.asked.append((len(requests), max_group))
            return min(self.sizes.pop(0), max_group)

        def generate_group(self, chunk, progress):
            if len(chunk) > self.fits:
                raise budget.Infeasible(f"RAM: a group of {len(chunk)} needs 6.1 GiB", {"ram_GiB": 6.1})
            self.ran.append(len(chunk))
            return [CommandLineGroups.Result() for _ in chunk]

        def generate(self, request, progress):
            if not self.fits:
                raise budget.Infeasible("RAM: 1024x1024 needs at least 6.3 GiB", {"ram_GiB": 6.3})
            self.ran.append(1)
            return CommandLineGroups.Result()

    def run_cli(self, engine):
        from argparse import Namespace
        from contextlib import redirect_stdout
        import io
        from zimage_consumer import __main__ as cli
        args = Namespace(prompt=["a cat", "a dog"], prompt_file=None, vram=5.5, ram=6.0, mode="exact",
                         size=(1024, 1024), seed=[1, 2], group=None, plan_only=False, out=Path("."))
        with mock.patch.object(cli, "_engine", lambda args: engine), redirect_stdout(io.StringIO()):
            cli.generate(args)

    def test_a_smaller_group_after_a_refusal(self):
        engine = self.Engine([4, 2], fits=2)
        self.run_cli(engine)
        self.assertEqual(engine.asked, [(4, budget.MAX_GROUP), (4, 3)])
        self.assertEqual(engine.ran, [2, 2])

    def test_one_image_refused_ends_the_command(self):
        engine = self.Engine([4, 1], fits=0)
        with self.assertRaises(SystemExit) as stopped:
            self.run_cli(engine)
        self.assertIn("does not fit", str(stopped.exception))
        self.assertEqual(engine.asked, [(4, budget.MAX_GROUP), (4, 3)])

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
