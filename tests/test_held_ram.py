"""RAM the process holds when an image starts (docs/performance.md#host-ram-what-the-figures-measure): what earlier
work left and the process has not given back is released before the image, and what
is still held beyond the plan's figures is counted in the plan, so that an image
cannot start over its budget because of the one before it (0.2.0: an SSIM run in the
same process left ~0.9 GiB, and the next image's RSS peak was 8.56 GiB at 5.5 / 8)."""

import contextlib
from collections import OrderedDict
from dataclasses import replace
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
# The process at start, with its CUDA context and no runtime (Engine.start_rss): about the
# laptop's fresh process.
START = int(0.85 * GiB)


def make_engine(cache_bytes=None, prompts=0, credit=0):
    engine = Engine.__new__(Engine)
    engine.start_rss, engine.credit, engine.built = START, credit, None
    engine.machine, engine.inventory, engine.fp8 = synthetic.laptop(), synthetic.inventory(), None
    engine.prompt_cache, engine.io = (16, None), "direct"
    engine.runtime = None if cache_bytes is None else SimpleNamespace(engine=SimpleNamespace(cache_bytes=cache_bytes))
    engine.loaded = None
    engine.cached_now, engine.encoded = set(), OrderedDict((f"p{i}", True) for i in range(prompts))
    engine.lock, engine.busy, engine.device_view = threading.Lock(), False, None
    engine.vram_free_gib = lambda: 6.0
    engine.ram_room_gib = lambda: 64.0  # the machine's RAM is not the limit here (GateCase sets it)
    engine.caption_tokens = lambda prompt: 128
    return engine


def rss_at(gib):
    return mock.patch.object(engine_module, "_rss_gib", lambda: gib)


class Held(unittest.TestCase):
    """What the plan counts as held: the process at start, the credit (what runtimes
    brought, of the calibration's kind), the RAM cache and the prompts. The RSS above them
    is added to ``base_rss``: one rule with a runtime and without one (external review 6)."""

    def test_what_the_plan_does_not_count(self):
        engine = make_engine(cache_bytes=5 * GiB, prompts=10, credit=int(0.7 * GiB))
        prompts = 10 * budget.PROMPT_CACHE_BYTES / GiB
        with rss_at(START / GiB + 0.7 + 5 + prompts + 1.0):
            held, source = engine.held_extra()
        self.assertAlmostEqual(held / GiB, 1.0, places=3)
        self.assertIn("1,024 MiB more than it counts", source)

    def test_noise_is_not_counted(self):
        engine = make_engine(cache_bytes=5 * GiB)
        with rss_at(START / GiB + 5 + 0.1):
            self.assertEqual(engine.held_extra(), (0, ""))
        with rss_at(START / GiB + 4.0):  # less than counted: Windows trimmed the working set
            self.assertEqual(engine.held_extra(), (0, ""))

    def test_one_rule_with_a_runtime_and_without_one(self):
        # The same RAM left by earlier work counts the same, whether a runtime is there
        # or not: without one the caches are 0, the credit stays.
        left, credit = 0.6, int(0.8 * GiB)
        without = make_engine(prompts=10, credit=credit)  # names left in encoded count nothing without a runtime
        with rss_at(START / GiB + 0.8 + left):
            self.assertAlmostEqual(without.held_extra()[0] / GiB, left, places=3)
        with_one = make_engine(cache_bytes=2 * GiB, prompts=3, credit=credit)
        prompts = 3 * budget.PROMPT_CACHE_BYTES / GiB
        with rss_at(START / GiB + 0.8 + left + 2 + prompts):
            self.assertAlmostEqual(with_one.held_extra()[0] / GiB, left, places=3)

    def test_measured_now_when_not_measured_at_start(self):
        # An engine made without __init__: the RSS when it first plans is its start.
        engine = make_engine()
        engine.start_rss = None
        with rss_at(3.0), mock.patch.object(engine_module, "release_host_memory", lambda: None):
            self.assertEqual(engine.held_extra(), (0, ""))
            self.assertEqual(engine.start_rss, 3 * GiB)

    def test_measuring_the_start_does_not_start_cuda(self):
        # The planner's preview plans with no CUDA context and must stay without one.
        engine = make_engine()
        engine.start_rss = None
        cuda = engine_module.torch.cuda
        untouched = mock.Mock(side_effect=AssertionError("CUDA touched"))
        with rss_at(3.0), mock.patch.object(engine_module, "release_host_memory", lambda: None), \
                mock.patch.object(cuda, "mem_get_info", untouched), mock.patch.object(cuda, "init", untouched), \
                mock.patch.object(cuda, "synchronize", untouched), \
                mock.patch.object(cuda, "current_device", untouched):
            engine.held_extra()
        self.assertEqual(engine.start_rss, 3 * GiB)


def first_plan(engine, rss, width=512, ram=6.0, mode="exact", count=1):
    requests = [Request(f"prompt {i}", width, width, 7, 5.5, ram, mode) for i in range(count)]
    with rss_at(rss):
        return engine.plan_group(requests)


class Baseline(unittest.TestCase):
    """External review 6 (rule 6, option A): the plan counts what the process holds above
    its own start (``Engine.start_rss``, measured with its CUDA context and no runtime),
    not above ``Machine.base_rss``. ``base_rss`` is a peak: the calibration's fresh
    process plus all its runtime and image add (about 1.36 GiB on the laptop). Compared
    with it, up to that distance less the staging (about 0.67 GiB) was not seen: ConvRot's
    graph after the warm-up (+410 MiB measured), what a closed runtime left. External
    review 5's case (a runtime's staging not counted before it is built) is one of them."""

    def test_external_review_5s_case_is_refused(self):
        # The laptop's profile, 5.60 GiB held before any runtime, a 6 GiB budget, 512²
        # exact: the bf16 runtime's 690 MiB of staging alone would take it to 6.27 GiB.
        engine = make_engine()
        staging = engine.inventory.staging_bytes
        self.assertGreater(staging, 600 * MiB)
        with self.assertRaises(budget.Infeasible) as refused:
            first_plan(engine, 5.60)
        self.assertGreaterEqual(refused.exception.needs["ram_GiB"] * GiB, 5.60 * GiB + staging + budget.RAM_MARGIN)
        self.assertIn("more than it counts", refused.exception.reason)  # what the extra memory is
        self.assertIn("held_MiB", refused.exception.needs)

    def test_the_peak_is_at_least_the_rss_and_the_staging(self):
        # base_rss less the process at start is the calibration's runtime: its staging is
        # part of it, so the plan's peak is at least what the process holds now and the
        # staging of the runtime it builds, in each mode.
        engine = make_engine()
        engine.convrot = synthetic.convrot()
        engine.allowed = {"dit": {"bf16", "convrot"}, "text": {"bf16"}}
        engine.compiled_cached = lambda: set()
        for mode in ("exact", "performance"):
            for rss in (1.0, 3.0, 4.5, 5.6):
                with self.subTest(mode=mode, rss=rss):
                    plan = first_plan(engine, rss, width=1024, ram=14.0, mode=mode)
                    memory, profile = plan["memory"], plan["profile"]
                    self.assertGreaterEqual(memory["ram_peak_MiB"] * MiB + MiB,
                                            rss * GiB + staging(profile["dit"], profile["text"]))
                    self.assertAlmostEqual(memory["held_MiB"], (rss * GiB - START) / MiB, delta=1)
                    self.assertLessEqual(memory["ram_peak_MiB"] * MiB + budget.RAM_MARGIN, 14 * GiB)

    def test_a_process_at_its_start_adds_nothing(self):
        engine = make_engine()
        plan = first_plan(engine, START / GiB + 0.1)  # within HELD_SLACK
        reference = budget.plan(engine.inventory, engine.machine, 512, 512, 5.5, 6.0,
                                **engine._plan_options([Request("prompt 0", 512, 512, 7, 5.5, 6.0)], True))
        self.assertEqual(plan["memory"]["held_MiB"], 0)
        self.assertNotIn("held_from", plan["memory"])
        self.assertEqual(plan["memory"]["ram_peak_MiB"], reference["memory"]["ram_peak_MiB"])

    def test_the_warm_ups_graph_is_counted(self):
        # Below base_rss less the staging: the ext5 rule did not see it.
        engine = make_engine()
        rss = START / GiB + 0.41
        self.assertLess(rss * GiB + engine.inventory.staging_bytes, engine.machine.base_rss)
        plan = first_plan(engine, rss, ram=14.0)
        self.assertAlmostEqual(plan["memory"]["held_MiB"], 0.41 * 1024, delta=1)
        self.assertIn("ConvRot's graph", plan["memory"]["held_from"])
        reference = budget.plan(engine.inventory, engine.machine, 512, 512, 5.5, 14.0,
                                **engine._plan_options([Request("prompt 0", 512, 512, 7, 5.5, 14.0)], True))
        # The budget is the limit: the RAM cache gives the graph its room.
        self.assertAlmostEqual(reference["runtime"]["ram_cache_gib"] - plan["runtime"]["ram_cache_gib"], 0.41,
                               delta=0.05)

    def test_measured_at_start_with_the_context_before_any_runtime(self):
        # __init__ measures it once it has made the CUDA context, on every platform (on
        # Linux DeviceView makes none: external review 7), before the warm-up and any
        # runtime; then the compressed weights' decoder is prepared, after the start.
        order, engine = constructed()
        self.assertEqual(engine.start_rss, int(1.5 * GiB))  # with the context's RSS
        self.assertEqual(order, ["init", "context", "measured", "decoder"])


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
        self.check(make_engine(), START / GiB, 6.0)

    def test_with_a_runtime(self):
        engine = make_engine(cache_bytes=0, credit=staging("bf16"))
        engine.loaded = {"dit": "bf16", "text": "bf16"}
        low = (START + staging("bf16")) / GiB
        self.check(engine, low, low + 4.0)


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
        args = Namespace(image=None, strength=0.6, prompt=["a cat", "a dog"], prompt_file=None, vram=5.5, ram=6.0, mode="exact",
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
    def check(self, call):
        engine = make_engine()
        events = []

        def plan(*args, **kwargs):
            events.append("plan")
            raise RuntimeError("stop here")

        engine.plan_budgets = plan  # the planner's call inside the admission (_admitted)
        with mock.patch.object(engine_module, "release_host_memory", lambda: events.append("release")):
            with self.assertRaises(RuntimeError):
                call(engine)
        self.assertEqual(events, ["release", "plan"])

    def test_before_an_image(self):
        self.check(lambda e: e._generate(Request("a cat", 512, 512, 7, 5.5, 8.0), lambda event: None, None))

    def test_before_a_group(self):
        requests = [Request(p, 512, 512, 7, 5.5, 8.0) for p in ("a cat", "a dog")]
        self.check(lambda e: e._generate_group(requests, lambda event: None, None))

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
        engine.plan_budgets = lambda requests, **kwargs: self.PLAN  # the planner's answer in the admission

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
        engine.plan_budgets = lambda requests, **kwargs: self.PLAN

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
        engine.plan_budgets = lambda requests, **kwargs: self.PLAN

        def start():
            self.events.append("measure")
            raise RuntimeError("stop here")

        engine._start_measure = start
        requests = [Request(p, 512, 512, 7, 5.5, 8.0) for p in ("a cat", "a dog")]
        with mock.patch.object(engine_module, "release_host_memory", lambda: None):
            with self.assertRaises(RuntimeError):
                engine._generate_group(requests, lambda event: None, None)
        self.assertEqual(self.events, ["close", "measure"])


# ---- The admission gate (external review 6, P1-1) ---------------------------------------
#
# The invariant: no runtime, weights or staging buffer is allocated unless a RAM and VRAM
# check against the state measured at that moment passes. ``Engine._build`` is the one
# gate: every image (one, a group, the retry without ConvRot, the command line, the
# server, the install-time compile) reaches ``_runtime_for`` through it. The warm-up at
# start has its own check against what the machine has free (``_admit_warm_up``).

# The reviewer's figure: the installed ConvRot/FP8 weights' two staging buffers.
CONVROT_FP8_STAGING = int(354.77 * MiB)
WEIGHTS = {"bf16": synthetic.inventory, "convrot": synthetic.convrot, "lossless": synthetic.lossless}


def staging(dit, text="bf16"):
    """The staging buffers of a runtime with these weights (synthetic inventories)."""
    base = synthetic.inventory()
    return budget.STAGING * base.mixed(WEIGHTS[dit](), WEIGHTS[text]()).staging_unit


class Built(Exception):
    """Raised by the stand-in for ``_runtime_for``: the gate let the build start."""


class OldRuntime:
    """A runtime of earlier weights: closing it gives back ``frees`` bytes, its staging and
    its RAM cache less what it leaves (``on_close``: what else changes meanwhile, as
    another program taking VRAM)."""

    def __init__(self, rss, frees, cache=0, on_close=None):
        self.rss, self.frees, self.on_close = rss, frees, on_close
        self.engine = SimpleNamespace(cache_bytes=cache)
        self.ram_cache_bytes = cache
        self.closed = False

    def close(self):
        self.closed = True
        self.rss[0] -= self.frees / GiB
        if self.on_close is not None:
            self.on_close()

    def configure_cache(self, ram_cache_bytes, dit_cache_blocks):
        self.rss[0] -= max(0, self.ram_cache_bytes - ram_cache_bytes) / GiB
        self.ram_cache_bytes = self.engine.cache_bytes = ram_cache_bytes

    def cached_units(self):
        return set()


class GateCase(unittest.TestCase):
    def setUp(self):
        self.rss = [0.0]
        for patch in (mock.patch.object(engine_module, "_rss_gib", lambda: self.rss[0]),
                      mock.patch.object(engine_module, "release_host_memory", lambda: None)):
            patch.start()
            self.addCleanup(patch.stop)

    def engine(self, rss, loaded=None, old_staging=0, cache=0, performance=False, lossless=False, room=64.0,
               vram_free=6.0, vram_after_close=None, leaves=None):
        """An engine at ``rss`` GiB, with a runtime of ``loaded`` weights (None: none) that
        ran its first image: it brought ``old_staging`` bytes (credited) and holds ``cache``
        of RAM cache. Closed, it gives both back; with ``leaves``, its cache less ``leaves``
        GiB only: it leaves what it brought (credited as reused) and ``leaves`` GiB more.
        ``room``: the RAM the process can have (its RSS and the machine's available RAM);
        ``vram_free``: the GPU's VRAM free for it, ``vram_after_close`` once the old
        runtime is closed (another program took some meanwhile)."""
        engine = make_engine()
        self.rss[0] = rss
        self.room = room
        engine.ram_room_gib = lambda: room
        free = [vram_free]
        engine.vram_free_gib = lambda: free[0]
        if loaded is not None:
            on_close = None if vram_after_close is None else (lambda: free.__setitem__(0, vram_after_close))
            frees = old_staging + cache if leaves is None else cache - int(leaves * GiB)
            engine.runtime = OldRuntime(self.rss, frees, cache, on_close)
            before = int(rss * GiB) - old_staging - cache
            engine.loaded, engine.credit = dict(loaded), old_staging
            engine.built = {"rss": before, "credit": 0, "held": max(0, before - START), "growth": old_staging,
                            "measured": True}
        if performance:
            engine.convrot = synthetic.convrot()
            engine.allowed = {"dit": {"bf16", "convrot"}, "text": {"bf16"}}
            engine.compiled_cached = lambda: set()
        if lossless:  # the compressed weights are installed, and their decoder does not compile here
            from zimage_consumer import compress
            engine.lossless_pending = synthetic.lossless()

            def refused():
                raise compress.CodecUnavailable("no decoder here (test)")

            with mock.patch.object(compress, "kernel", refused):
                engine.prepare_decoders()
            self.assertIsNone(engine.lossless)
        self.builds = []

        def build(plan, request):
            self.builds.append({"plan": plan, "rss": self.rss[0], "runtime": engine.runtime,
                                "loaded": engine.loaded})
            raise Built()

        engine._runtime_for = build
        engine._start_measure = lambda: SimpleNamespace(stop=lambda: None)
        return engine

    def run_gate(self, engine, requests):
        """``_generate`` or ``_generate_group`` up to the build: "built" or "refused"."""
        events = []
        call = engine._generate if len(requests) == 1 else engine._generate_group
        try:
            call(requests[0] if len(requests) == 1 else requests, events.append, None)
        except Built:
            return "built", events
        except budget.Infeasible as refused:
            self.refused = refused
            return "refused", events
        self.fail("neither built nor refused")

    def assert_admitted(self, engine, request):
        """The build was given a plan that fits the state measured when it started."""
        self.assertEqual(len(self.builds), 1)
        build = self.builds[0]
        plan, rss = build["plan"], build["rss"]
        memory = plan["memory"]
        limit = min(request.ram_gib, getattr(self, "room", request.ram_gib))
        self.assertLessEqual(memory["ram_peak_MiB"] * MiB + budget.RAM_MARGIN, limit * GiB)
        self.assertLessEqual(memory["vram_peak_MiB"], request.vram_gib * 1024)
        self.assertGreaterEqual(memory["ram_peak_MiB"] * MiB + MiB, rss * GiB)  # never below what it holds
        profile = plan["profile"]
        if build["runtime"] is None:  # a new runtime: its staging on top of the RSS measured now
            self.assertGreaterEqual(memory["ram_peak_MiB"] * MiB + MiB, rss * GiB + staging(profile["dit"],
                                                                                             profile["text"]))
        else:  # the runtime stays: its own weights
            self.assertEqual({"dit": profile["dit"], "text": profile["text"]}, build["loaded"])


def rows():
    """(name, engine options, request mode, RSS GiB, RAM budget, expected for one image and
    for a group of two, whether the plan made with the old runtime there admits it). The
    process's start is ``START``; a runtime brought its staging (the credit). A runtime
    whose close leaves more than it brought (``leaves``: 0.3 GiB of its 1 GiB RAM cache)
    has a row where the plan made with it there admits the image and the state measured
    after closing it does not: the gap of external review 6, which only the plan made
    again sees. With the laptop's profile and 512² exact at 6 GiB, a process without a runtime
    is admitted up to 4.345 GiB; with a ConvRot/FP8 runtime, up to 4.691 GiB."""
    convrot_fp8 = {"loaded": {"dit": "convrot", "text": "fp8"}, "old_staging": CONVROT_FP8_STAGING}
    convrot_bf16 = {"loaded": {"dit": "convrot", "text": "bf16"}, "old_staging": staging("convrot")}
    fp8_text = {"loaded": {"dit": "bf16", "text": "fp8"}, "old_staging": staging("bf16")}
    df11 = {"loaded": {"dit": "lossless", "text": "bf16"}, "old_staging": staging("lossless"), "lossless": True}
    same = {"loaded": {"dit": "bf16", "text": "bf16"}, "old_staging": staging("bf16")}
    left = {"cache": GiB, "leaves": 0.3}
    return [
        ("first build, too full", {}, "exact", 5.60, 6.0, "refused", False),
        ("first build", {}, "exact", 3.0, 6.0, "built", False),
        ("ConvRot/FP8 to exact, the reviewer's case", convrot_fp8, "exact", 5.69, 6.0, "refused", False),
        ("ConvRot/FP8 to exact, the close leaves 0.3 GiB more", {**convrot_fp8, **left}, "exact", 5.54, 6.0,
         "refused", True),
        ("ConvRot/FP8 to exact, room", {**convrot_fp8, **left}, "exact", 5.69, 8.0, "built", False),
        ("ConvRot/bf16 to exact, the close leaves 0.3 GiB more", {**convrot_bf16, **left}, "exact", 5.57, 6.0,
         "refused", True),
        ("ConvRot/bf16 to exact, room", {**convrot_bf16, **left}, "exact", 5.69, 8.0, "built", False),
        ("FP8 text to bf16 text, too full", fp8_text, "performance", 5.95, 6.0, "refused", False),
        ("FP8 text to bf16 text, the close leaves 0.3 GiB more", {**fp8_text, **left}, "performance", 5.87,
         6.0, "refused", True),
        ("FP8 text to bf16 text, room", {**fp8_text, **left}, "performance", 5.69, 8.0, "built", False),
        ("DF11 refused here, to bf16, the close leaves 0.3 GiB more", {**df11, **left}, "exact", 5.65, 6.0,
         "refused", True),
        ("DF11 refused here, to bf16, room", {**df11, **left}, "exact", 5.69, 8.0, "built", False),
        ("the same weights kept", same, "exact", 3.5, 6.0, "built", False),
        ("the machine's RAM below the budget: planned within it", {"room": 4.5}, "exact", 2.0, 14.0, "built", False),
        ("the machine's RAM below the budget: refused", {"room": 3.2}, "exact", 2.0, 14.0, "refused", False),
        ("VRAM held by other programs", {"vram_free": 3.0}, "exact", 3.0, 6.0, "refused", False),
        ("ConvRot/FP8 to exact, VRAM taken meanwhile", {**convrot_fp8, "vram_after_close": 3.0}, "exact", 3.0, 8.0,
         "refused", False),
    ]


class Gate(GateCase):
    def check(self, count):
        for name, options, mode, rss, ram, expected, _ in rows():
            with self.subTest(name, images=count):
                engine = self.engine(rss, **options)
                requests = [Request(f"prompt {i}", 512, 512, 7, 5.5, ram, mode) for i in range(count)]
                outcome, events = self.run_gate(engine, requests)
                self.assertEqual(outcome, expected)
                if outcome == "built":
                    self.assert_admitted(engine, requests[0])
                    self.assertEqual(events, [{"phase": "plan", "plan": self.builds[0]["plan"]}, {"phase": "load"}])
                else:  # refused before anything was built, with what it needs
                    self.assertEqual(self.builds, [])
                    self.assertEqual(events, [])
                    needs = self.refused.needs
                    if "vram_GiB" in needs:  # the VRAM free now, below the budget asked
                        self.assertLess(needs["vram_GiB"], 5.5)
                    else:
                        self.assertGreater(needs["ram_GiB"], min(ram, options.get("room", ram)))
                    if options.get("room", ram) < ram:
                        self.assertIn("free for this process now", self.refused.reason)

    def test_one_image(self):
        self.check(1)

    def test_a_group(self):
        self.check(2)

    def test_the_rows_cross_the_gap(self):
        # Each swap refused above is admitted by the plan made with the old runtime there:
        # the row tests the state after closing it, not a budget that never fitted.
        for name, options, mode, rss, ram, expected, gap in rows():
            if not gap:
                continue
            with self.subTest(name):
                engine = self.engine(rss, **options)
                plan = engine.plan(Request("prompt 0", 512, 512, 7, 5.5, ram, mode))
                self.assertLessEqual(plan["memory"]["ram_peak_MiB"] * MiB + budget.RAM_MARGIN, ram * GiB)


class ReviewersCase(GateCase):
    """External review 6, P1-1, with its figures: the laptop's profile, a ConvRot/FP8
    runtime with an empty cache, 5.69 GiB, 512² exact at 6 GiB. It was admitted with
    5,874 MiB planned (``base_rss`` stood for the process, and the old staging was hidden
    in it), the runtime was closed after the plan and the exact one built with no check:
    its 690.13 MiB of staging alone took the process to 6.02 GiB."""

    def test_refused_before_anything_is_closed_or_built(self):
        engine = self.engine(5.69, loaded={"dit": "convrot", "text": "fp8"}, old_staging=CONVROT_FP8_STAGING)
        old = engine.runtime
        request = Request("a cat", 512, 512, 7, 5.5, 6.0)
        new = engine.inventory.staging_bytes
        self.assertAlmostEqual(new / MiB, 690.13, delta=0.01)
        outcome, _ = self.run_gate(engine, [request])
        self.assertEqual(outcome, "refused")
        self.assertEqual(self.builds, [])
        self.assertIs(engine.runtime, old)  # refused by the first plan: nothing changed
        after = 5.69 * GiB - CONVROT_FP8_STAGING
        self.assertGreater(after + new, 6 * GiB)  # the new staging alone: 6.0175 GiB
        self.assertGreaterEqual(self.refused.needs["ram_GiB"] * GiB, after + new + budget.RAM_MARGIN)

    def test_what_the_closed_runtime_left_gives_a_smaller_cache_priced_as_a_rebuild(self):
        engine = self.engine(5.69, loaded={"dit": "convrot", "text": "fp8"}, old_staging=CONVROT_FP8_STAGING,
                             cache=GiB, leaves=0.3)
        request = Request("a cat", 512, 512, 7, 5.5, 8.0)
        before = engine.plan(request)
        outcome, _ = self.run_gate(engine, [request])
        self.assertEqual(outcome, "built")
        after = self.builds[0]["plan"]
        self.assertAlmostEqual(before["runtime"]["ram_cache_gib"] - after["runtime"]["ram_cache_gib"], 0.3,
                               delta=0.05)
        self.assertEqual(after["seconds"]["rebuild"], engine.machine.rebuild_s)
        self.assertIn("more than it counts", after["memory"]["held_from"])
        self.assert_admitted(engine, request)

    def test_a_runtime_of_other_weights_is_not_built_over(self):
        # _runtime_for builds only what _build admitted: with the old runtime still there
        # (a path around the gate), it refuses rather than closing it and building.
        engine = make_engine()
        engine.snapshot = Path("snap")
        engine.runtime, engine.loaded = OldRuntime([5.0], 0), {"dit": "convrot", "text": "fp8"}
        old = engine.runtime
        plan = {"profile": {"dit": "bf16", "text": "bf16", "decode": "exact"},
                "runtime": {"ram_cache_gib": 1.0, "dit_cache_blocks": 2, "slots": 3}}
        with mock.patch("zimage_consumer.runtime.ConsumerRuntime") as built:
            with self.assertRaises(RuntimeError):
                Engine._runtime_for(engine, plan, Request("a cat", 512, 512, 7, 5.5, 6.0))
        built.assert_not_called()
        self.assertFalse(old.closed)


class FailedBuild(GateCase):
    def test_a_half_built_runtime_is_closed(self):
        # The build fails after the runtime was made: it is not kept, unplanned, for the
        # next image.
        engine = self.engine(3.0)
        half = OldRuntime(self.rss, 0)

        def build(plan, request):
            engine.runtime, engine.loaded = half, {"dit": "bf16", "text": "bf16"}
            raise RuntimeError("the build failed (test)")

        engine._runtime_for = build
        with mock.patch("torch.cuda.empty_cache", lambda: None):
            with self.assertRaises(RuntimeError):
                engine._generate(Request("a cat", 512, 512, 7, 5.5, 6.0), lambda event: None, None)
        self.assertTrue(half.closed)
        self.assertIsNone(engine.runtime)


class FakeRuntime:
    """A runtime for the credit's tests: its RAM cache (``cache`` GiB) and what its close
    takes the RSS to (``after_close``)."""

    def __init__(self, rss, cache=0.0, after_close=None):
        self.rss, self.after_close = rss, after_close
        self.engine = SimpleNamespace(cache_bytes=int(cache * GiB))
        self.ram_cache_bytes = self.engine.cache_bytes

    def close(self):
        if self.after_close is not None:
            self.rss[0] = self.after_close

    def configure_cache(self, ram_cache_bytes, dit_cache_blocks):
        pass

    def cached_units(self):
        return set()


class Credit(GateCase):
    """What runtimes bring by the end of their first image is credited: the calibration's
    fresh process has it in ``base_rss`` too (its staging, the CUDA libraries and kernels
    its first image loads), and the next runtime reuses what a closed one left (on the
    VAST: 0.80 GiB left by the first runtime, and every later runtime's peak less its cache
    the same, 2.48 GiB). One number on the engine, at most ``base_rss - start_rss``.
    External review 6, option A2."""

    VAST_START = 0.926

    def vast_engine(self, rss):
        engine = self.engine(rss, room=64.0, vram_free=12.0)
        engine.machine = synthetic.vast()
        engine.start_rss = int(self.VAST_START * GiB)
        return engine

    def runtime_of(self, engine, adds, cache=0.0, mode="exact"):
        """Build a runtime that takes the RSS up by ``adds`` GiB. Returns its plan."""
        def build(plan, request):
            if engine.runtime is None:
                profile = plan["profile"]
                engine.runtime, engine.loaded = FakeRuntime(self.rss, cache), {"dit": profile["dit"],
                                                                                "text": profile["text"]}
                self.rss[0] += adds
            return 0.0
        engine._runtime_for = build
        return engine._build([Request("a cat", 512, 512, 7, 4.0, 14.0, mode)], lambda event: None)[0]

    def first_image(self, engine, quiet, cache, prompt="a cat"):
        """Its first image ended: the quiet RSS and the RAM cache it filled."""
        self.rss[0] = quiet
        engine.runtime.engine.cache_bytes = engine.runtime.ram_cache_bytes = int(cache * GiB)
        engine.encoded[prompt] = True
        engine._grow(first_image=True)

    def close(self, engine, after):
        engine.runtime.after_close = after
        with mock.patch("torch.cuda.empty_cache", lambda: None):
            engine.drop_runtime()

    def held(self, engine):
        return engine.held_extra()[0] / GiB

    def test_the_vast_sequence(self):
        # rss.json of 2026-12-08 (512² at 4 / 14 GiB, bf16, one process): start, image start,
        # the quiet RSS and the cache after the image, after the close. Five runtimes.
        sequence = [  # (RSS before the build, quiet after the first image, its cache, after the close)
            (0.93, 13.547, 11.08, 1.727),
            (1.73, 12.756, 10.29, 1.732),
            (1.73, 12.756, 10.29, 1.736),
            (1.73, 12.756, 10.29, 1.735),
            (1.73, 12.756, 10.29, 1.736),
        ]
        measured = 13.56 - 11.08  # the peak less the cache, every runtime (12.77 - 10.29 after the first)
        engine = self.vast_engine(self.VAST_START)
        cap = engine.machine.base_rss - engine.start_rss
        self.assertEqual(self.held(engine), 0)
        caches = []
        for index, (before, quiet, cache, after) in enumerate(sequence):
            with self.subTest(runtime=index + 1):
                self.rss[0] = before
                self.assertEqual(self.held(engine), 0)  # A counted 0.80 GiB here from the second on
                plan = engine.plan(Request("a cat", 512, 512, 7, 4.0, 14.0))
                caches.append(plan["runtime"]["ram_cache_gib"])
                # The plan's process without its cache covers the measured one: the invariant.
                planned = plan["memory"]["ram_peak_MiB"] - plan["layout"]["ram_cache_MiB"]
                self.assertGreaterEqual(planned * MiB, measured * GiB)
                self.runtime_of(engine, 0.674)  # bf16's staging, at the build
                self.first_image(engine, quiet, cache, prompt=f"prompt {index}")
                self.assertLessEqual(engine.credit, cap)
                self.assertEqual(self.held(engine), 0)
                self.close(engine, after)
                self.assertLessEqual(engine.credit, cap)
                self.assertEqual(self.held(engine), 0)
        self.assertAlmostEqual(engine.credit / GiB, 0.79, delta=0.02)
        self.assertEqual(len(set(caches)), 1, caches)  # the same RAM cache after every swap

    def test_the_warm_ups_graph_counted_after_a_swap(self):
        engine = self.engine(START / GiB)
        self.rss[0] += 0.41  # the warm-up, before any runtime
        self.assertAlmostEqual(self.held(engine), 0.41, places=2)
        self.runtime_of(engine, 0.674)
        self.first_image(engine, self.rss[0] + 0.6 + 2.0, 2.0)  # the libraries, a 2 GiB cache
        self.assertAlmostEqual(self.held(engine), 0.41, places=2)
        self.close(engine, START / GiB + 0.41 + 0.6)
        self.assertAlmostEqual(engine.credit / GiB, 0.6, places=2)
        self.assertAlmostEqual(self.held(engine), 0.41, places=2)  # still counted, not credited

    def test_what_arrives_after_the_first_image_stays_held(self):
        engine = self.engine(START / GiB)
        self.runtime_of(engine, 0.674)
        self.first_image(engine, START / GiB + 0.674 + 0.6 + 2.0, 2.0)
        self.rss[0] += 0.5  # a tool in the same process, with the runtime there
        self.assertAlmostEqual(self.held(engine), 0.5, places=2)
        self.close(engine, START / GiB + 0.6 + 0.5)
        self.assertAlmostEqual(engine.credit / GiB, 0.6, places=2)
        self.assertAlmostEqual(self.held(engine), 0.5, places=2)

    def test_a_first_image_that_did_not_end_credits_nothing(self):
        # ConvRot failed in its first image: what it left (its graph) is held.
        engine = self.engine(START / GiB)
        self.runtime_of(engine, 0.385)
        self.assertAlmostEqual(engine.credit / GiB, 0.385, places=3)  # until the image ends
        self.close(engine, START / GiB + 0.41)
        self.assertEqual(engine.credit, 0)
        self.assertAlmostEqual(self.held(engine), 0.41, places=3)

    def test_the_credit_never_passes_the_cap(self):
        # One number, capped once: a runtime's growth on top of what earlier ones left
        # cannot add up past base_rss - start_rss, at the build, after the first image or
        # after the close.
        engine = self.engine(START / GiB)
        cap = engine.machine.base_rss - START
        credits = []
        for adds, quiet_extra, left in ((0.674, 0.8, 0.8), (0.674, 0.9, 1.3), (1.2, 1.5, 2.0), (0.3, 0.1, 0.2)):
            self.runtime_of(engine, adds)
            credits.append(engine.credit)
            self.first_image(engine, self.rss[0] + quiet_extra + 1.0, 1.0)
            credits.append(engine.credit)
            self.close(engine, START / GiB + left)
            credits.append(engine.credit)
        self.assertLessEqual(max(credits), cap)
        self.assertEqual(max(credits), cap)  # reached, not passed

    def test_growth_beyond_the_cap_is_counted_in_full(self):
        engine = self.engine(START / GiB)
        cap = (engine.machine.base_rss - START) / GiB
        self.runtime_of(engine, 0.674)
        self.first_image(engine, START / GiB + cap + 1.0 + 2.0, 2.0)  # 1 GiB more than the cap
        self.assertAlmostEqual(self.held(engine), 1.0, places=2)
        self.close(engine, START / GiB + cap + 1.0)  # all it brought stays
        self.assertAlmostEqual(self.held(engine), 1.0, places=2)

    def test_a_leak_above_the_cap_is_refused_at_the_right_budget(self):
        # The same process without and with 1 GiB leaked in a first image beyond the cap:
        # the least RAM budget the next image needs grows by that GiB.
        def least(leak):
            engine = self.engine(START / GiB)
            cap = (engine.machine.base_rss - START) / GiB
            self.runtime_of(engine, 0.674)
            self.first_image(engine, START / GiB + cap + leak + 1.0, 1.0)
            with self.assertRaises(budget.Infeasible) as refused:
                engine.plan(Request("a cat", 512, 512, 7, 5.5, 1.0))
            return engine, refused.exception.needs["ram_GiB"]
        _, clean = least(0.0)
        engine, leaked = least(1.0)
        self.assertAlmostEqual(leaked - clean, 1.0, delta=0.01)
        engine.plan(Request("a cat", 512, 512, 7, 5.5, round(leaked + 0.05, 2)))  # admitted there
        with self.assertRaises(budget.Infeasible) as refused:
            engine.plan(Request("a cat", 512, 512, 7, 5.5, round(clean + 0.5, 2)))
        self.assertIn("more than it counts", refused.exception.reason)

    def test_convrots_graph_loaded_by_a_first_image_is_not_credited(self):
        # No warm-up before it (the command line, or the warm-up refused): the first
        # image loads the graph, which a runtime of other weights does not reuse.
        engine = self.engine(START / GiB, performance=True)
        engine.compiled_keys = set()
        plan = self.runtime_of(engine, 0.385, mode="performance")
        self.assertEqual(plan["profile"]["dit"], "convrot")
        self.assertTrue(engine.built["graph"])
        engine.compiled_keys = {budget.COMPILED_GRAPH}  # _remember_compiled, after the image
        self.first_image(engine, START / GiB + 0.385 + 0.6 + 0.41 + 1.0, 1.0)
        graph = budget.WARM_UP_RAM / GiB
        self.assertAlmostEqual(engine.credit / GiB, 0.385 + 0.6 + 0.41 - graph, delta=0.005)
        self.close(engine, START / GiB + 0.6 + 0.41)
        self.assertGreaterEqual(self.held(engine), 0.41 - 0.005)  # the graph is held after the close

    def test_a_graph_loaded_before_is_not_taken_twice(self):
        engine = self.engine(START / GiB + 0.41, performance=True)
        engine.compiled_keys = {budget.COMPILED_GRAPH}  # the warm-up loaded it: held from the start
        self.runtime_of(engine, 0.385, mode="performance")
        self.assertFalse(engine.built["graph"])
        self.first_image(engine, START / GiB + 0.41 + 0.385 + 0.6 + 1.0, 1.0)
        self.assertAlmostEqual(engine.credit / GiB, 0.385 + 0.6, delta=0.005)
        self.assertAlmostEqual(self.held(engine), 0.41, delta=0.005)

    def test_a_cancelled_first_image_ends_the_measure(self):
        # What arrives after the cancel, before the next image on the same runtime, is held.
        engine = self.engine(START / GiB)
        self.runtime_of(engine, 0.674)
        self.rss[0] += 0.3  # the cancelled image's part of the libraries
        engine._grow(first_image=True)  # what _generate does on Cancelled
        self.assertAlmostEqual(engine.credit / GiB, 0.974, delta=0.005)
        self.rss[0] += 0.41  # a warm-up after a Triton install, meanwhile
        self.runtime_of(engine, 0.0)  # the next image, the same runtime
        self.assertAlmostEqual(engine.credit / GiB, 0.974, delta=0.005)
        self.assertAlmostEqual(self.held(engine), 0.41, delta=0.005)

    def test_a_new_profile_caps_the_credit_again(self):
        import tempfile
        engine = self.engine(START / GiB)
        engine.credit = engine._credit_cap()
        smaller = replace(engine.machine, base_rss=engine.machine.base_rss - GiB)
        with tempfile.NamedTemporaryFile(delete=False) as handle:
            engine.machine_path = Path(handle.name)
        self.addCleanup(engine.machine_path.unlink)
        with mock.patch.object(budget.Machine, "load", lambda path: smaller):
            engine.reload_machine()
        self.assertEqual(engine.credit, engine._credit_cap())
        self.assertEqual(engine.credit, smaller.base_rss - START)

    def test_a_runtime_kept_is_not_measured_again(self):
        engine = self.engine(3.0, loaded={"dit": "bf16", "text": "bf16"}, old_staging=staging("bf16"))
        self.runtime_of(engine, 0.7)
        self.assertEqual(engine.credit, staging("bf16"))


class LosslessCheckedAtStart(unittest.TestCase):
    """The compressed weights are offered only once their GPU decoder is compiled and
    checked here, and only ``Engine.prepare_decoders`` does it: at the engine's start,
    and in the server under its GPU lock after the models changed. A plan never does
    (external review 7: DF11 installed while the server ran was compiled and checked by
    the next page's plan, beside an image)."""

    DIT = {"bf16", "lossless"}  # the transformers installed

    @contextlib.contextmanager
    def installed(self):
        """The disk as ``refresh_weights`` reads it: ``DIT``, a bf16 text encoder."""
        found = SimpleNamespace(allowed=lambda: {"dit": set(self.DIT), "text": {"bf16"}})
        inventory = synthetic.inventory() if "bf16" in self.DIT else synthetic.lossless()
        inventories = (inventory, None, synthetic.lossless() if "lossless" in self.DIT else None, None)
        with mock.patch.object(engine_module.models, "planner_weights", lambda *a, **k: found), \
                mock.patch.object(budget, "installed_inventories", lambda *a: inventories):
            yield

    def engine(self, codec_ok=False):
        engine = make_engine()
        engine._codec_ok = codec_ok
        engine.snapshot, engine.fp8_dir, engine.lossless_dir = Path("snap"), Path("f"), Path("l")
        engine.lossless_wanted, engine.convrot_dir, engine.convrot_error = True, Path("c"), None
        engine.triton_ready = lambda: False
        with self.installed():
            engine.refresh_weights()
        return engine

    def plan(self, engine):
        return engine.plan(Request("a cat", 512, 512, 7, 5.5, 6.0))

    def test_a_refresh_holds_new_compressed_weights_back(self):
        engine = self.engine()
        self.assertIsNone(engine.lossless)
        self.assertIsNotNone(engine.lossless_pending)
        engine = self.engine(codec_ok=True)  # checked in this process before: offered at once
        self.assertIsNotNone(engine.lossless)
        self.assertIsNone(engine.lossless_pending)

    def test_a_plan_never_compiles_the_decoder(self):
        from zimage_consumer import compress
        engine = self.engine()
        # Counted, not raised: a raised error would be the check's failure, not the plan's.
        with mock.patch.object(compress, "kernel", mock.Mock()) as kernel, self.installed():
            plan = self.plan(engine)
            with self.assertRaises(budget.Infeasible):  # App.minimum's probe
                engine.plan_budgets([Request("a cat", 512, 512, 7, 0.1, 1024.0)])
            engine.group_size([Request("a cat", 512, 512, 7, 5.5, 6.0), Request("a dog", 512, 512, 7, 5.5, 6.0)])
        self.assertEqual(kernel.call_count, 0, "a plan compiled the decoder")
        self.assertNotEqual(plan["profile"]["dit"], "lossless")
        self.assertIsNotNone(engine.lossless_pending)  # still held for the GPU's owner

    def test_offered_once_prepared(self):
        from zimage_consumer import compress
        engine = self.engine()
        self.assertNotIn("lossless", engine.allowed["dit"])  # held back: not allowed either
        with mock.patch.object(compress, "kernel", lambda: None), self.installed():
            engine.prepare_decoders()
        self.assertIsNotNone(engine.lossless)
        self.assertIn("lossless", engine.allowed["dit"])
        self.assertEqual(self.plan(engine)["profile"]["dit"], "lossless")  # the laptop's choice at 512², 5.5 / 6

    def test_offered_from_the_weights_installed_when_prepared(self):
        # A refresh between the hold and the check (the weights removed meanwhile): the
        # check offers what the disk has now, not what it held back.
        from zimage_consumer import compress
        engine = self.engine()
        self.DIT = {"bf16"}
        with mock.patch.object(compress, "kernel", lambda: None), self.installed():
            engine.prepare_decoders()
        self.assertIsNone(engine.lossless)
        self.assertNotIn("lossless", engine.allowed["dit"])

    def refused(self, engine):
        from zimage_consumer import compress

        def refused():
            raise compress.CodecUnavailable("no NVRTC (test)")

        with mock.patch.object(compress, "kernel", refused):
            engine.prepare_decoders()

    def test_a_decoder_that_does_not_compile_is_not_offered(self):
        engine = self.engine()
        self.refused(engine)
        self.assertIsNone(engine.lossless)
        self.assertNotIn("lossless", engine.allowed["dit"])
        self.assertIn("NVRTC", engine.lossless_refused)
        self.assertNotEqual(self.plan(engine)["profile"]["dit"], "lossless")  # bf16 still works

    def check_failing(self, engine, error):
        from zimage_consumer import compress

        def kernel():
            raise error

        with mock.patch.object(compress, "kernel", kernel):
            engine.prepare_decoders()

    @staticmethod
    def wrapped(cause):
        """``cause`` as ``compress._compile`` raises it: inside ``CodecUnavailable``."""
        from zimage_consumer import compress
        error = compress.CodecUnavailable("the decoder did not compile with NVRTC (test)")
        error.__cause__ = cause
        return error

    def out_of_memory(self):
        """The GPU out of memory as the check can meet it: PyTorch's error, the driver's
        as a RuntimeError (the decoder's module loads lazily), either wrapped by
        ``compress._compile``."""
        import torch
        return (torch.OutOfMemoryError("CUDA out of memory (test)"), RuntimeError("CUDA error: out of memory (test)"),
                self.wrapped(torch.OutOfMemoryError("CUDA out of memory (test)")),
                self.wrapped(RuntimeError("CUDA driver error: out of memory (test)")))

    def test_a_gpu_out_of_memory_is_a_refusal_checked_again_at_the_next_refresh(self):
        # A review of the merged fixes of external review 7: every error was a refusal, in
        # the words of a decoder that does not work. Out of memory is the moment's: refused,
        # said so, and checked again once the models are refreshed.
        from zimage_consumer import compress
        for error in self.out_of_memory():
            with self.subTest(error=repr(error)):
                self.DIT = {"lossless"}  # DF11 alone: exact depends on it
                engine = self.engine()
                self.check_failing(engine, error)
                self.assertIsNone(engine.lossless)
                self.assertNotIn("lossless", engine.allowed["dit"])
                with self.assertRaises(budget.Infeasible) as refused:
                    self.plan(engine)
                self.assertIn("out of memory", str(refused.exception))
                self.assertNotIn("does not work here", str(refused.exception))
                with self.installed():
                    engine.refresh_weights()  # the next refresh: pending again, the old reason gone
                    self.assertIsNotNone(engine.lossless_pending)
                    with self.assertRaises(budget.Infeasible) as pending:
                        self.plan(engine)
                    self.assertIn("checked when the GPU is free", str(pending.exception))
                    with mock.patch.object(compress, "kernel", lambda: None):
                        engine.prepare_decoders()
                self.assertIsNotNone(engine.lossless)
                self.assertIsNone(engine.lossless_refused)
                self.assertTrue(engine.mode_ready("exact"))

    def test_another_error_is_raised_and_said(self):
        # A CUDA error leaves the context unusable: raised, not taken for a decoder that
        # does not work; the weights are refused with it.
        for error in (RuntimeError("CUDA error: an illegal memory access was encountered (test)"),
                      self.wrapped(RuntimeError("CUDA error: unspecified launch failure (test)")),
                      ValueError("a bug (test)")):
            with self.subTest(error=repr(error)):
                self.DIT = {"lossless"}
                engine = self.engine()
                with self.assertRaises(type(error)):
                    self.check_failing(engine, error)
                self.assertIsNone(engine.lossless)
                self.assertNotIn("lossless", engine.allowed["dit"])
                with self.assertRaises(budget.Infeasible) as refused:
                    self.plan(engine)
                self.assertIn("check failed", str(refused.exception))
                self.assertIn("(test)", str(refused.exception))

    def test_the_engine_start_raises_another_error(self):
        # ``__init__`` checks the decoder: a broken context fails the start (the server
        # says it as the engine's error), a refusal does not.
        import torch
        from zimage_consumer import compress
        for error, raised in ((compress.CodecUnavailable("no NVRTC (test)"), False),
                              (torch.OutOfMemoryError("CUDA out of memory (test)"), False),
                              (RuntimeError("CUDA error: unspecified launch failure (test)"), True)):
            with self.subTest(error=type(error).__name__):
                def kernel(error=error):
                    raise error

                if raised:
                    with self.assertRaises(RuntimeError):
                        constructed(kernel)
                    continue
                _, engine = constructed(kernel)
                self.assertIsNone(engine.lossless)
                self.assertIsNone(engine.lossless_pending)
                self.assertTrue(engine.lossless_refused)

    def test_df11_alone_says_why_it_is_not_usable(self):
        # Only DF11 installed: exact is not ready while its decoder is held back or refused,
        # and the reason is the decoder, not a download.
        self.DIT = {"lossless"}
        engine = self.engine()
        self.assertFalse(engine.mode_ready("exact"))
        with self.assertRaises(budget.Infeasible) as pending:
            self.plan(engine)
        self.assertIn("checked when the GPU is free", str(pending.exception))
        self.refused(engine)
        with self.assertRaises(budget.Infeasible) as refused:
            self.plan(engine)
        self.assertIn("NVRTC", str(refused.exception))
        # Another missing model (no text encoder) keeps its own reason.
        engine.weights_found = SimpleNamespace(allowed=lambda: {"dit": {"lossless"}, "text": set()})
        engine.allowed = {"dit": set(), "text": set()}
        self.assertFalse(engine._ready_with_lossless("exact"))

    def app(self, engine, events):
        from zimage_consumer import server
        app = server.App.__new__(server.App)
        app.engine, app.engine_lock, app.gpu_lock = engine, threading.Lock(), threading.Lock()
        app.make_engine, app.can_build, app.building = None, lambda: False, False
        app.notify = lambda: None
        app._warm_compiled = lambda: events.append("warm-up")
        return app

    def test_the_server_prepares_them_under_its_gpu_lock_after_a_refresh(self):
        from zimage_consumer import compress
        engine = self.engine()
        events = []
        app = self.app(engine, events)
        engine.defaults = lambda: {}
        engine.reload_machine = lambda: None

        def refresh():
            Engine.refresh_weights(engine)
            events.append(("refreshed", engine.lossless is None))

        engine.refresh_weights = refresh

        def kernel():
            events.append(("decoder", app.gpu_lock.locked()))

        with self.installed(), mock.patch.object(compress, "kernel", kernel):
            app.refresh_engine()
        # Held back by the refresh, compiled with the GPU lock, then offered from the disk.
        self.assertEqual(events, [("refreshed", True), ("decoder", True), ("refreshed", False), "warm-up"])
        self.assertIsNotNone(engine.lossless)

    def test_the_server_builds_a_late_engine_under_its_gpu_lock(self):
        # No engine yet (models installed while the server ran): the engine measures its
        # start and checks its decoders, so it is built with the GPU lock, as a task's
        # conversion or the measure hold it.
        events = []
        app = self.app(None, events)
        app.can_build = lambda: True
        app.ready = False

        def make():
            events.append(("built", app.gpu_lock.locked()))
            engine = SimpleNamespace(defaults=lambda: {}, warm=lambda: None)
            return engine

        app.make_engine = make
        app.refresh_engine()
        self.assertEqual(events, [("built", True), "warm-up"])


class RetryWithoutConvRot(GateCase):
    """ConvRot fails in its compiled blocks: the image is made again without it, and that
    runtime passes the gate too, from the RSS measured after the failed one is closed."""

    GRAPH = 0.41  # GiB ConvRot's graph keeps after its runtime is closed (the warm-up's, on the VAST)

    def run_retry(self, rss, ram):
        engine = self.engine(rss, performance=True)
        graph = self.GRAPH
        rss_now = self.rss
        builds = self.builds

        class Failing:  # ConvRot's runtime: its compiled block fails at the first call
            text_encoder = transformer = mock.Mock()

            def __init__(self):
                self.pipeline = self

            def __call__(self, **kwargs):
                error = RuntimeError("triton: launch failed (test)")
                error.zic_compiled_block = True
                raise error

            def close(self):
                rss_now[0] -= staging("convrot") / GiB

        def build(plan, request):
            builds.append({"plan": plan, "rss": rss_now[0], "runtime": engine.runtime})
            if plan["profile"]["dit"] != "convrot":
                raise Built()
            engine.runtime, engine.loaded = Failing(), {"dit": "convrot", "text": "bf16"}
            rss_now[0] += staging("convrot") / GiB + graph
            return 0.0

        engine._runtime_for = build
        engine._start_measure = lambda: SimpleNamespace(stop=lambda: None, peak=0, start=0, private_peak=0)
        import contextlib
        import torch
        with mock.patch.object(torch.cuda, "max_memory_reserved", return_value=0), \
                mock.patch.object(torch.cuda, "max_memory_allocated", return_value=0), \
                mock.patch.object(torch.cuda, "empty_cache", lambda: None), \
                mock.patch.object(torch, "inference_mode", contextlib.nullcontext), \
                mock.patch.object(engine_module, "generator", lambda seed: None):
            request = Request("a cat", 1024, 1024, 7, 5.5, ram, "performance")
            try:
                engine.generate(request)
            except Built:
                return engine, request, "built"
            except budget.Infeasible as refused:
                self.refused = refused
                return engine, request, "refused"

    def test_the_retry_is_admitted_from_the_rss_after_the_failure(self):
        engine, request, outcome = self.run_retry(3.0, 14.0)
        self.assertEqual(outcome, "built")
        self.assertEqual([b["plan"]["profile"]["dit"] for b in self.builds], ["convrot", "bf16"])
        self.builds = self.builds[1:]
        self.assert_admitted(engine, request)

    def test_the_retry_is_refused_when_what_the_failure_left_no_longer_fits(self):
        # ConvRot fits at this RSS and budget (up to 4.345 GiB); after it failed, its graph
        # is still held, and the bf16 runtime no longer fits.
        engine, request, outcome = self.run_retry(4.1, 6.0)
        self.assertEqual([b["plan"]["profile"]["dit"] for b in self.builds], ["convrot"])
        self.assertEqual(outcome, "refused")


class CommandLineGate(GateCase):
    """The command line's images go through the gate: the reviewer's case ends the
    command with the refusal, and nothing is built."""

    def test_the_reviewers_case_from_the_command_line(self):
        from argparse import Namespace
        from contextlib import redirect_stdout
        import io
        from zimage_consumer import __main__ as cli
        engine = self.engine(5.69, loaded={"dit": "convrot", "text": "fp8"}, old_staging=CONVROT_FP8_STAGING)
        engine.defaults = lambda: {"vram_gib": 5.5, "ram_gib": 6.0}
        args = Namespace(image=None, strength=0.6, prompt=["a cat"], prompt_file=None, vram=5.5, ram=6.0, mode="exact",
                         size=(512, 512), seed=[1], group=None, plan_only=False, out=Path("."))
        with mock.patch.object(cli, "_engine", lambda args: engine), redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as stopped:
                cli.generate(args)
        self.assertIn("does not fit", str(stopped.exception))
        self.assertEqual(self.builds, [])


class WarmUpGate(unittest.TestCase):
    """The warm-up at start allocates the recorded call's inputs on the GPU (742 MiB
    reserved on the VAST) and keeps the graph's RAM (410 MiB): it runs only when what the
    machine has free now holds them."""

    CALL = {"mode": "w8a8", "dynamic": True, "inputs": [
        {"shape": [1, 4096, 3840], "stride": [4096 * 3840, 3840, 1], "dtype": "bfloat16", "device": "cuda",
         "parameter": False, "requires_grad": False, "inference": True},
        None,
        {"shape": [3840, 3840], "stride": [3840, 1], "dtype": "int8", "device": "cuda",
         "parameter": False, "requires_grad": False, "inference": True}]}

    def engine(self, free_gib, available_gib):
        engine = make_engine()
        engine.convrot, engine.allowed = synthetic.convrot(), {"dit": {"convrot"}, "text": {"bf16"}}
        engine.compiled_keys = set()
        warmed = self.warmed = []
        engine.compiled_blocks = lambda: SimpleNamespace(warm=lambda call: warmed.append(call) or 1)
        total = 6 * GiB
        engine.vram_others_bytes = lambda: (total - int(free_gib * GiB) - engine.machine.context_bytes, total)
        self.available = int(available_gib * GiB)
        return engine

    def warm(self, engine):
        import torch
        from zimage_consumer import precompile
        memory = SimpleNamespace(available=self.available)
        with mock.patch.object(precompile, "recorded_call", lambda directory: self.CALL), \
                mock.patch.object(torch.cuda, "memory_reserved", lambda *a: 0), \
                mock.patch.object(torch.cuda, "empty_cache", lambda: None), \
                mock.patch("psutil.virtual_memory", lambda: memory):
            engine.compile_dir = Path(".")
            return engine.warm_compiled()

    def need(self):
        tokens = 4096
        return (4096 * 3840 * 2 + 3840 * 3840 + budget.activation_reserve(tokens)
                + budget.compiled_reserve(tokens, True))

    def test_it_runs_when_it_fits(self):
        state = self.warm(self.engine(4.0, 8.0))
        self.assertEqual(state["state"], "warm")
        self.assertEqual(len(self.warmed), 1)

    def test_not_without_the_vram(self):
        engine = self.engine(self.need() / GiB - 0.01, 8.0)
        state = self.warm(engine)
        self.assertEqual(state["state"], "off")
        self.assertIn("VRAM", state["reason"])
        self.assertEqual(self.warmed, [])
        self.assertEqual(self.warm(self.engine(self.need() / GiB + 0.01, 8.0))["state"], "warm")

    def test_a_call_without_inputs_is_a_refusal(self):
        for call in ({"inputs": [None]}, {"inputs": []}, {}):
            self.CALL = call
            state = self.warm(self.engine(4.0, 8.0))
            self.assertEqual(state["state"], "off")
            self.assertEqual(self.warmed, [])

    def test_not_without_the_ram(self):
        state = self.warm(self.engine(4.0, (budget.WARM_UP_RAM + budget.RAM_MARGIN) / GiB - 0.01))
        self.assertEqual(state["state"], "off")
        self.assertIn("RAM", state["reason"])
        self.assertEqual(self.warmed, [])


# ---- The VRAM evidence tool's GPU (external review 6, P2-6) -----------------------------

def held_check():
    """docs/evidence/ram-peak/held_check.py as a module (run from the repo root)."""
    import importlib.util
    path = Path(__file__).resolve().parent.parent / "docs" / "evidence" / "ram-peak" / "held_check.py"
    spec = importlib.util.spec_from_file_location("held_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeNvml:
    """NVML with ``gpus``: (UUID, PCI (domain, bus, device), used bytes), in NVML's order."""

    def __init__(self, gpus):
        self.gpus = [list(gpu) for gpu in gpus]
        self.calls, self.fail_after = 0, None  # used() fails after that many calls

    def count(self):
        return len(self.gpus)

    def handle(self, index):
        return index

    def handle_by_uuid(self, uuid):
        for index, gpu in enumerate(self.gpus):
            if gpu[0] == uuid:
                return index
        raise RuntimeError("NVML: device by UUID failed (13)")

    def uuid(self, handle):
        return self.gpus[handle][0]

    def pci(self, handle):
        return self.gpus[handle][1]

    def used(self, handle):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("NVML: memory information failed (15)")
        return self.gpus[handle][2]


def cuda_device(uuid, pci):
    """``torch.cuda.get_device_properties``'s fields the tool reads (UUID without "GPU-")."""
    return SimpleNamespace(uuid=uuid.removeprefix("GPU-"), pci_domain_id=pci[0], pci_bus_id=pci[1],
                           pci_device_id=pci[2])


class DeviceIdentity(unittest.TestCase):
    """``held_check.py`` reads the GPU the engine runs on, or gives no VRAM verdict: two
    GPUs, the engine on the second (``CUDA_VISIBLE_DEVICES=1``), the first idle."""

    A, B = ("GPU-aaaa", (0, 0x01, 0), 100 * MiB), ("GPU-bbbb", (0, 0x41, 0), 400 * MiB)

    @classmethod
    def setUpClass(cls):
        cls.tool = held_check()

    def bound(self, nvml, device):
        import torch
        memory = self.tool.DeviceMemory(nvml)
        with mock.patch.object(torch.cuda, "get_device_properties", lambda index: device), \
                mock.patch.object(torch.cuda, "current_device", lambda: 0):
            return self.tool.bind_device(memory)

    def peak(self, memory, others, vram_gib):
        with self.tool.DevicePeak(memory, period=0.001) as device:
            pass
        return device, self.tool.device_verdict(device, others, vram_gib, exclusive=True)

    def test_the_engines_gpu_not_nvmls_first(self):
        nvml = FakeNvml([self.A, self.B])
        memory, others, identity = self.bound(nvml, cuda_device(*self.B[:2]))
        self.assertEqual(identity, "matched by UUID and PCI bus id")
        self.assertEqual(others, 400 * MiB)  # the second GPU's use before the context
        nvml.gpus[1][2] = 400 * MiB + 5 * GiB  # the engine's GPU over a 4 GiB budget, the first idle
        device, (peak, within) = self.peak(memory, others, 4.0)
        self.assertEqual(peak, 5.0)
        self.assertFalse(within)

    def test_no_verdict_when_the_pci_bus_ids_differ(self):
        nvml = FakeNvml([self.A, self.B])
        memory, others, identity = self.bound(nvml, cuda_device(self.B[0], (0, 0x02, 0)))
        self.assertIsNone(memory)
        self.assertIn("PCI", identity)
        self.assertEqual(self.peak(memory, others, 4.0)[1], (None, None))

    def test_no_verdict_when_nvml_does_not_know_the_uuid(self):
        nvml = FakeNvml([self.A])
        memory, others, identity = self.bound(nvml, cuda_device(*self.B[:2]))
        self.assertIsNone(memory)
        self.assertTrue(identity.startswith("not matched"))
        self.assertEqual(self.peak(memory, others, 4.0)[1], (None, None))

    def test_no_verdict_without_nvml(self):
        memory, others, identity = self.bound_without_nvml()
        self.assertIsNone(memory)
        self.assertEqual(self.peak(memory, others, 4.0)[1], (None, None))

    def bound_without_nvml(self):
        import torch
        with mock.patch.object(torch.cuda, "get_device_properties", lambda index: cuda_device(*self.B[:2])), \
                mock.patch.object(torch.cuda, "current_device", lambda: 0):
            return self.tool.bind_device(None)

    def test_no_verdict_when_the_other_programs_gave_memory_back(self):
        # The other programs' use is read once, before the context: a program that frees
        # VRAM during the run would be credited to the engine. A fall of the GPU's use
        # outside the allocator below the run's first reading withholds the verdict.
        tool, floor = self.tool, 2 * GiB
        self.assertTrue(tool.baseline_holds(floor, floor, floor + 100 * MiB))
        self.assertTrue(tool.baseline_holds(floor, floor - tool.DRIFT))
        self.assertFalse(tool.baseline_holds(floor, floor, floor - tool.DRIFT - MiB))
        self.assertFalse(tool.baseline_holds(floor, None))
        self.assertFalse(tool.baseline_holds(None, floor))
        nvml = FakeNvml([self.A, self.B])
        memory, others, _ = self.bound(nvml, cuda_device(*self.B[:2]))
        device, _ = self.peak(memory, others, 4.0)
        self.assertEqual(tool.device_verdict(device, others, 4.0, baseline=False, exclusive=True), (None, None))
        self.assertIsNotNone(tool.device_verdict(device, others, 4.0, exclusive=True)[1])

    def test_no_verdict_when_a_sample_fails(self):
        nvml = FakeNvml([self.A, self.B])
        memory, others, _ = self.bound(nvml, cuda_device(*self.B[:2]))
        nvml.fail_after = nvml.calls + 1  # the first sample, then failures
        device, verdict = self.peak(memory, others, 4.0)
        self.assertEqual(verdict, (None, None))
        self.assertIn("memory information", device.error)

    def test_no_verdict_without_the_gpu_to_itself(self):
        # External review 7: the other programs' use is read before the engine is built,
        # the drift floor after it. A program that gave 1 GiB back in between goes unseen:
        # a 4.5 GiB peak at a 4 GiB budget comes out as 3.5, within. Without --exclusive
        # (the operator's word that nothing else uses the GPU) there is no verdict.
        nvml = FakeNvml([self.A, self.B])
        memory, others, _ = self.bound(nvml, cuda_device(*self.B[:2]))
        others += GiB  # read with the other program's 1 GiB, which it then gave back
        nvml.gpus[1][2] = others - GiB + int(4.5 * GiB)  # the engine alone: 4.5 GiB
        with self.tool.DevicePeak(memory, period=0.001) as device:
            pass
        self.assertEqual(self.tool.device_verdict(device, others, 4.0, baseline=True), (None, None))
        self.assertEqual(self.tool.device_verdict(device, others, 4.0, baseline=True, exclusive=True), (3.5, True))


# ---- External review 7 ------------------------------------------------------------------

def constructed(kernel=None):
    """``Engine(...)`` built through ``__init__`` with no GPU and no files (the Linux path:
    ``DeviceView`` makes no context). Returns the order of the CUDA context, the start's
    measure and the decoder's check, and the engine. The RSS is 1.0 GiB before the context
    and 1.5 GiB with it. ``kernel``: the decoder's check (``compress.kernel``)."""
    from zimage_consumer import compress, runtime as runtime_module
    order, state = [], {"context": False}
    cuda = engine_module.torch.cuda

    def init():
        order.append("init")

    def mem_get_info():
        state["context"] = True
        order.append("context")
        return (5 * GiB, 6 * GiB)

    def rss():
        if "measured" not in order:
            order.append("measured")
        return 1.5 if state["context"] else 1.0

    def refresh(engine):  # as refresh_weights: DF11 held back until its decoder is checked
        checked = getattr(engine, "_codec_ok", False)
        engine.inventory = synthetic.inventory()
        engine.lossless = synthetic.lossless() if checked else None
        engine.lossless_pending = None if checked else synthetic.lossless()

    laptop = synthetic.laptop()
    with mock.patch.object(budget.Machine, "load", lambda path: laptop), \
            mock.patch.object(Engine, "refresh_weights", refresh), \
            mock.patch("transformers.Qwen2Tokenizer.from_pretrained", lambda *a, **k: object()), \
            mock.patch.object(runtime_module, "enable_expandable_segments", lambda: None), \
            mock.patch.object(engine_module, "DeviceView", lambda: SimpleNamespace(others_bytes=lambda: None)), \
            mock.patch.object(cuda, "init", init), mock.patch.object(cuda, "mem_get_info", mem_get_info), \
            mock.patch.object(engine_module, "_rss_gib", rss), \
            mock.patch.object(engine_module, "release_host_memory", lambda: None), \
            mock.patch.object(compress, "kernel", kernel or (lambda: order.append("decoder"))), \
            mock.patch.dict("os.environ", {}):
        engine = Engine(Path("snap"), Path("profile.json"), compile_dir=Path("compile"))
    return order, engine


class OneAdmission(GateCase):
    """External review 7, P2-2: one calculation (``Engine._admitted``) admits a plan that
    may run, for the page's plan, the command line's ``--plan-only`` and its group, and
    ``_build`` before the runtime. The reviewer's case: the laptop's profile, 2.0 GiB of
    RSS, 3.2 GiB the process can have, 14 GiB asked, 512² exact. The page planned a
    13,908 MiB peak, and the image was refused at a 3.7 GiB minimum."""

    REQUEST = Request("a cat", 512, 512, 7, 5.5, 14.0)

    def answers(self, engine, request=REQUEST):
        """What each path says: ("plan", plan) or ("refused", reason, needs)."""
        from zimage_consumer import server
        from zimage_consumer import __main__ as cli
        from argparse import Namespace
        from contextlib import redirect_stdout
        import io
        found = {}
        app = server.App.__new__(server.App)
        app.engine = engine
        page = app.plan({"prompt": request.prompt, "width": request.width, "height": request.height,
                         "seed": request.seed, "vram_gib": request.vram_gib, "ram_gib": request.ram_gib,
                         "mode": request.mode})
        found["page"] = ("plan", page["memory"]) if page["ok"] else ("refused", page["reason"])
        found["minimum"] = page["minimum"]
        printed = io.StringIO()
        args = Namespace(image=None, strength=0.6, prompt=[request.prompt], prompt_file=None, vram=request.vram_gib, ram=request.ram_gib,
                         mode=request.mode, size=(request.width, request.height), seed=[request.seed], group=None,
                         plan_only=True, out=Path("."))
        engine.defaults = lambda: {"vram_gib": 5.5, "ram_gib": 6.0}
        with mock.patch.object(cli, "_engine", lambda args: engine), redirect_stdout(printed):
            try:
                cli.generate(args)
                found["command line"] = ("plan", printed.getvalue())
            except SystemExit as stopped:
                found["command line"] = ("refused", str(stopped).removeprefix("does not fit: "))
        try:
            found["group"] = ("plan", engine.group_size([request, replace(request, prompt="a dog")]))
        except budget.Infeasible as refused:
            found["group"] = ("refused", refused.reason)
        outcome, events = self.run_gate(engine, [request])
        found["image"] = ("plan", self.builds[0]["plan"]) if outcome == "built" else ("refused", self.refused.reason)
        return found

    def test_the_reviewers_case_is_refused_everywhere_with_one_reason(self):
        engine = self.engine(2.0, room=3.2)
        found = self.answers(engine)
        for path in ("page", "command line", "group", "image"):
            with self.subTest(path):
                self.assertEqual(found[path][0], "refused")
                self.assertIn("3.2 GiB are free for this process now", found[path][1])
        self.assertEqual(len({found[path][1] for path in ("page", "command line", "group", "image")}), 1)
        # The least RAM the page shows is the probe's (hypothetical budgets, apart): 3.7 GiB.
        self.assertAlmostEqual(found["minimum"]["ram"], 3.7, delta=0.15)

    def test_a_budget_above_the_room_is_planned_at_it_everywhere(self):
        engine = self.engine(2.0, room=4.5)
        found = self.answers(engine)
        image = found["image"][1]
        self.assertEqual(found["page"], ("plan", summarize_memory(image)))
        self.assertIn(budget.format_plan(image), found["command line"][1])
        self.assertEqual(found["group"][0], "plan")
        self.assertLessEqual(image["memory"]["ram_peak_MiB"] * MiB + budget.RAM_MARGIN, 4.5 * GiB)

    def refusing_the_vram(self, engine, reason="VRAM: 5.5 GiB is not enough at this RAM cache (test)",
                          needs=None):
        """``plan_budgets`` refusing every plan at 5.5 GiB of VRAM (as a smaller RAM cache
        that streams more can): the request's own budgets, and ``App.minimum``'s RAM probe,
        which goes on to its next probe."""
        real = engine.plan_budgets
        needs = needs or {"vram_GiB": 6.5}

        def plan_budgets(requests, **kwargs):
            if requests[0].vram_gib == 5.5:
                raise budget.Infeasible(reason, dict(needs))
            return real(requests, **kwargs)

        engine.plan_budgets = plan_budgets
        return reason

    def test_a_refusal_after_the_ram_was_lowered_says_so_everywhere(self):
        # A review of the merged fixes of external review 7: lowered to the room, then
        # refused for the VRAM, the refusal said only the VRAM's reason.
        engine = self.engine(2.0, room=4.5)
        reason = self.refusing_the_vram(engine)
        found = self.answers(engine)
        for path in ("page", "command line", "group", "image"):
            with self.subTest(path):
                self.assertEqual(found[path][0], "refused")
                self.assertIn("4.5 GiB are free for this process now", found[path][1])
                self.assertIn("planned at 4.5 GiB", found[path][1])
                self.assertIn(reason, found[path][1])
        self.assertEqual(self.refused.needs["vram_GiB"], 6.5)
        self.assertEqual(self.refused.needs["ram_free_GiB"], 4.5)

    def test_a_refusal_for_something_else_keeps_its_reason(self):
        # Not about memory (a ConvRot group, the models): the RAM lowered is not its reason.
        engine = self.engine(2.0, room=4.5)
        reason = self.refusing_the_vram(engine, "one image at a time with ConvRot (test)", {"images": 1})
        found = self.answers(engine)
        for path in ("page", "command line", "group", "image"):
            with self.subTest(path):
                self.assertEqual(found[path], ("refused", reason))

    def test_a_refusal_with_room_says_only_its_reason(self):
        engine = self.engine(2.0)  # the RAM asked is there: nothing lowered
        reason = self.refusing_the_vram(engine)
        found = self.answers(engine)
        for path in ("page", "command line", "group", "image"):
            with self.subTest(path):
                self.assertEqual(found[path], ("refused", reason))

    def test_the_vram_free_now_refuses_everywhere(self):
        engine = self.engine(2.0, vram_free=3.0)
        found = self.answers(engine)
        for path in ("page", "command line", "group", "image"):
            with self.subTest(path):
                self.assertEqual(found[path][0], "refused")
                self.assertIn("3.0 GiB of the GPU are free", found[path][1])

    def test_plan_only_shows_the_first_group_that_runs(self):
        # Five images, groups of at most four: the run's first group is three (4 and 1
        # are not as even as 3 and 2), and --plan-only plans those three.
        from zimage_consumer import __main__ as cli
        from argparse import Namespace
        from contextlib import redirect_stdout
        import io
        engine = self.engine(2.0)
        planned, ran = [], []
        engine.group_size = lambda requests, max_group: 4
        real = engine.plan_group
        engine.plan_group = lambda requests, **k: planned.append(len(requests)) or real(requests, **k)

        def generate_group(chunk, progress):
            ran.append(len(chunk))
            raise SystemExit("stop")

        engine.generate_group = generate_group
        engine.defaults = lambda: {"vram_gib": 5.5, "ram_gib": 6.0}
        for plan_only in (True, False):
            args = Namespace(image=None, strength=0.6, prompt=["a cat"], prompt_file=None, vram=5.5, ram=8.0, mode="exact", size=(512, 512),
                             seed=[1, 2, 3, 4, 5], group=None, plan_only=plan_only, out=Path("."))
            with mock.patch.object(cli, "_engine", lambda args: engine), redirect_stdout(io.StringIO()):
                try:
                    cli.generate(args)
                except SystemExit:
                    pass
        self.assertEqual(planned, [3])
        self.assertEqual(ran, [3])


def summarize_memory(plan):
    from zimage_consumer import server
    return server.summarize(plan)["memory"]


class GraphRuntime:
    """A ConvRot runtime whose first block call loads the graph (``blocks.graph_loaded``,
    as the inductor's return sets it; the RSS grows by ``libraries`` and ``graph`` GiB) and
    whose first step is cancelled."""

    text_encoder = transformer = mock.Mock()

    def __init__(self, rss, blocks, libraries, graph):
        self.rss, self.blocks, self.libraries, self.graph = rss, blocks, libraries, graph
        self.pipeline = self
        self.engine = SimpleNamespace(cache_bytes=0)
        self.ram_cache_bytes = 0
        self.closed = False

    def __call__(self, callback_on_step_end=None, **kwargs):
        if not self.blocks.graph_loaded:
            self.rss[0] += self.graph
            self.blocks.graph_loaded = True
        self.blocks.calls += 1
        self.rss[0] += self.libraries
        callback_on_step_end(self, 0, None, {})

    def generate_group(self, prompts, jobs):
        return [job(self) for job in jobs]

    def abort(self):
        pass

    def close(self):
        self.closed = True

    def configure_cache(self, ram_cache_bytes, dit_cache_blocks):
        pass

    def cached_units(self):
        return set()


class CancelledFirstConvRotImage(GateCase):
    """External review 7, P2-4: a first ConvRot image cancelled after its first block call
    loaded the graph records no compiled key (only an image that ends does), and its graph
    was credited as reusable RAM: 0.41 GiB credited, nothing held after a switch to exact.
    Whether the graph is loaded is a fact of its own (``_graph_loaded``), apart from
    whether the image ended and from whether its growth was measured."""

    STAGING, LIBRARIES, GRAPH = 0.385, 0.6, 0.41

    def cancelled(self):
        # One image: a group never runs ConvRot (it plans FP8, bf16 and the tiled decode).
        engine = self.engine(START / GiB, performance=True, vram_free=6.0)
        engine.compiled_keys = set()
        blocks = SimpleNamespace(calls=0, graph_loaded=False)
        engine.blocks = blocks
        rss = self.rss

        def build(plan, request):
            self.assertEqual(plan["profile"]["dit"], "convrot")
            engine.runtime = GraphRuntime(rss, blocks, self.LIBRARIES, self.GRAPH)  # the first image's, cancelled
            engine.loaded = {"dit": "convrot", "text": plan["profile"]["text"]}
            rss[0] += self.STAGING
            return 0.0

        recording, engine._runtime_for = engine._runtime_for, build
        request = Request("a dog", 512, 512, 7, 4.0, 14.0, "performance")
        with mock.patch.object(engine_module, "generator", lambda seed: None):
            with self.assertRaises(engine_module.Cancelled):
                engine.generate(request, cancel=lambda: True)
        engine._runtime_for = recording  # the next build is recorded (``self.builds``)
        return engine

    def test_the_graph_is_not_credited_and_is_held_after_a_switch(self):
        engine = self.cancelled()
        self.assertNotIn(budget.COMPILED_GRAPH, engine.compiled_keys)  # nothing recorded
        self.assertTrue(engine._graph_loaded())
        graph = budget.WARM_UP_RAM / GiB
        self.assertAlmostEqual(engine.credit / GiB, self.STAGING + self.LIBRARIES + self.GRAPH - graph,
                               delta=0.005)
        # The switch to exact: the runtime closed, its staging given back.
        engine.runtime.engine.cache_bytes = 0
        engine.runtime.close = lambda: self.rss.__setitem__(0, self.rss[0] - self.STAGING)
        with mock.patch("torch.cuda.empty_cache", lambda: None):
            outcome, _ = self.run_gate(engine, [Request("a cat", 512, 512, 7, 5.5, 14.0)])
        self.assertEqual(outcome, "built")
        plan = self.builds[-1]["plan"]
        self.assertEqual(plan["profile"]["dit"], "bf16")
        self.assertGreaterEqual(plan["memory"]["held_MiB"], self.GRAPH * 1024 - 5)  # the graph is held

    def test_the_next_convrot_runtime_does_not_take_the_graph_again(self):
        # The graph stays loaded in the process: a later runtime's first image does not
        # load it, and its growth is not reduced by it a second time.
        engine = self.cancelled()
        rss = self.rss
        engine.runtime.close = lambda: rss.__setitem__(0, rss[0] - self.STAGING)
        with mock.patch("torch.cuda.empty_cache", lambda: None):
            engine.drop_runtime()
        before = engine.credit

        def build(plan, request):
            self.assertEqual(plan["profile"]["dit"], "convrot")
            engine.runtime = GraphRuntime(rss, engine.blocks, 0.0, 0.0)
            engine.loaded = {"dit": plan["profile"]["dit"], "text": plan["profile"]["text"]}
            rss[0] += self.STAGING
            return 0.0

        engine._runtime_for = build
        engine._build([Request("a cat", 512, 512, 7, 4.0, 14.0, "performance")], lambda event: None)
        self.assertFalse(engine.built["graph"])
        rss[0] += 0.2  # what its first image brings
        engine._grow(first_image=True)
        self.assertAlmostEqual(engine.credit / GiB, before / GiB + self.STAGING + 0.2, delta=0.005)

    def warm_up_failing(self, loads):
        """The warm-up at start, its call out of memory: after the inductor returned the
        graph (``loads``: its RAM taken, ``graph_loaded`` set) or before."""
        import torch
        from zimage_consumer import precompile
        engine = self.engine(START / GiB, performance=True, vram_free=6.0)
        engine.compiled_keys = set()
        rss = self.rss
        blocks = SimpleNamespace(calls=0, graph_loaded=False)

        def warm(call):
            if loads:
                rss[0] += self.GRAPH
                blocks.graph_loaded = True
            raise torch.OutOfMemoryError("CUDA out of memory (test)")

        blocks.warm = warm
        engine.blocks = blocks
        engine.compiled_blocks = lambda: blocks
        engine._admit_warm_up = lambda call: None
        engine.compile_dir = Path("compile")
        with mock.patch.object(precompile, "recorded_call", lambda compile_dir: {"inputs": []}), \
                mock.patch("torch.cuda.empty_cache", lambda: None):
            self.assertEqual(engine.warm_compiled()["state"], "failed")
        self.assertNotIn(budget.COMPILED_GRAPH, engine.compiled_keys)  # nothing recorded
        return engine

    def first_convrot_image(self, engine):
        """A ConvRot runtime built, its first image bringing 0.2 GiB and the graph if it is
        not loaded; returns the credit it brought, in GiB."""
        rss = self.rss
        before = engine.credit

        def build(plan, request):
            self.assertEqual(plan["profile"]["dit"], "convrot")
            engine.runtime = GraphRuntime(rss, engine.blocks, 0.0, self.GRAPH)
            engine.loaded = {"dit": plan["profile"]["dit"], "text": plan["profile"]["text"]}
            rss[0] += self.STAGING
            return 0.0

        engine._runtime_for = build
        plan, sampler, _ = engine._build([Request("a cat", 512, 512, 7, 4.0, 14.0, "performance")],
                                         lambda event: None)
        sampler.stop()
        self.assertIn(budget.COMPILED_GRAPH, plan["compile"])  # priced again: the safe side
        engine.runtime(callback_on_step_end=lambda *a: None)  # its first block call
        rss[0] += 0.2
        engine._grow(first_image=True)
        return (engine.credit - before) / GiB

    def test_a_warm_up_that_failed_after_the_load_is_not_taken_twice(self):
        # A review of the merged fixes of external review 7: a warm-up that failed after
        # the graph loaded left no fact of it, so the next first image's growth, which
        # did not load it, was lowered by it a second time.
        engine = self.warm_up_failing(loads=True)
        self.assertTrue(engine._graph_loaded())
        credit = self.first_convrot_image(engine)
        self.assertFalse(engine.built["graph"])
        self.assertAlmostEqual(credit, self.STAGING + 0.2, delta=0.005)

    def test_a_warm_up_that_failed_before_the_load_leaves_it_to_the_image(self):
        engine = self.warm_up_failing(loads=False)
        self.assertFalse(engine._graph_loaded())
        credit = self.first_convrot_image(engine)
        self.assertTrue(engine.built["graph"])
        # The image loaded the graph: its growth gives up the graph's RAM, not credited.
        graph = budget.WARM_UP_RAM / GiB
        self.assertAlmostEqual(credit, max(0.0, self.STAGING + 0.2 + self.GRAPH - graph), delta=0.005)


class TrackedStaging:
    """``streaming.Engine`` as the runtime makes it: its pinned staging, closed or not."""

    made = []

    def __init__(self, max_host_bytes, io="direct", staging_count=2, cache_plan=()):
        self.closes = 0
        self.cache = {}
        TrackedStaging.made.append(self)

    def set_cache_plan(self, names):
        pass

    def close(self):
        self.closes += 1


class AbortThatFails(GateCase):
    """A cancel whose ``runtime.abort()`` raises: the runtime is not kept, and its first
    image's growth is not credited later (a fresh review of external review 7's fixes: the
    measure was skipped, so the next image's end credited what arrived meanwhile)."""

    def test_the_runtime_is_dropped_and_credits_nothing(self):
        for count in (1, 2):
            with self.subTest(images=count):
                engine = self.engine(START / GiB, vram_free=6.0)
                blocks = SimpleNamespace(calls=1, graph_loaded=True)  # no graph to load
                rss = self.rss
                before = engine.credit

                def build(plan, request):
                    runtime = GraphRuntime(rss, blocks, 0.6, 0.0)

                    def abort():
                        raise RuntimeError("abort failed (test)")

                    runtime.abort = abort
                    engine.runtime = runtime
                    engine.loaded = {"dit": plan["profile"]["dit"], "text": plan["profile"]["text"]}
                    return 0.0

                engine._runtime_for = build
                requests = [Request(f"prompt {i}", 512, 512, 7, 5.5, 14.0) for i in range(count)]
                with mock.patch.object(engine_module, "generator", lambda seed: None), \
                        mock.patch("torch.cuda.empty_cache", lambda: None):
                    with self.assertRaises(RuntimeError):
                        if count == 1:
                            engine.generate(requests[0], cancel=lambda: True)
                        else:
                            engine.generate_group(requests, cancel=lambda: True)
                self.assertIsNone(engine.runtime)
                self.assertIsNone(engine.built)
                self.assertEqual(engine.credit, before)


class StagingEngineRollback(unittest.TestCase):
    """``streaming.Engine`` pins its staging first: a failure after that (the copy stream)
    unpins it before it raises, since nothing else holds it yet."""

    def test_the_staging_is_unpinned_when_the_stream_fails(self):
        from zimage_consumer import streaming
        closed = []
        pool = SimpleNamespace(close=lambda: closed.append(True))
        with mock.patch.object(streaming, "Reader", lambda io: object()), \
                mock.patch.object(streaming, "HostPool", lambda *a: pool), \
                mock.patch.object(streaming.torch.cuda, "Stream", side_effect=RuntimeError("no stream (test)")):
            with self.assertRaises(RuntimeError):
                streaming.Engine(MiB)
        self.assertEqual(closed, [True])


class ConstructorRollback(GateCase):
    """External review 7, P2-5: ``ConsumerRuntime(...)`` pins its staging buffers, then
    can fail (an unreadable scheduler file): it raised before it was assigned, so
    nothing could close it, and the pinned buffers stayed. The constructor closes what it
    made, whatever step fails after its first resource."""

    STEPS = ("text encoder", "staging", "step cache", "tokenizer", "scheduler", "pipeline")

    def runtime_patches(self, failing):
        import contextlib
        import torch
        from zimage_consumer import runtime as runtime_module
        unit = SimpleNamespace(decodes=None, host_bytes=MiB, name="unit")

        def fail(step):
            def raising(*args, **kwargs):
                raise OSError(f"{step} failed (test)")
            return raising

        def text(self):
            if failing == "text encoder":
                raise OSError("text encoder failed (test)")
            self.text_units, self.text_encoder = [unit], object()

        def transformer(self):
            self.dit_step_units, self.refiner_units, self.dit_base, self.transformer = [unit], [], unit, object()

        def vae(self):
            self.vae_unit, self.vae_encoder_unit, self.vae = unit, unit, object()

        real_empty = torch.empty
        patches = [
            mock.patch.object(torch.cuda, "init", lambda: None),
            mock.patch.object(torch, "empty", lambda *a, device=None, **k: real_empty(*a, **k)),
            mock.patch.object(torch.cuda, "mem_get_info", lambda *a: (5 * GiB, 6 * GiB)),
            mock.patch.object(torch.cuda, "memory_reserved", lambda *a: 0),
            mock.patch.object(torch.cuda, "set_per_process_memory_fraction", lambda *a: None),
            mock.patch.object(torch.cuda, "synchronize", lambda *a: None),
            mock.patch.object(torch.cuda, "empty_cache", lambda: None),
            mock.patch.object(runtime_module, "enable_expandable_segments", lambda: None),
            mock.patch.object(runtime_module.ConsumerRuntime, "_build_text_encoder", text),
            mock.patch.object(runtime_module.ConsumerRuntime, "_build_transformer", transformer),
            mock.patch.object(runtime_module.ConsumerRuntime, "_build_vae", vae),
            mock.patch.object(runtime_module.ConsumerRuntime, "_plan_cache", lambda self: []),
            mock.patch.object(runtime_module, "Engine", fail("staging") if failing == "staging" else TrackedStaging),
            mock.patch.object(runtime_module.ConsumerRuntime, "set_step_cache", fail("step cache")),
            mock.patch.object(runtime_module.Qwen2Tokenizer, "from_pretrained",
                              fail("tokenizer") if failing == "tokenizer" else (lambda *a, **k: object())),
            mock.patch.object(runtime_module.FlowMatchEulerDiscreteScheduler, "from_pretrained",
                              fail("scheduler") if failing == "scheduler" else (lambda *a, **k: object())),
            mock.patch.object(runtime_module, "ConsumerZImagePipeline",
                              fail("pipeline") if failing == "pipeline" else mock.Mock()),
        ]
        stack = contextlib.ExitStack()
        for patch in patches:
            stack.enter_context(patch)
        return stack

    def test_every_failure_after_the_staging_closes_it(self):
        from zimage_consumer.runtime import ConsumerRuntime
        for failing in self.STEPS:
            with self.subTest(failing):
                TrackedStaging.made = []
                with self.runtime_patches(failing), self.assertRaises(OSError) as failed:
                    ConsumerRuntime(Path("snap"), step_cache=(3,) if failing == "step cache" else None)
                self.assertIn(failing, str(failed.exception))  # its own error, not the rollback's
                made = TrackedStaging.made
                self.assertEqual(len(made), 0 if failing in ("text encoder", "staging") else 1)
                self.assertTrue(all(staging.closes == 1 for staging in made))

    def test_the_engines_build_leaves_nothing_pinned(self):
        # Through the gate, with the real _runtime_for: the error reaches the caller, no
        # runtime is kept, and the staging the constructor pinned is closed once.
        engine = self.engine(3.0)
        del engine._runtime_for  # the real one
        engine.snapshot = Path("snap")
        TrackedStaging.made = []
        with self.runtime_patches("scheduler"), self.assertRaises(OSError):
            engine._generate(Request("a cat", 512, 512, 7, 5.5, 6.0), lambda event: None, None)
        self.assertIsNone(engine.runtime)
        self.assertEqual([staging.closes for staging in TrackedStaging.made], [1])
        self.assertEqual(engine.credit, 0)


class StartWithTheContext(unittest.TestCase):
    """External review 7, P2-6: on Linux ``DeviceView`` makes no CUDA context, so the start
    (``start_rss``) was measured before it, and the context's RSS came with the first
    runtime and was counted as held. A real engine makes the context before measuring;
    the planner's preview (no ``__init__``) still makes none (``Held``)."""

    def test_the_context_comes_before_the_start(self):
        order, engine = constructed()
        self.assertEqual(order[:3], ["init", "context", "measured"])
        self.assertEqual(engine.start_rss, int(1.5 * GiB))
        with rss_at(1.5 + 0.1), mock.patch.object(engine_module, "release_host_memory", lambda: None):
            self.assertEqual(engine.held_extra(), (0, ""))  # the context is not held

    def test_the_decoder_is_prepared_after_the_start_and_offered(self):
        order, engine = constructed()
        self.assertEqual(order[-1], "decoder")
        self.assertIsNotNone(engine.lossless)
        self.assertIsNone(engine.lossless_pending)


if __name__ == "__main__":
    unittest.main()
