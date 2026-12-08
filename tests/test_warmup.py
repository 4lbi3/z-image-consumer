"""The warm-up at start (docs/performance.md#the-warm-up-at-start): the engine records
the compiled call of its first ConvRot image in graphs.json, and a later process calls the
graph once with inputs laid out as it, before any image. On the CPU, with the blocks faked
(tests/test_compiled.py checks the graph's guards with inductor stubbed)."""

import json
from types import SimpleNamespace
from pathlib import Path
import shutil
import tempfile
import threading
import time
import unittest
from unittest import mock

from zimage_consumer import budget, precompile
from zimage_consumer.engine import Engine
from zimage_consumer.server import App

from tests.test_precompile import VERSIONS, versions

CALL = {"heads": 30, "eps": 1e-05, "qk_eps": 1e-05, "mode": "w8a8", "dynamic": True,
        "inputs": [{"shape": [1, 4096, 3840], "stride": [15728640, 3840, 1], "dtype": "bfloat16", "device": "cuda",
                    "parameter": False, "requires_grad": False, "inference": True}, None]}


class FakeBlocks:
    def __init__(self, fail=None, hold=None, keys=()):
        self.fail, self.hold = fail, hold
        self.warmed = []
        self.spec = None
        self.cache_keys = list(keys)  # CompiledBlocks.cache_keys: its graph's keys in the inductor's cache

    def warm(self, call):
        self.warmed.append(call)
        if self.hold is not None:
            self.hold.wait(10)
        if self.fail:
            raise RuntimeError(self.fail)
        return 1


def engine_at(directory, blocks=None, convrot=True, allowed=("bf16", "convrot")):
    engine = Engine.__new__(Engine)
    engine.compile_dir = Path(directory)
    engine.convrot = object() if convrot else None
    engine.allowed = {"dit": set(allowed), "text": {"bf16"}}
    engine.convrot_error = None
    engine.compiled_keys = set()
    engine.blocks = blocks
    engine.compiled_blocks = lambda: engine.blocks
    engine.lock = threading.Lock()
    engine._admit_warm_up = lambda call: None  # admitted: its check is tests.test_held_ram.WarmUpGate
    return engine


KEY = "zic-warm-key"  # the graph's cache key in the tests' inductor cache


class Base(unittest.TestCase):
    def setUp(self):
        from tests.test_precompile import own_cache
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, True)
        for patch in versions():
            patch.start()
            self.addCleanup(patch.stop)
        own_cache(self, self.dir)
        self.graph_file()

    def graph_file(self):
        """The graph's file in this test's inductor cache, under its key ``KEY``."""
        entry = precompile.inductor_dir(self.dir) / "aotautograd" / KEY / "entry"
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.write_bytes(b"cached")

    def write(self, **record):
        # With this process's inductor cache and the graph's key and file in it
        # (precompile.environment), as the engine writes it.
        record = {**precompile.environment(self.dir, [KEY]), **record}
        (self.dir / precompile.GRAPHS).write_text(json.dumps(record), encoding="utf-8")

    def read(self):
        return json.loads((self.dir / precompile.GRAPHS).read_text(encoding="utf-8"))


class Record(Base):
    def test_the_first_image_records_its_call(self):
        engine = engine_at(self.dir, FakeBlocks(keys=[KEY]))
        engine.blocks.spec = CALL
        engine._remember_compiled({budget.COMPILED_GRAPH})
        self.assertEqual(self.read()["call"], CALL)
        self.assertEqual(precompile.recorded_call(self.dir), CALL)

    def test_a_graph_compiled_before_the_warm_up_gets_its_call_at_the_next_image(self):
        # The upgrade: graphs.json lists the graph (an earlier compile) but no call.
        self.write(**VERSIONS, graphs=[budget.COMPILED_GRAPH])
        engine = engine_at(self.dir, FakeBlocks())
        engine.compiled_keys = {budget.COMPILED_GRAPH}
        engine.blocks.spec = CALL
        engine._remember_compiled({budget.COMPILED_GRAPH})  # nothing new compiled
        self.assertEqual(self.read()["call"], CALL)
        self.assertEqual(self.read()["graphs"], [budget.COMPILED_GRAPH])

    def test_a_call_that_could_not_be_read_is_not_written(self):
        engine = engine_at(self.dir, FakeBlocks())
        engine.blocks.spec = False  # CompiledBlocks could not describe its first call
        engine._remember_compiled({budget.COMPILED_GRAPH})
        self.assertNotIn("call", self.read())
        self.assertIsNone(precompile.recorded_call(self.dir))

    def test_a_call_for_other_versions_or_graphs_is_not_used(self):
        self.write(**{**VERSIONS, "triton": "3.8.0"}, graphs=[budget.COMPILED_GRAPH], call=CALL)
        self.assertIsNone(precompile.recorded_call(self.dir))
        self.write(**VERSIONS, graphs=[4096, 4160], call=CALL)  # 0.2.0's static graphs
        self.assertIsNone(precompile.recorded_call(self.dir))
        self.write(**VERSIONS, graphs=[budget.COMPILED_GRAPH], call={"inputs": "?"})
        self.assertIsNone(precompile.recorded_call(self.dir))
        self.write(**VERSIONS, graphs=[budget.COMPILED_GRAPH])
        self.assertIsNone(precompile.recorded_call(self.dir))


class Warm(Base):
    def setUp(self):
        super().setUp()
        self.write(**VERSIONS, graphs=[budget.COMPILED_GRAPH], call=CALL)

    def test_the_graph_is_warmed_and_the_planner_prices_no_start(self):
        engine = engine_at(self.dir, FakeBlocks())
        state = engine.warm_compiled()
        self.assertEqual(state["state"], "warm")
        self.assertEqual(state["graphs"], 1)
        self.assertEqual(engine.blocks.warmed, [CALL])
        self.assertIn(budget.COMPILED_GRAPH, engine.compiled_keys)
        # What the plan is given (Engine._plan_options): the graph as this process's.
        options = Engine._plan_options.__get__(engine)
        with mock.patch.object(Engine, "caption_tokens", lambda self, prompt: 64), \
                mock.patch.object(Engine, "_lossless", lambda self: None), \
                mock.patch.object(Engine, "compiled_cached", lambda self: {budget.COMPILED_GRAPH}):
            engine.runtime, engine.prompt_cache, engine.encoded, engine.cached_now = None, (16, None), {}, set()
            engine.fp8 = None
            request = mock.Mock(mode="performance", prompt="a cat")
            self.assertEqual(options([request], True)["compiled"], {budget.COMPILED_GRAPH})

    def test_nothing_to_warm(self):
        for engine, reason in ((engine_at(self.dir, FakeBlocks(), convrot=False), "offered"),
                               (engine_at(self.dir, FakeBlocks(), allowed=("bf16",)), "offered")):
            self.assertEqual(engine.warm_compiled()["state"], "off")
            self.assertIn(reason, engine.warm_state["reason"])
            self.assertEqual(engine.blocks.warmed, [])
        failed = engine_at(self.dir, FakeBlocks())
        failed.convrot_error = "RuntimeError: Triton"
        self.assertEqual(failed.warm_compiled()["state"], "off")
        self.write(**VERSIONS, graphs=[budget.COMPILED_GRAPH])  # compiled before the warm-up existed
        engine = engine_at(self.dir, FakeBlocks())
        self.assertEqual(engine.warm_compiled()["state"], "off")
        self.assertEqual(engine.blocks.warmed, [])
        self.assertEqual(engine.compiled_keys, set())

    def test_a_failed_warm_up_leaves_the_first_image_to_load_the_graph(self):
        engine = engine_at(self.dir, FakeBlocks(fail="guard mismatch"))
        state = engine.warm_compiled()
        self.assertEqual(state["state"], "failed")
        self.assertIn("guard mismatch", state["error"])
        self.assertEqual(engine.compiled_keys, set())  # the planner still prices the load
        self.assertFalse(engine.lock.locked())

    def test_an_image_asked_for_meanwhile_waits_for_it(self):
        hold = threading.Event()
        engine = engine_at(self.dir, FakeBlocks(hold=hold))
        seen = []
        warming = threading.Thread(target=engine.warm_compiled, kwargs={"on_change": lambda: seen.append(
            engine.warm_state["state"])})
        warming.start()
        deadline = time.monotonic() + 5
        while not seen and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(seen, ["warming"])
        self.assertFalse(engine.lock.acquire(timeout=0.2))  # generate takes this lock
        hold.set()
        self.assertTrue(engine.lock.acquire(timeout=5))
        engine.lock.release()
        warming.join(5)
        self.assertEqual(engine.warm_state["state"], "warm")

    def test_an_image_that_took_the_lock_first_leaves_nothing_to_warm(self):
        engine = engine_at(self.dir, FakeBlocks())
        engine.lock.acquire()
        warming = threading.Thread(target=engine.warm_compiled)
        warming.start()
        time.sleep(0.1)
        engine.compiled_keys.add(budget.COMPILED_GRAPH)  # the image loaded the graph itself
        engine.lock.release()
        warming.join(5)
        self.assertEqual(engine.blocks.warmed, [])
        self.assertEqual(engine.warm_state["state"], "warm")


class ServerEngine:
    machine = mock.Mock(name="machine")
    fp8 = None

    def __init__(self):
        self.hold = threading.Event()
        self.warm_state = {"state": "off"}
        self.phases = []
        self.generated = []

    def defaults(self):
        return {"vram_gib": 5.0, "ram_gib": 8.0}

    def warm(self):
        pass

    def warm_compiled(self, on_change=None):
        self.warm_state = {"state": "warming"}
        on_change()
        self.hold.wait(10)
        self.warm_state = {"state": "warm"}
        return self.warm_state

    def generate(self, request, progress, cancel):
        self.generated.append((request, self.warm_state["state"]))
        raise budget.Infeasible("not here", {})


class Server(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_the_page_is_told_while_it_warms_up_and_a_job_waits_in_the_queue(self):
        # Through App.submit, as the page does: the worker takes the GPU lock before it
        # takes a job, and the warm-up holds that lock, so the job stays queued until the
        # warm-up ends, then runs once (0.2.0's external review 5: this test called
        # App._run during the warm-up, a state the worker never reaches).
        engine = ServerEngine()
        app = App(engine, self.tmp)
        deadline = time.monotonic() + 10
        while not app.state()["warming"] and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(app.state()["warming"])
        self.assertTrue(app.ready)  # the planner warmed first: the page can plan meanwhile
        job = app.submit({"prompt": "a cat", "width": 512, "height": 512, "seed": 1, "vram_gib": 4.0,
                          "ram_gib": 6.0})
        time.sleep(0.5)  # time enough for the worker to take it, were it not waiting
        state = app.state()
        self.assertTrue(state["warming"])
        self.assertIsNone(state["current"])
        self.assertEqual([(j["id"], j["status"]) for j in state["queue"]], [(job, "queued")])
        self.assertEqual(engine.generated, [])
        engine.hold.set()
        while not app.state()["recent"] and time.monotonic() < deadline:
            time.sleep(0.01)
        state = app.state()
        self.assertFalse(state["warming"])
        self.assertEqual([(j["id"], j["status"]) for j in state["recent"]], [(job, "refused")])
        self.assertEqual(state["queue"], [])
        self.assertEqual(len(engine.generated), 1)
        self.assertEqual(engine.generated[0][1], "warm")  # it ran after the warm-up, not during it

    def test_a_warm_up_that_raises_does_not_stop_the_server(self):
        engine = ServerEngine()
        engine.warm_compiled = mock.Mock(side_effect=RuntimeError("no GPU"))
        with mock.patch("zimage_consumer.server.traceback.print_exc") as printed:
            app = App(engine, self.tmp)
            deadline = time.monotonic() + 5
            while not printed.called and time.monotonic() < deadline:
                time.sleep(0.01)
        self.assertTrue(printed.called)
        self.assertTrue(app.ready)
        self.assertFalse(app.state()["warming"])


if __name__ == "__main__":
    unittest.main()


class CompileRecordsTheCall(unittest.TestCase):
    """``models compile`` (zimage_consumer.precompile.run) is done already only when an
    earlier compile finished (``precompile.state``): after an upgrade from a build that
    recorded no call, it runs its image again, which records the call, so the next start
    warms up."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, True)
        for patch in versions():
            patch.start()
            self.addCleanup(patch.stop)
        from tests.test_precompile import own_cache
        own_cache(self, self.dir)

    def run_with(self, record):
        from tests.test_precompile import complete
        if record is not None:
            (self.dir / precompile.GRAPHS).write_text(json.dumps(complete(self.dir, **record)), encoding="utf-8")
        events, planned = [], []
        directory = self.dir

        class FakeEngine:
            convrot, compile_dir, allowed = object(), directory, {"dit": {"convrot"}}

            def __init__(self, snapshot, profile):
                pass

            def triton_ready(self):
                return True

            def compiled_cached(self):
                return precompile.cached_graphs(directory)

            def defaults(self):
                planned.append("defaults")
                raise RuntimeError("stop: the image would run")

        with mock.patch("zimage_consumer.engine.Engine", FakeEngine):
            try:
                status = precompile.run("snapshot", "profile", events.append)
            except RuntimeError:
                status = None
        return status, events, planned

    def test_a_finished_compile_is_done_already(self):
        status, events, planned = self.run_with({})
        self.assertEqual(status, 0)
        self.assertTrue(events[-1].get("already"))
        self.assertEqual(planned, [])

    def test_without_the_call_the_image_runs_again(self):
        status, events, planned = self.run_with({"call": None})
        self.assertEqual(planned, ["defaults"])
        self.assertFalse(any(e.get("already") for e in events))

    def test_without_its_check_the_image_runs_again(self):
        status, events, planned = self.run_with({"validated": None})
        self.assertEqual(planned, ["defaults"])


class FirstBuildPriced(unittest.TestCase):
    """The first image after a warm-up was planned 3 s slower than it ran on the laptop
    (21.1 s against 18.0 s): no graph start was priced, but the runtime's first build was
    priced as a rebuild with other weights (``rebuild_s``, 3 s) where it takes 0.7-1.2 s.
    The first build now costs ``Machine.build_s``."""

    def plan(self, runtime, loaded, mode):
        from tests.test_held_ram import make_engine
        from zimage_consumer.engine import Request
        engine = make_engine()
        engine.runtime, engine.loaded = runtime, loaded
        return engine.plan(Request("a cat", 1024, 1024, 7, 5.5, 8.0, mode))

    def test_the_first_build(self):
        plan = self.plan(None, None, "exact")
        from tests.synthetic import laptop
        self.assertEqual(plan["seconds"]["rebuild"], laptop().build_s)
        self.assertLess(laptop().build_s, laptop().rebuild_s)

    def test_a_rebuild_after_lossy_weights(self):
        from tests.synthetic import laptop
        plan = self.plan(SimpleNamespace(), {"dit": "fp8", "text": "bf16"}, "exact")
        self.assertEqual(plan["seconds"]["rebuild"], laptop().rebuild_s)
