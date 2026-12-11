"""0.2.0's external review 7, the compile and the model manager (docs/release-notes-0.2.0.md),
each fixed as an invariant enforced at one point, and every path to that point tested:

P2-7. A compiled graph is trusted only on positive evidence, read once
      (``precompile.load``), and that evidence now includes the process reading it: the
      inductor's caches on (``caches_off``), the compiler's settings the record was written
      under (``compile_config``), and a call the warm-up can make (``call_problem``). The
      planner, the warm-up, the Models panel, the command line and the compile's "already"
      take the one answer. The graph's keys are those its own thread looked up
      (``cache_keys``).
P2-8. Every ``models install`` (and ``verify``) ends in the compile's readiness
      (``Manager.compile_blockers``), whatever its result: done, failed, cancelled,
      refused, or nothing to do (``NothingToDo``: installed before).
P2-9. Every process the model manager starts is a ``downloads.ProcessTree``: its tools
      (``Manager._run``) and the commands it reads (``downloads.run_helper``: nvidia-smi,
      another Python's pip). The guard ends every process of its group or under it, alive
      tool or not, from /proc or from ``ps``.

On the CPU, with the engine faked; the process trees are real."""

import ast
import contextlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
from types import SimpleNamespace
import unittest
from unittest import mock

from zimage_consumer import budget, downloads, precompile, triton_setup
from zimage_consumer.downloads import Manager, NothingToDo, ProcessTree, Refused, Task

from tests.test_codex_engine import TempDir
from tests.test_ext6_compile import TREE, _alive, grandchild_of, planned_compile_s
from tests.test_precompile import CALL, GPU, complete
from tests.test_warmup import FakeBlocks, engine_at

REPO = Path(__file__).resolve().parents[1]
GRAPH = budget.COMPILED_GRAPH
POSIX = os.name != "nt"
GUARD = REPO / "zimage_consumer" / "process_guard.py"


def without_compiler_settings():
    """The environment without any of the compiler's settings (``CONFIG_PREFIXES``), the
    cache directory kept: what the tests' records are written under."""
    return {name: value for name, value in os.environ.items()
            if not name.startswith(precompile.CONFIG_PREFIXES) or name in precompile.CONFIG_OWN}


# ---- P2-7: what the reading process does with the graph, and the call ------------------

class Readers(TempDir):
    """Every reader's answer for one record and this process: trusted (the graph served from
    the cache: priced as a load, warmed up at start, Compiled, no compile) or not."""

    def setUp(self):
        super().setUp()
        patch = mock.patch.dict(os.environ, without_compiler_settings(), clear=True)
        patch.start()
        self.addCleanup(patch.stop)
        patch = mock.patch.object(precompile, "device", return_value=GPU)
        patch.start()
        self.addCleanup(patch.stop)
        self.entry("aotautograd/k/e")
        self.cold = planned_compile_s(self.dir / "none")
        self.write(complete(self.dir, keys=["k"]))
        self.cached = planned_compile_s(self.dir)
        self.assertLess(self.cached, self.cold)

    def assert_readers(self, trusted, reason=None):
        record, why = precompile.load(self.dir)
        self.assertEqual(record is not None, trusted, why)
        if reason is not None:
            self.assertIn(reason, why or "")
        self.assertAlmostEqual(planned_compile_s(self.dir), self.cached if trusted else self.cold, 2)
        self.assertEqual(precompile.cached_graphs(self.dir), {GRAPH} if trusted else set())
        self.assertEqual(precompile.recorded_call(self.dir), CALL if trusted else None)
        engine = engine_at(self.dir, FakeBlocks())
        self.assertEqual(engine.warm_compiled()["state"], "warm" if trusted else "off")
        self.assertEqual(engine.blocks.warmed, [CALL] if trusted else [])
        state, why = precompile.state_reason(self.dir)
        self.assertEqual(state, "compiled" if trusted else "stale", why)
        manager = Manager(self.dir.parent / (self.dir.name + "-models"))
        with mock.patch.object(type(manager), "compile_dir", property(lambda m: self.dir)):
            self.assertEqual(manager.compile_state()["state"], state)  # the Models panel
        self.assertEqual(compile_says_already(self.dir), trusted)  # models compile
        if not trusted:
            self.assertIsNotNone(precompile.mark(self.dir, {"entries": ["aotautograd/k/e"]}))


def compile_says_already(directory):
    """Whether the compile (``precompile._compile``, ``models compile``'s subprocess) answers
    "already" for ``directory``: it stops at its first step otherwise."""
    events = []
    engine = SimpleNamespace(compile_dir=Path(directory))
    with contextlib.suppress(RuntimeError), \
            mock.patch.object(precompile, "set_validated", side_effect=RuntimeError("compiling")):
        precompile._compile(engine, events.append, False, time.monotonic())
    return any(event.get("already") for event in events)


class CacheSettings(Readers):
    """P2-7b: the record's graph is served only when this process's inductor looks it up in
    its cache, under the keys it was compiled under."""

    SETTINGS = [  # (the environment of the reading process, why it is not trusted)
        ({"TORCH_COMPILE_FORCE_DISABLE_CACHES": "1"}, "caches are disabled"),  # the reviewer's case
        ({"TORCHINDUCTOR_FORCE_DISABLE_CACHES": "true"}, "caches are disabled"),  # any value but "0" is true
        ({"TORCHINDUCTOR_FX_GRAPH_CACHE": "0"}, "FX graph cache is off"),
        ({"TORCHINDUCTOR_FX_GRAPH_CACHE_DEFAULT": "0"}, "FX graph cache is off"),
        ({"TORCHINDUCTOR_AUTOGRAD_CACHE": "0"}, "AOTAutograd cache is off"),
        ({"TORCH_COMPILE_DISABLE": "1"}, "torch.compile is disabled"),
        ({"TORCHINDUCTOR_MAX_AUTOTUNE": "1"}, "settings changed"),  # another key
        ({"TORCHDYNAMO_DYNAMIC_SHAPES": "0"}, "settings changed"),
    ]

    def test_the_settings_of_the_reading_process(self):
        self.assert_readers(True)
        for settings, reason in self.SETTINGS:
            with self.subTest(settings=settings), mock.patch.dict(os.environ, settings):
                self.assert_readers(False, reason)
        for settings in ({"TORCH_COMPILE_FORCE_DISABLE_CACHES": "0"}, {"TORCHINDUCTOR_FX_GRAPH_CACHE": "1"}):
            with self.subTest(settings=settings), mock.patch.dict(os.environ, settings):
                self.assertEqual(precompile.caches_off(), None)  # the caches on, as PyTorch reads it
                self.assert_readers(False, "settings changed")  # ... but not the record's settings

    def test_a_record_written_under_other_settings(self):
        self.write(complete(self.dir, keys=["k"], config={"TORCHINDUCTOR_MAX_AUTOTUNE": "1"}))
        self.assert_readers(False, "TORCHINDUCTOR_MAX_AUTOTUNE")
        with mock.patch.dict(os.environ, {"TORCHINDUCTOR_MAX_AUTOTUNE": "1"}):
            self.assert_readers(True)

    def test_a_record_without_its_settings_is_an_earlier_builds(self):
        record = complete(self.dir, keys=["k"])
        del record["config"]
        self.write(record)
        self.assert_readers(False, "an earlier build")

    def test_the_cache_directory_is_compared_on_its_own(self):
        # TORCHINDUCTOR_CACHE_DIR is set by the engine (and by PyTorch): not a setting.
        self.assertNotIn("TORCHINDUCTOR_CACHE_DIR", precompile.compile_config())
        self.assert_readers(True)

    def test_settings_a_program_made_in_this_process(self):
        # PyTorch's configuration, once loaded here, as it holds it now.
        for module, name, value in (("torch.compiler.config", "force_disable_caches", True),
                                    ("torch._inductor.config", "fx_graph_cache", False),
                                    ("torch._functorch.config", "enable_autograd_cache", False),
                                    ("torch._dynamo.config", "disable", True)):
            with self.subTest(module=module), \
                    mock.patch.dict(sys.modules, {module: SimpleNamespace(**{name: value})}):
                self.assert_readers(False)
        with mock.patch.dict(sys.modules, {"torch._inductor.config": SimpleNamespace()}):
            self.assert_readers(False)  # unreadable: not evidence

    def test_the_records_written_name_the_settings(self):
        with mock.patch.dict(os.environ, {"TORCHINDUCTOR_MAX_AUTOTUNE": "1"}):
            self.assertTrue(precompile.write_record(self.dir, {"graphs": [GRAPH]}, ["k"]))
        self.assertEqual(self.read()["config"], {"TORCHINDUCTOR_MAX_AUTOTUNE": "1"})
        for config in (["x"], {"A": 1}):
            with self.subTest(config=config):
                self.write(complete(self.dir, keys=["k"], config=config))
                self.assert_readers(False, "malformed")


    def test_a_process_without_caches_writes_nothing(self):
        # Its record would serve no process, and replace one that serves the others: the
        # engine's image record (write_record) and the compile both stop before writing.
        before = self.read()
        for settings, reason in self.SETTINGS[:6]:
            with self.subTest(settings=settings), mock.patch.dict(os.environ, settings):
                self.assertFalse(precompile.write_record(self.dir, {"graphs": [GRAPH]}, ["other"]))
                events = []
                with mock.patch.object(precompile, "set_validated") as validated:
                    status = precompile._compile(SimpleNamespace(compile_dir=self.dir), events.append, False,
                                                 time.monotonic())
                self.assertEqual(status, 3)
                validated.assert_not_called()  # the record's mark kept
                self.assertIn(reason, events[-1]["error"])
                self.assertIn("in this process", events[-1]["error"])
                self.assertEqual(self.read(), before)
        self.assert_readers(True)


class CachesAsPyTorchReadsThem(unittest.TestCase):
    """``caches_off`` reads the environment as PyTorch does (``torch.utils._config_module``):
    asked in a process that has not loaded PyTorch, then of PyTorch's own configuration."""

    CODE = textwrap.dedent("""
        import json, sys
        from zimage_consumer import precompile
        before = precompile.caches_off()
        assert "torch" not in sys.modules
        import torch, torch._dynamo.config, torch._inductor.config, torch._functorch.config
        theirs = (torch._dynamo.config.disable or bool(torch.compiler.config.force_disable_caches)
                  or not torch._inductor.config.fx_graph_cache or not torch._functorch.config.enable_autograd_cache)
        print(json.dumps([before is not None, theirs, precompile.caches_off() is not None]))
    """)

    def test_every_setting(self):
        values = ("1", "0", "true", "false", "")
        names = ("TORCH_COMPILE_FORCE_DISABLE_CACHES", "TORCHINDUCTOR_FORCE_DISABLE_CACHES",
                 "TORCHINDUCTOR_FX_GRAPH_CACHE", "TORCHINDUCTOR_FX_GRAPH_CACHE_DEFAULT", "TORCHINDUCTOR_AUTOGRAD_CACHE",
                 "TORCH_COMPILE_DISABLE")
        cases = [{}] + [{name: value} for name in names for value in values]
        cases += [{"TORCHINDUCTOR_FX_GRAPH_CACHE": "1", "TORCHINDUCTOR_FX_GRAPH_CACHE_DEFAULT": "0"},
                  {"TORCHINDUCTOR_FORCE_DISABLE_CACHES": "0", "TORCH_COMPILE_FORCE_DISABLE_CACHES": "1"}]
        base = {name: value for name, value in os.environ.items() if not name.startswith(precompile.CONFIG_PREFIXES)}

        def ask(case):  # a process of its own: PyTorch reads its environment once
            return subprocess.run([sys.executable, "-c", self.CODE], cwd=REPO, env={**base, **case},
                                  capture_output=True, text=True, timeout=600)

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(4) as pool:
            answers = list(pool.map(ask, cases))
        for case, out in zip(cases, answers):
            with self.subTest(case=case):
                self.assertEqual(out.returncode, 0, out.stderr[-2000:])
                ours, theirs, loaded = json.loads(out.stdout.strip().splitlines()[-1])
                self.assertEqual((ours, loaded), (theirs, theirs))


class Calls(Readers):
    """P2-7c: a record whose call the warm-up cannot make is not trusted, by any reader."""

    def malformed(self):
        x = CALL["inputs"][0]
        rest = CALL["inputs"][1:]
        return {
            "no input (the reviewer's case)": {**CALL, "inputs": []},
            "one input short": {**CALL, "inputs": CALL["inputs"][:-1]},
            "one input more": {**CALL, "inputs": CALL["inputs"] + [None]},
            "no x": {**CALL, "inputs": [None, *rest]},
            "x without its token count": {**CALL, "inputs": [{**x, "shape": [4096], "stride": [1]}, *rest]},
            "a stride of another length": {**CALL, "inputs": [{**x, "stride": [1]}, *rest]},
            "a negative size": {**CALL, "inputs": [{**x, "shape": [1, -1, 3840]}, *rest]},
            "a dtype that is not one": {**CALL, "inputs": [{**x, "dtype": "cuda"}, *rest]},
            "another device": {**CALL, "inputs": [{**x, "device": "meta"}, *rest]},
            "a flag that is not one": {**CALL, "inputs": [{**x, "inference": 1}, *rest]},
            "an input that is not a tensor": {**CALL, "inputs": [x, 3, *rest[1:]]},
            "inputs not a list": {**CALL, "inputs": {"0": x}},
            "another mode": {**CALL, "mode": "bf16"},
            "static graphs": {**CALL, "dynamic": False},
            "no heads": {k: v for k, v in CALL.items() if k != "heads"},
            "heads of zero": {**CALL, "heads": 0},
            "eps a string": {**CALL, "eps": "1e-5"},
            "not an object": [CALL],
            # Found by the review of the fix: well formed, and still not a call the warm-up makes.
            "x alone (every other input None)": {**CALL, "inputs": [x, *[None] * (precompile.CALL_INPUTS - 1)]},
            "no modulation input": {**CALL, "inputs": [x, rest[0], rest[1], None, *rest[3:]]},
            "a Linear's weight missing": {**CALL, "inputs": with_input(12, None)},
            "an int8 weight without its scale": {**CALL, "inputs": with_input(13, None)},
            "a bf16 weight with a scale": {**CALL, "inputs": with_input(12, {**CALL["inputs"][12],
                                                                              "dtype": "bfloat16"})},
            "half the outliers": {**CALL, "inputs": with_input(26, CALL["inputs"][12])},
            "a negative stride": {**CALL, "inputs": [{**x, "stride": [-1, 3840, 1]}, *rest]},
            "fewer tokens than the graph serves": {**CALL, "inputs": with_tokens(16)},
            "more tokens than the graph serves": {**CALL, "inputs": with_tokens(40000)},
            "frequencies of another count": {**CALL, "inputs": with_input(2, {**rest[1], "shape": [1, 8, 64, 2]})},
            "frequencies without a token dimension": {**CALL, "inputs": with_input(2, {**rest[1], "shape": [2],
                                                                                       "stride": [1]})},
            "x on the CPU": {**CALL, "inputs": [{**x, "device": "cpu"}, *rest]},
            "a weight that needs a gradient": {**CALL, "inputs": with_input(12, {**CALL["inputs"][12],
                                                                                  "requires_grad": True})},
        }

    def test_every_malformed_call(self):
        for name, call in self.malformed().items():
            with self.subTest(call=name):
                self.write(complete(self.dir, keys=["k"], call=call))
                self.assertIsNotNone(precompile.call_problem(call))
                self.assert_readers(False, "call for the warm-up is malformed")

    def test_any_json_value_is_read(self):
        # External review 8, P2-4: a dtype of [] raised TypeError in the reader (a list is
        # not hashable). Any JSON value of the call is read: an error while checking it is
        # a malformed record, Out of date for every reader (pricing, warm-up, Models, the
        # command line).
        x, rest = CALL["inputs"][0], CALL["inputs"][1:]
        values = {"a list": [], "an object": {}, "a number": 3, "null": None, "true": True}
        valid = {("inference", "true"), ("dynamic", "true"), ("heads", "a number"), ("eps", "a number")}
        calls = {}
        for name, value in values.items():
            for field in ("dtype", "device", "shape", "stride", "inference"):
                calls[field, name] = {**CALL, "inputs": [{**x, field: value}, *rest]}
            for field in ("mode", "dynamic", "heads", "eps", "inputs"):  # the call's own fields
                calls[field, name] = {**CALL, field: value}
        for (field, name), call in calls.items():
            with self.subTest(field=field, value=name):
                if (field, name) in valid:  # a value the call may have: trusted
                    self.assertIsNone(precompile.call_problem(call))
                    continue
                self.write(complete(self.dir, keys=["k"], call=call))
                self.assertIsNotNone(precompile.call_problem(call))
                self.assert_readers(False, "call for the warm-up is malformed")

    def test_a_record_nested_too_deep_to_parse(self):
        # Found by the fresh check of review 8's fixes: json.loads raises RecursionError (a
        # RuntimeError) on a file nested deep enough, which reached every reader.
        depth = 200000
        (self.dir / precompile.GRAPHS).write_text('{"graphs": [], "call": ' + "[" * depth + "]" * depth + "}",
                                                  encoding="utf-8")
        self.assertIsNone(precompile.read_record(self.dir))
        self.assert_readers(False, "unreadable or malformed")

    def test_an_error_while_checking_is_said_as_malformed(self):
        with mock.patch.object(precompile, "_tensor_spec", side_effect=TypeError("unhashable (test)")):
            self.assertEqual(precompile.call_problem(CALL), "the record is malformed (TypeError while it was checked)")
            self.write(complete(self.dir, keys=["k"], call=CALL))
            self.assert_readers(False, "the record is malformed")

    def test_a_record_without_a_call(self):
        # The graph is served (priced as a load) but not warmed up, and the compile did not
        # finish: stale, so models compile runs it again.
        record = complete(self.dir, keys=["k"])
        for call in (None, "absent"):
            with self.subTest(call=call):
                self.write({**record, "call": None} if call is None else
                           {k: v for k, v in record.items() if k != "call"})
                self.assertIsNotNone(precompile.load(self.dir)[0])
                self.assertEqual(precompile.state(self.dir), "stale")
                self.assertIsNone(precompile.recorded_call(self.dir))
                self.assertFalse(compile_says_already(self.dir))

    def test_the_real_blocks_call_is_one(self):
        # The call the compiled blocks record (CompiledBlocks.spec), from a real block on
        # the CPU with inductor stubbed (on the GPU in the engine): what call_problem asks is
        # what they make.
        self.assertIsNone(precompile.call_problem(on_the_gpu(real_call())))
        self.assertEqual(len(real_call()["inputs"]), precompile.CALL_INPUTS)

    def test_every_call_it_accepts_the_warm_up_makes(self):
        # Accepted means made: the real blocks' call, and each of its variants (one input
        # dropped, needing a gradient, on the CPU, with a negative stride, its token count
        # moved), either refused by call_problem or warmed up by the real CompiledBlocks.
        from tests.test_compiled import StubbedInductor, WarmUp
        real = on_the_gpu(real_call())
        variants = {"as recorded": real}
        for i, spec in enumerate(real["inputs"]):
            variants[f"input {i} None"] = {**real, "inputs": swap(real, i, None)}
            if spec is not None:
                variants[f"input {i} needs a gradient"] = {**real, "inputs": swap(real, i, {**spec, "requires_grad": True})}
                variants[f"input {i} on the CPU"] = {**real, "inputs": swap(real, i, {**spec, "device": "cpu"})}
                variants[f"input {i} a negative stride"] = {**real, "inputs": swap(real, i, {
                    **spec, "stride": [-1, *spec["stride"][1:]]})}
        for i in precompile.CALL_LINEARS:  # a Linear the policy left in bf16
            variants[f"Linear {i} in bf16"] = {**real, "inputs": swap({"inputs": swap(real, i, {
                **real["inputs"][i], "dtype": "bfloat16"})}, i + 1, None)}
        for tokens in (16, 31, 32, 96, 32769):  # 32768 is accepted too: too large a call for the CPU
            variants[f"{tokens} tokens"] = {**real, "inputs": [
                {**spec, "shape": [1, tokens, *spec["shape"][2:]]} if i in (0, 2) else spec
                for i, spec in enumerate(real["inputs"])]}
        made = 0
        for name, call in variants.items():
            with self.subTest(call=name):
                if precompile.call_problem(call) is not None:
                    continue
                blocks, _ = WarmUp().new_process()
                with StubbedInductor():
                    self.assertEqual(blocks.warm(call, device="cpu"), 1)
                made += 1
        self.assertGreaterEqual(made, 3 + len(precompile.CALL_LINEARS))  # as recorded, in range, bf16 Linears

    def test_the_engines_blocks_are_the_calls(self):
        # Engine.compiled_blocks makes the blocks whose call the record keeps.
        from zimage_consumer.engine import Engine
        engine = Engine.__new__(Engine)
        engine.blocks = None
        engine.convrot_dir = self.dir / "convrot"
        marker = engine.convrot_dir / "transformer" / "CONVERSION_INT8.json"
        marker.parent.mkdir(parents=True)
        marker.write_text(json.dumps({"policy": {}}), encoding="utf-8")
        blocks = engine.compiled_blocks()
        self.assertEqual((blocks.mode, blocks.dynamic), (precompile.CALL_MODE, precompile.CALL_DYNAMIC))


class OtherThreads(unittest.TestCase):
    """P2-7a: the keys are the compiling thread's. The reviewer's case: another thread of
    the process logs an FX lookup while the blocks compile."""

    def test_another_threads_lookup_is_not_the_compiles(self):
        import logging
        import threading
        logger = logging.getLogger("torch._inductor.codecache")
        inside, done = threading.Event(), threading.Event()

        def other():
            inside.wait(10)
            logger.info("fx graph cache hit for key fother")
            done.set()

        thread = threading.Thread(target=other)
        thread.start()
        with precompile.cache_keys() as keys:
            inside.set()
            self.assertTrue(done.wait(10))
            logger.info("fx graph cache miss for key fmine")
            logging.getLogger("torch._functorch._aot_autograd.autograd_cache").info(
                "AOTAutograd cache hit for key amine")
        thread.join(10)
        self.assertEqual(keys, ["fmine", "amine"])

    def test_the_loggers_are_as_they_were(self):
        import logging
        levels = {name: logging.getLogger(name).level for name in precompile.CACHE_LOGGERS}
        filters = {name: list(logging.getLogger(name).filters) for name in precompile.CACHE_LOGGERS}
        with precompile.cache_keys():
            pass
        self.assertEqual({name: logging.getLogger(name).level for name in precompile.CACHE_LOGGERS}, levels)
        self.assertEqual({name: list(logging.getLogger(name).filters) for name in precompile.CACHE_LOGGERS}, filters)


def with_input(i, spec):
    return [spec if j == i else s for j, s in enumerate(CALL["inputs"])]


def with_tokens(tokens):
    return [{**s, "shape": [1, tokens, *s["shape"][2:]]} if j in (0, 2) else s for j, s in enumerate(CALL["inputs"])]


def swap(call, i, spec):
    return [spec if j == i else s for j, s in enumerate(call["inputs"])]


def real_call():
    from tests.test_compiled import WarmUp
    return WarmUp().recorded()


def on_the_gpu(call):
    return {**call, "inputs": [s if s is None else {**s, "device": "cuda"} for s in call["inputs"]]}


class GraphRan(unittest.TestCase):
    """A compiled call is counted (``CompiledBlocks.calls``, the report's and the probe's)
    only once it returned. Whether the graph is loaded (``graph_loaded``, which the engine
    reads, ``Engine._graph_loaded``) is the inductor's return of it, before it runs: a call
    that then raises leaves it loaded, one that raises before (the compile or the cache's
    load) does not (ext7-engine's reviews of review 7)."""

    def failing(self, error):
        def function(*inputs):
            raise error
        return function

    def test_an_image_call_that_raises_is_not_counted(self):
        import torch
        from tests.test_compiled import StubbedInductor, WarmUp, run_blocks
        for error in (torch.OutOfMemoryError("CUDA out of memory"), RuntimeError("a Triton kernel failed")):
            with self.subTest(error=type(error).__name__):
                blocks, modules = WarmUp().new_process()
                blocks.function = self.failing(error)
                with self.assertRaises(type(error)):
                    run_blocks(blocks, modules, 96)
                self.assertEqual(blocks.calls, 0)
                blocks.function = None  # the next image: compiled, and it returns
                with StubbedInductor():
                    run_blocks(blocks, modules, 96)
                self.assertEqual(blocks.calls, 1)

    @contextlib.contextmanager
    def inductor(self, compile_fx):
        """dynamo as ``StubbedInductor`` runs it, the inductor replaced by ``compile_fx``."""
        import torch._dynamo
        torch._dynamo.reset()
        try:
            with mock.patch("torch._inductor.compile_fx.compile_fx", compile_fx):
                yield
        finally:
            torch._dynamo.reset()

    def loaded_then_failing(self, error):
        """The inductor returns the graph (loaded), and its run raises ``error``."""
        def compile_fx(graph, example_inputs):
            def run(*inputs):
                raise error
            return run
        return self.inductor(compile_fx)

    def failing_to_load(self, error):
        """The inductor raises ``error`` before it returns the graph."""
        def compile_fx(graph, example_inputs):
            raise error
        return self.inductor(compile_fx)

    def errors(self):
        import torch
        return (torch.OutOfMemoryError("CUDA out of memory (test)"), RuntimeError("a Triton kernel failed (test)"))

    def test_an_image_call_that_raises_after_the_load_leaves_the_graph_loaded(self):
        from tests.test_compiled import WarmUp, run_blocks
        for error in self.errors():
            with self.subTest(error=type(error).__name__):
                blocks, modules = WarmUp().new_process()
                self.assertFalse(blocks.graph_loaded)
                with self.loaded_then_failing(error), self.assertRaises(type(error)):
                    run_blocks(blocks, modules, 96)
                self.assertTrue(blocks.graph_loaded)
                self.assertEqual(blocks.calls, 0)

    def test_a_warm_up_that_raises_after_the_load_leaves_the_graph_loaded(self):
        # The case the engine read wrongly: the warm-up failed after the load, nothing
        # recorded, and the next first image's growth gave up the graph a second time.
        spec = real_call()
        from tests.test_compiled import WarmUp
        for error in self.errors():
            with self.subTest(error=type(error).__name__):
                blocks, _ = WarmUp().new_process()
                with self.loaded_then_failing(error), self.assertRaises(type(error)):
                    blocks.warm(spec, device="cpu")
                self.assertTrue(blocks.graph_loaded)

    def test_a_failure_before_the_load_leaves_it_unloaded(self):
        from tests.test_compiled import WarmUp, run_blocks
        spec = real_call()
        for error in self.errors():
            with self.subTest(error=type(error).__name__):
                blocks, modules = WarmUp().new_process()
                with self.failing_to_load(error), self.assertRaises(Exception):
                    run_blocks(blocks, modules, 96)
                self.assertFalse(blocks.graph_loaded)
                blocks, _ = WarmUp().new_process()
                with self.failing_to_load(error), self.assertRaises(Exception):
                    blocks.warm(spec, device="cpu")
                self.assertFalse(blocks.graph_loaded)

    def test_a_warm_up_that_returns_loaded_the_graph(self):
        from tests.test_compiled import StubbedInductor, WarmUp
        spec = real_call()
        blocks, _ = WarmUp().new_process()
        with StubbedInductor():
            blocks.warm(spec, device="cpu")
        self.assertTrue(blocks.graph_loaded)
        self.assertEqual(blocks.calls, 0)  # the warm-up is not an image's call


# ---- P2-8: every install ends in the readiness --------------------------------------------

class RepeatedInstall(unittest.TestCase):
    def test_the_manager_says_nothing_to_do(self):
        # The real manager: a component installed, asked again. A refusal the page shows as
        # any, a result the command line goes on from.
        from tests.test_models import FakeHub, SMALL, OTHER, BIG, BIG2, with_more
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        hub = FakeHub({"config.json": SMALL, "other.bin": OTHER, "weights/big.bin": BIG, "more/big2.bin": BIG2})
        self.addCleanup(hub.close)
        patch = with_more()
        patch.start()
        self.addCleanup(patch.stop)
        manager = Manager(tmp / "models", endpoint=hub.endpoint, keep_free=0, timeout=10)
        with mock.patch.object(Manager, "free_bytes", lambda m: 10 ** 12):
            task = manager.install("weights")
            self.assertTrue(manager.wait(task, timeout=30))
            self.assertEqual(task.status, "done", task.error)
            with self.assertRaises(NothingToDo) as nothing:
                manager.install("weights")
        self.assertIsInstance(nothing.exception, Refused)
        self.assertEqual(str(nothing.exception), "already installed")
        manager.shutdown()

    def test_the_command_line_after_every_result(self):
        # Every target, install and verify, every result, ready or not: the compile's
        # readiness asked after it, and the compile run when it can; the command's status
        # the first failure (the install's, else the compile's).
        targets = ("text-encoder-bf16", "transformer-fp8", "pack:exact", "pack:performance", "transformer-convrot",
                   "base")
        results = ("done", "failed", "cancelled", "nothing to do", "refused", "disk error")
        for action in ("install", "verify"):
            for target in targets:
                for result in results:
                    for ready in (True, False):
                        with self.subTest(action=action, target=target, result=result, ready=ready):
                            asked, code = run_models(action, target, result, ready)
                            self.assertEqual(asked[:1], [action])
                            self.assertEqual("blockers" in asked, True)
                            self.assertEqual("compile" in asked, ready)
                            self.assertEqual(asked[-1], "shutdown")
                            failed = result not in ("done", "nothing to do")
                            self.assertEqual(bool(code), failed, code)

    def test_a_failed_compile_after_nothing_to_do(self):
        asked, code = run_models("install", "text-encoder-bf16", "nothing to do", True, compile_result="failed")
        self.assertIn("compile", asked)
        self.assertTrue(code)

    def test_a_target_that_names_nothing(self):
        # Not a target: the command stops on its argument, before anything.
        asked, code = run_models("install", "no-such-component", "value error", True)
        self.assertNotIn("compile", asked)
        self.assertTrue(code)


def run_models(action, target, result, ready, compile_result="done"):
    """``models ACTION TARGET`` with a fake manager whose task ends with ``result``: what was
    asked of the manager, in order, and the exit status (None: 0)."""
    from zimage_consumer import __main__ as cli
    asked = []

    def task_ending(kind, status):
        task = Task(kind, target, [target])
        task.status = status
        task.error = None if status == "done" else status
        return task

    def ask(kind):
        asked.append(kind)
        if result == "nothing to do":
            raise NothingToDo("already installed")
        if result == "refused":
            raise Refused("not enough disk")
        if result == "disk error":  # the manager's files unwritable: a failure, not a traceback
            raise PermissionError(13, "Permission denied", "models/.zic-models.json")
        if result == "value error":
            raise ValueError(f"unknown component {target!r}")
        return task_ending(kind, result)

    class FakeManager:
        def __init__(self, root, profile=None):
            self.registry = mock.Mock(available=lambda id_: True)

        def install(self, target):
            return ask("install")

        def verify(self, target):
            return ask("verify")

        def compile_blockers(self):
            asked.append("blockers")
            return [] if ready else ["no text encoder is installed"]

        def compile_ready(self):
            return not self.compile_blockers()

        def precompile(self):
            asked.append("compile")
            return task_ending("compile", compile_result)

        def wait(self, task, timeout=None):
            return True

        def shutdown(self):
            asked.append("shutdown")

    code = None
    with mock.patch("zimage_consumer.downloads.Manager", FakeManager), mock.patch("builtins.print"):
        try:
            cli.main(["models", action, target])
        except SystemExit as exit:
            code = exit.code
    return asked, code


# ---- P2-9: every process the manager starts is a process tree -------------------------------

# A helper that starts a grandchild (TREE's) and writes its pid, then sleeps: a slow query.
SLOW = textwrap.dedent("""
    import subprocess, sys, time
    subprocess.Popen([sys.executable, "-c", sys.argv[1], sys.argv[2], "wait"])
    time.sleep(120)
""")


class Helpers(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.pidfile = self.dir / "grandchild.pid"
        patch = mock.patch.object(downloads, "STOP_WAIT", 1.0)
        patch.start()
        self.addCleanup(patch.stop)

    def test_a_helpers_output_and_status(self):
        status, out = downloads.run_helper([sys.executable, "-c", "print('GPU'); raise SystemExit(3)"], timeout=60)
        self.assertEqual((status, out.strip()), (3, "GPU"))

    def test_a_helper_that_cannot_start(self):
        try:
            status, _ = downloads.run_helper([str(self.dir / "no-such-tool")], timeout=60)
        except OSError:
            return  # Windows: Popen itself
        self.assertNotEqual(status, 0)  # POSIX: the guard could not start it

    def test_a_helper_out_of_time_takes_its_tree_along(self):
        started = time.monotonic()
        with self.assertRaises(subprocess.TimeoutExpired):
            downloads.run_helper([sys.executable, "-c", SLOW, TREE, str(self.pidfile)], timeout=3)
        grandchild = grandchild_of(self, self.pidfile)
        self.assertFalse(_alive(grandchild))
        self.assertLess(time.monotonic() - started, 30)

    @unittest.skipUnless(POSIX, "Windows: the Job Object, closed by the system with the manager's last handle")
    def test_a_manager_killed_during_a_slow_query(self):
        # The reviewer's case: the manager (here a process reading the GPU's name) killed
        # outright while its query runs; the query and what it started go with it.
        code = ("import sys; from zimage_consumer import downloads\n"
                "downloads.run_helper([sys.executable, '-c', sys.argv[1], sys.argv[2], sys.argv[3]], timeout=120)\n")
        manager = subprocess.Popen([sys.executable, "-c", code, SLOW, TREE, str(self.pidfile)], cwd=REPO)
        self.addCleanup(lambda: manager.poll() is None and manager.kill())
        grandchild = grandchild_of(self, self.pidfile)
        manager.kill()
        manager.wait(30)
        deadline = time.monotonic() + downloads.STOP_WAIT + 2 * downloads.KILL_WAIT + 30
        while _alive(grandchild) and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertFalse(_alive(grandchild))

    def test_the_gpu_reading_is_a_helper(self):
        precompile._device_before_cuda.cache_clear()
        self.addCleanup(precompile._device_before_cuda.cache_clear)
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}), \
                mock.patch.object(downloads, "run_helper",
                                  return_value=(0, "0, GPU-1, NVIDIA Test, 8.6\n")) as helper, \
                mock.patch("subprocess.run", side_effect=AssertionError("not a process tree")), \
                mock.patch("subprocess.Popen", side_effect=AssertionError("not a process tree")):
            self.assertEqual(precompile._device_before_cuda(), "NVIDIA Test sm_86")
        self.assertEqual(helper.call_args[0][0][0], "nvidia-smi")

    def test_another_pythons_pip_is_a_helper(self):
        with mock.patch.object(downloads, "run_helper", return_value=(0, "")) as helper, \
                mock.patch("subprocess.run", side_effect=AssertionError("not a process tree")):
            self.assertTrue(triton_setup.has_pip(str(self.dir / "python")))
        self.assertEqual(helper.call_args[0][0][1:], ["-c", "import pip"])

    def test_no_other_way_to_start_a_process(self):
        # The manager's modules start processes through ProcessTree only (its Popen), and
        # the guard its tool and ps; the system's own taskkill is ProcessTree's stop. The
        # whole package scanned: the others are not the manager's (named below).
        allowed = {
            "downloads.py": {("ProcessTree.__init__", "Popen"), ("ProcessTree._stop_windows", "run")},
            "process_guard.py": {("main", "Popen"), ("_table", "Popen")},
            # The engine's nvidia-smi readings (engine.py, the engine's owner): a follow-up
            # of review 7, listed in the hand-over, not a manager helper.
            "engine.py": {("device_used_bytes", "run"), ("_uuid_before_cuda", "run")},
            "fileio.py": {("extents", "run")},  # Windows' fsutil, for a file's extents
            "provenance.py": {("_git", "run")},  # git, for a capture's provenance
        }
        for path in sorted((REPO / "zimage_consumer").glob("**/*.py")):
            with self.subTest(module=path.name):
                self.assertEqual(process_starts(path), allowed.get(path.name, set()))


def process_starts(path):
    """``(function, call)`` of every ``subprocess.run``/``Popen``/``call``/``check_*``,
    ``os.system``/``popen``/``spawn*``/``exec*``/``posix_spawn*`` and ``pty.spawn`` in the
    module at ``path``; a name imported from those modules (``from subprocess import run``)
    counts as its call."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    starts = {"subprocess": lambda a: a in ("run", "Popen", "call", "check_call", "check_output", "getoutput",
                                            "getstatusoutput"),
              "os": lambda a: a in ("system", "popen") or a.startswith(("spawn", "exec", "posix_spawn", "fork")),
              "pty": lambda a: a in ("spawn", "fork")}
    imported = {alias.asname or alias.name: alias.name for node in ast.walk(tree)
                if isinstance(node, ast.ImportFrom) and node.module in starts
                for alias in node.names if starts[node.module](alias.name)}
    found = set()

    def visit(node, where):
        for child in ast.iter_child_nodes(node):
            inner = where
            if isinstance(child, ast.ClassDef):
                inner = child.name
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                inner = f"{where}.{child.name}" if where and not where.islower() else child.name
            if isinstance(child, ast.Call):
                function = child.func
                if isinstance(function, ast.Attribute) and isinstance(function.value, ast.Name) \
                        and function.value.id in starts and starts[function.value.id](function.attr):
                    found.add((inner, function.attr))
                elif isinstance(function, ast.Name) and function.id in imported:
                    found.add((inner, imported[function.id]))
            visit(child, inner)

    visit(tree, "")
    return found


class AllocatorVerdict(unittest.TestCase):
    """External review 8, P2-9: ``release_perf_check.py`` compared the allocator's reserved
    peak (plus the context) with the budget and called it ``within_vram``: at 2048² exact
    it reserved 4.14 GiB at a 4 GiB budget while the device held 3.57 GiB. Its fields name
    the allocator, and its summaries say where the physical verdict comes from."""

    def tool(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        self.addCleanup(sys.path.remove, sys.path[0])
        import release_perf_check
        return release_perf_check

    def test_an_image_line(self):
        import torch
        tool = self.tool()
        result = SimpleNamespace(plan={"profile": {}, "seconds": {"total": 1.0}, "layout": {"resident_blocks": 0}},
                                 seconds={}, memory={"process_rss_peak_GiB": 1.0, "process_rss_GiB": 1.0})
        engine = SimpleNamespace(generate=lambda request: result)
        machine = SimpleNamespace(context_bytes=int(0.3 * 2**30))
        item = {"prompt": "a cat", "width": 2048, "height": 2048, "seed": 7}
        with mock.patch.object(torch.cuda, "max_memory_reserved", lambda: int(3.84 * 2**30)), \
                mock.patch.object(budget, "profile_code", lambda profile: "e"), \
                mock.patch.object(budget, "gives_up", lambda profile: []), \
                mock.patch.object(tool, "compiles", lambda: 0):
            _, record = tool.run(engine, machine, item, "cat-2048-s7", 4.0, 6.0, "exact")
        self.assertEqual(record["vram_allocator_peak_gib"], 4.14)
        self.assertFalse(record["within_vram_allocator"])
        self.assertFalse({"vram_peak_gib", "within_vram"} & set(record))

    def test_the_summaries(self):
        tool = self.tool()
        line = {"within_vram_allocator": True, "within_ram": True, "within_ram_private": True, "rss_metric": "rss",
                "measured_s": 1.0, "predicted_s": 1.0, "compiles": 0}
        out = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, out, True)
        for name, call in (("ram", tool.ram_matrix), ("matrix", tool.matrix)):
            with self.subTest(name):
                args = SimpleNamespace(out=out / f"{name}.jsonl", sizes=["cat-1024-s7"], modes=["exact"], repeat=1)
                result = SimpleNamespace(plan={"memory": {"ram_peak_MiB": 1024}})
                with mock.patch.object(tool, "engine_for", lambda args: (None, None)), \
                        mock.patch.object(tool, "corpus", lambda: {"cat-1024-s7": {}}), \
                        mock.patch.object(tool, "run", lambda *a, **k: (result, dict(line))):
                    call(args)
                summary = json.loads(args.out.read_text(encoding="utf-8").splitlines()[-1])
                self.assertTrue(summary["all_within_vram_allocator"])
                self.assertNotIn("all_within_vram", summary)
                self.assertIn("held_check.py --exclusive", summary["vram_physical"])


@unittest.skipUnless(POSIX, "the guard is POSIX's")
class GuardWithoutProc(unittest.TestCase):
    """P2-9: on a POSIX system without /proc (macOS, the BSDs) the guard lists the
    processes with ps. A tool that exits before its grandchild, in its group and deaf to
    SIGTERM, left it running: the fallback signalled only while the tool ran."""

    # The guard run as a file, with /proc hidden from it and as on macOS (no subreaper: a
    # process whose parent exits goes to init, found by its group alone).
    RUN = textwrap.dedent("""
        import os.path, runpy, sys
        real = os.path.isdir
        os.path.isdir = lambda path: False if path == "/proc" else real(path)
        sys.platform = "darwin"
        sys.argv = sys.argv[1:]
        runpy.run_path(sys.argv[0], run_name="__main__")
    """)

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.pidfile = self.dir / "grandchild.pid"

    def guard(self, mode, kind="stubborn", hide_proc=True):
        prefix = [sys.executable, "-c", self.RUN] if hide_proc else [sys.executable]
        return subprocess.Popen([*prefix, str(GUARD), str(os.getpid()), "1.0", sys.executable, "-c", TREE,
                                 str(self.pidfile), mode, kind], stdout=subprocess.DEVNULL, start_new_session=True)

    def test_a_tool_that_exits_before_its_grandchild(self):
        for hide_proc in (True, False):
            with self.subTest(hide_proc=hide_proc):
                self.pidfile.unlink(missing_ok=True)
                guard = self.guard("exit", hide_proc=hide_proc)
                self.addCleanup(lambda guard=guard: guard.poll() is None and os.killpg(guard.pid, signal.SIGKILL))
                grandchild = grandchild_of(self, self.pidfile)
                started = time.monotonic()
                self.assertEqual(os.getpgid(grandchild), guard.pid)  # in the group: never left it
                self.assertEqual(guard.wait(60), 0)
                self.assertFalse(_alive(grandchild))
                # Its grace (1 s) and SIGKILL, not KILL_WAIT more: ps itself is not one of them.
                self.assertLess(time.monotonic() - started, 4.0)

    def test_a_tool_stopped(self):
        guard = self.guard("wait")
        self.addCleanup(lambda: guard.poll() is None and os.killpg(guard.pid, signal.SIGKILL))
        grandchild = grandchild_of(self, self.pidfile)
        os.killpg(guard.pid, signal.SIGTERM)
        guard.wait(60)
        self.assertFalse(_alive(grandchild))

    def test_the_two_tables_agree(self):
        # The guard's two ways of listing the processes, on Linux which has both.
        if not os.path.isdir("/proc"):
            self.skipTest("no /proc to compare with")
        sys.path.insert(0, str(GUARD.parent))
        self.addCleanup(sys.path.remove, str(GUARD.parent))
        import process_guard
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        self.addCleanup(lambda: (child.kill(), child.wait()))
        proc = process_guard._table()
        with mock.patch.object(process_guard.os.path, "isdir", lambda path: path != "/proc"):
            ps = process_guard._table()
        self.assertEqual(proc[child.pid], ps[child.pid])
        self.assertEqual(proc[os.getpid()][1:], ps[os.getpid()][1:])
        with mock.patch.object(process_guard.os.path, "isdir", lambda path: path != "/proc"), \
                mock.patch.object(process_guard.subprocess, "Popen", side_effect=OSError("no ps")):
            self.assertIsNone(process_guard._table())

    def test_a_proc_that_does_not_show_the_guard(self):
        # /proc there but unreadable (hidepid, a container's): ps lists the processes.
        if not os.path.isdir("/proc"):
            self.skipTest("no /proc")
        sys.path.insert(0, str(GUARD.parent))
        self.addCleanup(sys.path.remove, str(GUARD.parent))
        import process_guard
        real_open = open
        hidden = mock.patch("builtins.open", lambda path, *a, **k: (_ for _ in ()).throw(PermissionError(path))
                            if str(path).startswith("/proc/") else real_open(path, *a, **k))
        with hidden:
            table = process_guard._table()
        self.assertIn(os.getpid(), table)
        self.assertIsInstance(table[os.getpid()][0], bytes)  # as ps gives it: the zombie test compares bytes

    # External review 8, P2-8: /proc there, its listing refused (PermissionError): the guard
    # read no table and never ran ps, and a grandchild outlived the tool.
    UNLISTABLE = textwrap.dedent("""
        import os, runpy, sys
        real = os.listdir
        def listdir(path="."):
            if str(path) == "/proc":
                raise PermissionError(13, "Permission denied (test)", "/proc")
            return real(path)
        os.listdir = listdir
        sys.argv = sys.argv[1:]
        runpy.run_path(sys.argv[0], run_name="__main__")
    """)

    def test_a_proc_that_cannot_be_listed(self):
        if not os.path.isdir("/proc"):
            self.skipTest("no /proc")
        sys.path.insert(0, str(GUARD.parent))
        self.addCleanup(sys.path.remove, str(GUARD.parent))
        import process_guard
        real_popen = process_guard.subprocess.Popen
        listings = []

        def popen(args, *a, **k):
            listings.append(args[0])
            return real_popen(args, *a, **k)

        with mock.patch.object(process_guard.os, "listdir", side_effect=PermissionError(13, "denied (test)")), \
                mock.patch.object(process_guard.subprocess, "Popen", popen):
            table = process_guard._table()
        self.assertEqual(listings, ["ps"])
        self.assertIn(os.getpid(), table)

    def test_a_tool_that_exits_before_its_grandchild_with_proc_unlistable(self):
        if not os.path.isdir("/proc"):
            self.skipTest("no /proc")
        guard = subprocess.Popen([sys.executable, "-c", self.UNLISTABLE, str(GUARD), str(os.getpid()), "1.0",
                                  sys.executable, "-c", TREE, str(self.pidfile), "exit", "stubborn"],
                                 stdout=subprocess.DEVNULL, start_new_session=True)
        self.addCleanup(lambda: guard.poll() is None and os.killpg(guard.pid, signal.SIGKILL))
        grandchild = grandchild_of(self, self.pidfile)
        self.assertEqual(os.getpgid(grandchild), guard.pid)
        self.assertEqual(guard.wait(60), 0)
        self.assertFalse(_alive(grandchild))


if __name__ == "__main__":
    unittest.main()
