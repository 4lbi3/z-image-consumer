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
    with contextlib.suppress(RuntimeError),             mock.patch.object(precompile, "set_validated", side_effect=RuntimeError("compiling")):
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
        }

    def test_every_malformed_call(self):
        for name, call in self.malformed().items():
            with self.subTest(call=name):
                self.write(complete(self.dir, keys=["k"], call=call))
                self.assertIsNotNone(precompile.call_problem(call))
                self.assert_readers(False, "call for the warm-up is malformed")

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
        # the CPU with inductor stubbed: what call_problem asks is what they make.
        from tests.test_compiled import WarmUp
        spec = WarmUp().recorded()
        self.assertIsNone(precompile.call_problem(spec))
        self.assertEqual(len(spec["inputs"]), precompile.CALL_INPUTS)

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
        results = ("done", "failed", "cancelled", "nothing to do", "refused")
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
        # the guard its tool and ps; the system's own taskkill is ProcessTree's stop.
        allowed = {"downloads.py": {("ProcessTree.__init__", "Popen"), ("ProcessTree._stop_windows", "run")},
                   "precompile.py": set(), "triton_setup.py": set(),
                   "process_guard.py": {("main", "Popen"), ("_table", "Popen")}}
        for name, expected in allowed.items():
            with self.subTest(module=name):
                self.assertEqual(process_starts(REPO / "zimage_consumer" / name), expected)


def process_starts(path):
    """``(function, call)`` of every ``subprocess.run``/``Popen``/``call``/``check_*`` and
    ``os.system``/``os.spawn*``/``os.exec*`` in the module at ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = set()

    def visit(node, where):
        for child in ast.iter_child_nodes(node):
            inner = where
            if isinstance(child, ast.ClassDef):
                inner = child.name
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                inner = f"{where}.{child.name}" if where and not where.islower() else child.name
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute) \
                    and isinstance(child.func.value, ast.Name):
                owner, attribute = child.func.value.id, child.func.attr
                if (owner == "subprocess" and attribute in ("run", "Popen", "call", "check_call", "check_output")) \
                        or (owner == "os" and (attribute == "system" or attribute.startswith(("spawn", "exec",
                                                                                                "popen")))):
                    found.add((inner, attribute))
            visit(child, inner)

    visit(tree, "")
    return found


@unittest.skipUnless(POSIX, "the guard is POSIX's")
class GuardWithoutProc(unittest.TestCase):
    """P2-9: on a POSIX system without /proc (macOS, the BSDs) the guard lists the
    processes with ps. A tool that exits before its grandchild, in its group and deaf to
    SIGTERM, left it running: the fallback signalled only while the tool ran."""

    # The guard run as a file, with /proc hidden from it.
    RUN = textwrap.dedent("""
        import os.path, runpy, sys
        real = os.path.isdir
        os.path.isdir = lambda path: False if path == "/proc" else real(path)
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


if __name__ == "__main__":
    unittest.main()
