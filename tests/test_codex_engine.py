"""0.2.0's Codex review of experimental 8052d6a, the engine's findings (2-8, 15) and the
CUDA-less run of the compiled blocks (16). On the CPU.

2. The RSS of a process without a runtime counts in its plan too (above the process's
   own start since external review 6: tests/test_held_ram.py).
3. A switch of weights closes the outgoing runtime before the image's measure.
4, 7. The install-time compile is finished only once its check passed (``validated``);
   a record without the warm-up's call, or never checked, is ``stale`` (Compile now).
5. The warm-up at start holds the GPU lock that the measure and conversions wait for.
6. A record holds only for the inductor cache directory, its entries and the GPU it was
   written with.
8. A malformed ``graphs.json`` is stale, never an error.
15. A retried request reports the first attempt's starting RSS.
16. The compiled blocks run without CUDA (no unconditional ``synchronize``)."""

import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

from zimage_consumer import budget, precompile
from zimage_consumer import engine as engine_module
from zimage_consumer.downloads import Manager
from zimage_consumer.engine import Request
from zimage_consumer.server import App

from tests.test_held_ram import START, make_engine, rss_at
from tests.test_precompile import VERSIONS, complete, versions
from tests.test_warmup import CALL, FakeBlocks, ServerEngine, engine_at

GiB = 2**30
GRAPH = budget.COMPILED_GRAPH


class TempDir(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, True)
        for patch in versions():
            patch.start()
            self.addCleanup(patch.stop)
        # Each test its own inductor cache directory (the engine sets the variable).
        self.cache = self.dir / "inductor"
        patch = mock.patch.dict(os.environ, {"TORCHINDUCTOR_CACHE_DIR": str(self.cache)})
        patch.start()
        self.addCleanup(patch.stop)

    def write(self, record, raw=False):
        text = record if raw else json.dumps(record)
        (self.dir / precompile.GRAPHS).write_text(text, encoding="utf-8")

    def read(self):
        return json.loads((self.dir / precompile.GRAPHS).read_text(encoding="utf-8"))

    def entry(self, relative):
        path = self.cache / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"cached")
        return path


# ---- 2 ----------------------------------------------------------------------------------

class HeldWithoutARuntime(unittest.TestCase):
    def test_the_first_image_is_planned_with_what_the_process_holds(self):
        engine = make_engine()
        with rss_at(START / GiB + 1.0):
            plan = engine.plan(Request("a cat", 1024, 1024, 7, 5.5, 8.0))
        # The GiB above the process's start.
        self.assertAlmostEqual(plan["memory"]["held_MiB"], 1024, delta=1)
        self.assertLessEqual(plan["memory"]["ram_peak_MiB"] * 2**20 + budget.RAM_MARGIN, 8 * GiB)

    def test_a_process_holding_7_gib_cannot_start_a_6_gib_image(self):
        engine = make_engine()
        with rss_at(7.0), self.assertRaises(budget.Infeasible):
            engine.plan(Request("a cat", 1024, 1024, 7, 5.5, 6.0))

    def test_after_drop_runtime(self):
        engine = make_engine(cache_bytes=5 * GiB, prompts=4)
        engine.drop_runtime()
        self.assertIsNone(engine.runtime)
        with rss_at(START / GiB + 2.0):
            plan = engine.plan(Request("a cat", 1024, 1024, 7, 5.5, 14.0))
        self.assertAlmostEqual(plan["memory"]["held_MiB"], 2048, delta=1)


# ---- 4, 7, 6, 8: the record ------------------------------------------------------------

class Malformed(TempDir):
    CASES = ("[]", "[1, 2]", "null", "42", '"graphs"', '{"graphs": null}', '{"graphs": "blocks-dynamic"}',
             '{"graphs": {"a": 1}}', "{", "")

    def test_never_an_error_always_stale(self):
        for text in self.CASES:
            with self.subTest(text=text):
                self.write(text, raw=True)
                self.assertEqual(precompile.state(self.dir), "stale")
                self.assertEqual(precompile.cached_graphs(self.dir), set())
                self.assertIsNone(precompile.recorded_call(self.dir))
                self.assertIsNone(precompile.read_record(self.dir))

    def test_fields_of_the_wrong_type(self):
        for fields in ({"graphs": None}, {"entries": "fxgraph/a"}, {"entries": [1, 2]}, {"entries": {"a": 1}},
                       {"call": [1]}, {"call": {"inputs": "?"}}, {"validated": True}, {"validated": [1]},
                       {"torch": 2}, {"inductor": 5}, {"graphs": [[GRAPH]]}):
            with self.subTest(fields=fields):
                self.write(complete(self.dir, **fields))
                self.assertEqual(precompile.state(self.dir), "stale")

    def test_the_models_panel_still_offers_the_compile(self):
        self.write('{"graphs": null}', raw=True)
        root = self.dir.parent / (self.dir.name + "-models")
        root.mkdir()
        self.addCleanup(shutil.rmtree, root, True)
        manager = Manager(root)
        (root / ".zic-compile").mkdir()
        shutil.copy(self.dir / precompile.GRAPHS, root / ".zic-compile" / precompile.GRAPHS)
        with mock.patch.object(Manager, "compile_blockers", return_value=[]):
            state = manager.compile_state()
        self.assertEqual((state["state"], state["needed"]), ("stale", True))
        self.assertIn("malformed", state["reason"])

    def test_the_engine_rewrites_it_at_its_next_image(self):
        self.write("[]", raw=True)
        self.entry("aotautograd/k/e")  # the image's graph, in the cache
        engine = engine_at(self.dir, FakeBlocks(keys=["k"]))
        engine.blocks.spec = CALL
        engine._remember_compiled({GRAPH})
        self.assertEqual(self.read()["graphs"], [GRAPH])
        self.assertEqual(precompile.recorded_call(self.dir), CALL)


class Unfinished(TempDir):
    """4 and 7: compiled only after the install-time check, with the warm-up's call."""

    def test_the_upgrade_record_without_a_call_offers_the_compile(self):
        # The laptop's record after the upgrade: the dynamic graph, no call.
        self.write(complete(self.dir, call=None))
        state, reason = precompile.state_reason(self.dir)
        self.assertEqual(state, "stale")
        self.assertIn("call", reason)
        self.assertEqual(precompile.cached_graphs(self.dir), {GRAPH})  # the planner still finds the graph

    def test_a_graph_an_image_compiled_is_not_the_install_time_compile(self):
        self.entry("aotautograd/k/e")  # the image's graph, in the cache
        engine = engine_at(self.dir, FakeBlocks(keys=["k"]))
        engine.blocks.spec = CALL
        engine._remember_compiled({GRAPH})
        state, reason = precompile.state_reason(self.dir)
        self.assertEqual(state, "stale")
        self.assertIn("check", reason)
        self.assertEqual(precompile.recorded_call(self.dir), CALL)  # the warm-up may use it

    def test_an_image_keeps_the_mark_of_a_finished_compile(self):
        self.write(complete(self.dir))
        engine = engine_at(self.dir, FakeBlocks())
        engine.blocks.spec = {**CALL, "heads": 31}  # another first call: the record is written again
        engine._remember_compiled({GRAPH})
        self.assertEqual(self.read()["call"]["heads"], 31)
        self.assertEqual(precompile.state(self.dir), "compiled")

    def test_but_not_the_mark_of_a_compile_for_other_versions(self):
        self.write(complete(self.dir, triton="3.8.0"))
        engine = engine_at(self.dir, FakeBlocks())
        engine.blocks.spec = CALL
        engine._remember_compiled({GRAPH})
        self.assertEqual(self.read()["triton"], VERSIONS["triton"])
        self.assertNotIn("validated", self.read())
        self.assertEqual(precompile.state(self.dir), "stale")


class CacheMoved(TempDir):
    """6: the record holds for the inductor cache and the GPU it was written with."""

    def test_another_cache_directory(self):
        self.entry("fxgraph/hr/fhr/ebz")
        self.write(complete(self.dir))
        self.assertEqual(precompile.state(self.dir), "compiled")
        empty = self.dir / "elsewhere"
        empty.mkdir()
        with mock.patch.dict(os.environ, {"TORCHINDUCTOR_CACHE_DIR": str(empty)}):
            self.assertEqual(precompile.state_reason(self.dir),
                             ("stale", "the inductor's cache directory changed since the compile"))
            self.assertEqual(precompile.cached_graphs(self.dir), set())
            self.assertIsNone(precompile.recorded_call(self.dir))
        with mock.patch.dict(os.environ, {"TORCHINDUCTOR_CACHE_DIR": str(self.cache) + os.sep}):
            self.assertEqual(precompile.state(self.dir), "compiled")  # the same directory, written otherwise

    def test_the_same_directory_by_a_link(self):
        # models is a link: the compile, started by the model manager, names the real
        # directory; the engine names the link (found on a new VAST machine, 0.3).
        record = complete(self.dir)
        self.write(record)
        link = self.dir.with_name(self.dir.name + "-link")
        if os.name == "nt":  # a junction: a symbolic link asks for a privilege
            import _winapi
            _winapi.CreateJunction(str(self.dir), str(link))
        else:
            link.symlink_to(self.dir, target_is_directory=True)
        self.addCleanup(os.rmdir if os.name == "nt" else os.unlink, link)
        with mock.patch.dict(os.environ, {"TORCHINDUCTOR_CACHE_DIR": str(link / "inductor")}):
            self.assertEqual(precompile.state_reason(link), ("compiled", None))
            self.assertEqual(precompile.cached_graphs(link), {GRAPH})
            self.write({**record, "inductor": str(link / "inductor")})  # and the other way round
        self.assertEqual(precompile.cached_graphs(self.dir), {GRAPH})

    def test_a_cleared_cache(self):
        graph = self.entry("fxgraph/hr/fhr/ebz")
        self.entry("aotautograd/afn/vpj")
        self.write(complete(self.dir))
        self.assertEqual(self.read()["entries"], ["aotautograd/afn/vpj", "fxgraph/hr/fhr/ebz"])
        self.assertEqual(precompile.state(self.dir), "compiled")
        graph.unlink()
        self.assertEqual(precompile.state_reason(self.dir),
                         ("stale", "the inductor's cache was cleared since the compile"))
        self.assertEqual(precompile.cached_graphs(self.dir), set())

    def test_another_gpu(self):
        with mock.patch.object(precompile, "device", return_value="GPU A sm_86"):
            self.write(complete(self.dir))
            self.assertEqual(precompile.state(self.dir), "compiled")
        with mock.patch.object(precompile, "device", return_value="GPU B sm_89"):
            self.assertEqual(precompile.state_reason(self.dir), ("stale", "the GPU changed since the compile"))
            self.assertEqual(precompile.cached_graphs(self.dir), set())
        with mock.patch.object(precompile, "device", return_value=None):  # neither CUDA nor nvidia-smi can tell
            self.assertEqual(precompile.state_reason(self.dir),
                             ("stale", "this process cannot tell which GPU it compiles for"))

    def test_a_record_of_an_earlier_build_says_nothing_of_the_cache(self):
        for missing in (("inductor", "entries", "keys"), ("keys",)):  # 0.2.0 before external reviews 5, 6
            with self.subTest(missing=missing):
                record = complete(self.dir)
                for name in missing:
                    del record[name]
                self.write(record)
                self.assertEqual(precompile.state(self.dir), "stale")
                self.assertEqual(precompile.cached_graphs(self.dir), set())

    def test_a_write_without_cuda_keeps_the_gpu_recorded(self):
        with mock.patch.object(precompile, "device", return_value="GPU A sm_86"):
            self.write(complete(self.dir))
        with mock.patch.object(precompile, "device", return_value=None):
            precompile.set_validated(self.dir, None)
        self.assertEqual(self.read()["device"], "GPU A sm_86")


class Blocks:
    """``CompiledBlocks`` as ``precompile.run`` uses it."""

    def __init__(self, check):
        self.check, self.keep_inputs, self.last_inputs = check, False, None
        self.compiles, self.seconds, self.spec = 0, 8.0, CALL
        self.cache_keys = []

    def copy_kept_inputs(self):
        pass

    def check_tokens(self, counts):
        if isinstance(self.check, BaseException):
            raise self.check
        self.compiles += self.check
        return self.check


class CompileRun(TempDir):
    """4: ``precompile.run`` marks the record only after every count is checked."""

    def run_compile(self, check=0, record_call=True, force=False, graphs=1, cached=True, stop_before_image=False):
        """``graphs``: the graphs the image compiles; ``cached``: whether the inductor's
        cache keeps the graph's files (a new entry, as a cold compile writes);
        ``stop_before_image``: the run stopped (KeyboardInterrupt) as its image starts."""
        directory, images, test = self.dir, [], self
        blocks = Blocks(check)

        class FakeEngine:
            convrot, compile_dir = object(), directory

            def __init__(self, snapshot, profile):
                self.allowed = {"dit": {"convrot", "bf16"}, "text": {"bf16"}}

            def triton_ready(self):
                return True

            def defaults(self):
                return {"vram_gib": 5.0, "ram_gib": 8.0}

            def plan(self, request):
                return {"profile": {"dit": "convrot"}, "seconds": {"total": 12.0}, "compile": [GRAPH]}

            def compiled_blocks(self):
                return blocks

            def generate(self, request, progress=None):
                if stop_before_image:
                    raise KeyboardInterrupt
                images.append(request)
                blocks.compiles += graphs
                if graphs:  # as the blocks' compile does: its key logged (CompiledBlocks.cache_keys) ...
                    key = "zicfakekey" + test.id().rsplit(".", 1)[-1][-10:]
                    blocks.cache_keys.append(key)
                    if cached:  # ... and the graph's file kept by the cache
                        test.entry(f"aotautograd/{key}/entry")
                # What the image does (Engine._remember_compiled): the graph and its call.
                engine = engine_at(directory, blocks if record_call else FakeBlocks())
                engine._remember_compiled({GRAPH})
                return SimpleNamespace(seconds={"total": 14.0})

            def drop_runtime(self):
                pass

        events = []
        with mock.patch("zimage_consumer.engine.Engine", FakeEngine):
            status = precompile.run("snapshot", "profile", events.append, force=force)
        return status, events, images

    def test_a_check_that_passes_finishes_the_compile(self):
        status, events, images = self.run_compile()
        self.assertEqual((status, events[-1]["done"]), (0, True))
        self.assertEqual(precompile.state(self.dir), "compiled")
        self.assertEqual(self.read()["validated"]["counts"], len(precompile.token_counts(
            precompile.preset_sizes() + list(precompile.EXTREMES))))
        status, events, images = self.run_compile()
        self.assertTrue(events[-1].get("already"))
        self.assertEqual(images, [])

    def test_a_count_that_compiles_another_graph_leaves_it_unfinished(self):
        status, events, _ = self.run_compile(check=1)
        self.assertEqual(status, 3)
        self.assertFalse(events[-1]["done"])
        self.assertEqual(precompile.state_reason(self.dir),
                         ("stale", "the compile's check of every size did not finish"))
        self.assertEqual(precompile.recorded_call(self.dir), CALL)  # the image's call: the warm-up may use it
        status, events, images = self.run_compile()  # models compile runs again, not "already"
        self.assertEqual(len(images), 1)
        self.assertEqual(precompile.state(self.dir), "compiled")

    def test_out_of_memory_or_a_stop_during_the_check(self):
        for error in (torch.OutOfMemoryError("CUDA out of memory"), KeyboardInterrupt()):
            with self.subTest(error=type(error).__name__):
                with self.assertRaises(type(error)):
                    self.run_compile(check=error)
                self.assertEqual(precompile.state(self.dir), "stale")

    def test_a_forced_compile_that_fails_unmarks_an_earlier_one(self):
        self.run_compile()
        self.assertEqual(precompile.state(self.dir), "compiled")
        with self.assertRaises(KeyboardInterrupt):
            self.run_compile(check=KeyboardInterrupt(), force=True)
        self.assertEqual(precompile.state(self.dir), "stale")

    def test_an_image_that_recorded_no_call_is_not_finished(self):
        status, events, _ = self.run_compile(record_call=False)
        self.assertEqual(status, 3)
        self.assertIn("call", events[-1]["error"])
        self.assertEqual(precompile.state(self.dir), "stale")


# ---- 5 ----------------------------------------------------------------------------------

class WarmUpTakesTheGpu(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_a_measure_waits_for_the_warm_up(self):
        engine = ServerEngine()
        held, box = [], {}
        warm = engine.warm_compiled

        def warm_compiled(on_change=None):
            deadline = time.monotonic() + 5
            while "app" not in box and time.monotonic() < deadline:
                time.sleep(0.01)
            held.append(box["app"].gpu_lock.locked())
            return warm(on_change)

        engine.warm_compiled = warm_compiled
        app = box["app"] = App(engine, self.tmp)
        deadline = time.monotonic() + 5
        while not app.warming() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(app.warming())
        self.assertEqual(held, [True])
        # What exclusive() and the worker take first: not free while the GPU warms up.
        self.assertFalse(app.gpu_lock.acquire(timeout=0.3))
        engine.hold.set()
        self.assertTrue(app.gpu_lock.acquire(timeout=5))
        app.gpu_lock.release()
        self.assertEqual(engine.warm_state["state"], "warm")

    def test_the_warm_up_waits_for_a_task_that_holds_the_gpu(self):
        engine = ServerEngine()
        engine.hold.set()
        calls = []
        engine.warm_compiled = lambda on_change=None: calls.append(time.monotonic())
        app = App.__new__(App)
        app.engine, app.gpu_lock = engine, threading.Lock()
        app.changed = threading.Condition()
        app.version = 0
        app.gpu_lock.acquire()  # a calibration runs (exclusive)
        warming = threading.Thread(target=app._warm_compiled)
        warming.start()
        time.sleep(0.3)
        self.assertEqual(calls, [])
        app.gpu_lock.release()
        warming.join(5)
        self.assertEqual(len(calls), 1)


class UsersCacheReadFirst(unittest.TestCase):
    """6, found with it: PyTorch writes its default into ``TORCHINDUCTOR_CACHE_DIR`` when
    ``torch._dynamo.utils`` is imported. Read after that (tests/test_performance_gpu.py
    imported it before the engine), the default passed for the user's choice: the engine
    compiled into it, and the record of the cache beside the models no longer applied."""

    def test_the_engine_keeps_what_the_user_set_not_pytorchs_default(self):
        import subprocess
        import sys
        code = ("import os, zimage_consumer, torch._dynamo.utils\n"
                "print(repr(os.environ.get('TORCHINDUCTOR_CACHE_DIR')))\n"
                "from zimage_consumer import engine\n"
                "print(repr(engine.USER_INDUCTOR_CACHE))\n")
        repo = Path(__file__).resolve().parents[1]
        for given in (None, str(Path(tempfile.gettempdir()) / "zic-user-inductor")):
            environment = {k: v for k, v in os.environ.items() if k != "TORCHINDUCTOR_CACHE_DIR"}
            if given is not None:
                environment["TORCHINDUCTOR_CACHE_DIR"] = given
            out = subprocess.run([sys.executable, "-c", code], cwd=repo, env=environment, capture_output=True,
                                 text=True, timeout=300)
            lines = out.stdout.strip().splitlines()
            self.assertEqual(len(lines), 2, out.stderr)
            if given is None:
                self.assertNotEqual(lines[0], "None")  # PyTorch's default, written by the import
            self.assertEqual(lines[1], repr(given))


# ---- 15 ---------------------------------------------------------------------------------

class RetryStart(unittest.TestCase):
    def test_the_whole_request_starts_with_the_first_attempt(self):
        rss = SimpleNamespace(peak=6 * GiB, start=3 * GiB, private_peak=5 * GiB)
        with mock.patch.object(torch.cuda, "max_memory_reserved", return_value=0), \
                mock.patch.object(torch.cuda, "max_memory_allocated", return_value=0):
            failed = {"seconds": {"total": 9.0}, "memory": engine_module._peaks(rss)}
        self.assertEqual(failed["memory"]["process_rss_start_GiB"], 3.0)
        result = SimpleNamespace(seconds={"total": 20.0},
                                 memory={"process_rss_start_GiB": 5.25, "process_rss_peak_GiB": 7.0,
                                         "process_rss_GiB": 6.0})
        engine_module._whole_request(result, failed, 29.0)
        self.assertEqual(result.memory["process_rss_start_GiB"], 3.0)
        self.assertEqual(result.memory["last_attempt"]["process_rss_start_GiB"], 5.25)
        self.assertEqual(result.memory["process_rss_peak_GiB"], 7.0)
        self.assertIn("first attempt", result.memory["measured_from"])

    def test_a_failed_attempt_without_a_start_leaves_the_retry_s(self):
        result = SimpleNamespace(seconds={"total": 20.0}, memory={"process_rss_start_GiB": 5.25})
        engine_module._whole_request(result, {"memory": {}}, 29.0)
        self.assertEqual(result.memory["process_rss_start_GiB"], 5.25)


# ---- 16 ---------------------------------------------------------------------------------

class WithoutCuda(unittest.TestCase):
    """The compiled blocks on the CPU never wait for CUDA: a machine without a GPU (the
    negative controls' run with ``CUDA_VISIBLE_DEVICES=""``) runs these tests too."""

    def test_a_compiling_call_on_the_cpu(self):
        from zimage_consumer import compiled
        from tests.test_compiled import StubbedInductor, int8_block, run_blocks
        modules = [int8_block(0)]
        blocks = compiled.CompiledBlocks("w8a8")
        blocks.install(modules)
        no_gpu = RuntimeError("No CUDA GPUs are available")
        with mock.patch.object(torch.cuda, "synchronize", side_effect=no_gpu), StubbedInductor():
            run_blocks(blocks, modules, 96)
            blocks.keep_inputs = True
            run_blocks(blocks, modules, 128)
            self.assertEqual(blocks.check_tokens([64, 160]), 0)
        self.assertEqual(blocks.compiles, 1)
        self.assertGreater(blocks.seconds, 0)


if __name__ == "__main__":
    unittest.main()
