"""0.2.0's external review 5, the compile and the model manager (docs/release-notes-0.2.0.md):

P2-1. Clearing the compile's mark keeps the record's GPU, cache directory and entries.
P2-2. The install-time compile is finished only with one graph from its image, none more
      during its check, and the graph's files in the inductor's cache.
P2-3. One writer of graphs.json at a time across processes; a temporary file per writer;
      the mark set only on the compile's own record.
P2-4. ``models install pack:performance`` runs the compile whenever it can, and lets it
      answer "already".
P2-5. Stopping the server stops the manager's task, its processes and its worker.
P2-8. The compile is queued once its last need is there, in any order.
P3-3. ``tools/negative_controls.py --only`` with nothing to select fails at once.

On the CPU, with the engine and the subprocesses faked."""

import contextlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from unittest import mock

from zimage_consumer import budget, downloads, models, precompile, triton_setup
from zimage_consumer.downloads import Manager, Refused, Task

from tests.test_codex_engine import CompileRun, TempDir
from tests.test_precompile import complete, own_cache, versions
from tests.test_warmup import CALL, FakeBlocks, engine_at

REPO = Path(__file__).resolve().parents[1]
GRAPH = budget.COMPILED_GRAPH


# ---- P2-1 -------------------------------------------------------------------------------

class ClearingTheMark(TempDir):
    def test_a_record_for_another_cache_stays_another_caches(self):
        self.entry("aotautograd/k/e")
        record = complete(self.dir, inductor=str(self.dir / "elsewhere"))
        self.write(record)
        why = precompile.state_reason(self.dir)
        self.assertEqual(why, ("stale", "the inductor's cache directory changed since the compile"))
        self.assertTrue(precompile.set_validated(self.dir, None))
        after = self.read()
        self.assertNotIn("validated", after)
        for field in ("inductor", "entries", "device", "call", "graphs"):
            self.assertEqual(after.get(field), record.get(field), field)
        # What the planner and the warm-up read: still another cache's graph.
        self.assertEqual(precompile.cached_graphs(self.dir), set())
        self.assertIsNone(precompile.recorded_call(self.dir))

    def test_the_entries_and_the_gpu_are_kept(self):
        self.entry("aotautograd/k/e")
        with mock.patch.object(precompile, "device", return_value="GPU A sm_86"):
            record = complete(self.dir)
        self.write(record)
        self.entry("aotautograd/other/e")  # written since: not the record's
        with mock.patch.object(precompile, "device", return_value="GPU B sm_89"):
            precompile.set_validated(self.dir, None)
            self.assertEqual(precompile.state_reason(self.dir), ("stale", "the GPU changed since the compile"))
        self.assertEqual(self.read()["entries"], record["entries"])
        self.assertEqual(self.read()["device"], "GPU A sm_86")

    def test_a_compile_stopped_before_its_image_leaves_the_old_record_as_it_was(self):
        self.entry("aotautograd/k/e")
        record = complete(self.dir, inductor=str(self.dir / "elsewhere"))
        self.write(record)
        with self.assertRaises(KeyboardInterrupt):
            CompileRun.run_compile(self, check=0, stop_before_image=True)
        self.assertEqual({k: v for k, v in self.read().items()},
                         {k: v for k, v in record.items() if k != "validated"})
        self.assertEqual(precompile.cached_graphs(self.dir), set())


# ---- P2-2 -------------------------------------------------------------------------------

class NoGraphNoCompile(TempDir):
    run_compile = CompileRun.run_compile

    def test_torch_compile_disabled(self):
        # TORCH_COMPILE_DISABLE=1: the image runs eagerly and records its call, no graph.
        status, events, images = self.run_compile(graphs=0)
        self.assertEqual(status, 3)
        self.assertFalse(events[-1]["done"])
        self.assertIn("TORCH_COMPILE_DISABLE", events[-1]["error"])
        self.assertEqual(precompile.state(self.dir), "stale")
        status, events, images = self.run_compile(graphs=0)  # not "already" either
        self.assertEqual(len(images), 1)

    def test_an_empty_cache(self):
        # The cache disabled: the graph compiled, nothing on the disk for the next process.
        status, events, _ = self.run_compile(cached=False)
        self.assertEqual(status, 3)
        self.assertIn("inductor's cache", events[-1]["error"])
        self.assertEqual(precompile.state(self.dir), "stale")

    def test_compile_disabled_and_an_empty_cache(self):
        status, events, _ = self.run_compile(graphs=0, cached=False)
        self.assertEqual(status, 3)
        self.assertEqual(precompile.state(self.dir), "stale")
        self.assertNotIn("validated", self.read())

    def test_two_graphs_from_the_image(self):
        status, events, _ = self.run_compile(graphs=2)
        self.assertEqual(status, 3)
        self.assertIn("2 graphs", events[-1]["error"])

    def test_one_graph_with_its_file_is_finished_and_named(self):
        status, events, _ = self.run_compile()
        self.assertEqual(status, 0)
        self.assertEqual(events[-1]["graphs"], 1)
        mark = self.read()["validated"]
        self.assertEqual(len(mark["entries"]), 1)
        self.assertTrue(mark["entries"][0].startswith("aotautograd/zicfakekey"))
        self.assertEqual(precompile.state(self.dir), "compiled")
        # Then a run that finds it in the cache: the key it was looked up under names it.
        status, events, images = self.run_compile(force=True)
        self.assertEqual((status, len(images)), (0, 1))
        self.assertEqual(self.read()["validated"]["entries"], mark["entries"])

    def test_a_mark_without_the_graphs_files_is_not_compiled(self):
        self.write(complete(self.dir, validated={"counts": 40}))  # an earlier build's mark
        self.assertEqual(precompile.state(self.dir), "stale")
        self.write(complete(self.dir, validated={"counts": 40, "entries": ["aotautograd/gone/e"]}))
        self.assertEqual(precompile.state(self.dir), "stale")
        self.write(complete(self.dir, entries=[]))
        self.assertEqual(precompile.state_reason(self.dir),
                         ("stale", "the inductor's cache held no compiled graph when the record was written"))
        self.assertEqual(precompile.cached_graphs(self.dir), set())

    def test_the_cache_keys_are_read_from_the_inductors_log(self):
        import logging
        self.entry("aotautograd/akey/e")
        self.entry("fxgraph/ke/fkey/e")
        self.entry("aotautograd/unrelated/e")
        with precompile.cache_keys() as keys:
            logging.getLogger(precompile.CACHE_LOGGERS[0]).info("AOTAutograd cache hit for key %s", "akey")
            logging.getLogger(precompile.CACHE_LOGGERS[1]).info("fx graph cache hit for key %s", "fkey")
        self.assertEqual(keys, ["akey", "fkey"])
        self.assertEqual(precompile.graph_entries(self.cache, keys), ["aotautograd/akey/e", "fxgraph/ke/fkey/e"])
        # The loggers as they were: INFO not let through where it was not before.
        for name in precompile.CACHE_LOGGERS:
            self.assertEqual(logging.getLogger(name).filters, [])


# ---- P2-3 -------------------------------------------------------------------------------

HOLD = textwrap.dedent("""
    import sys, time
    from zimage_consumer import precompile
    with precompile.record_lock(sys.argv[1]):
        print("held", flush=True)
        time.sleep(float(sys.argv[2]))
""")


class OneWriter(TempDir):
    def hold(self, seconds=4.0):
        """Another process holding the record's lock (a compile on the command line)."""
        process = subprocess.Popen([sys.executable, "-c", HOLD, str(self.dir), str(seconds)], cwd=REPO,
                                   stdout=subprocess.PIPE, text=True)
        self.addCleanup(process.stdout.close)
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        self.assertEqual(process.stdout.readline().strip(), "held")
        return process

    def test_a_compile_meanwhile_is_refused_not_run_beside(self):
        self.hold()
        with mock.patch.object(precompile, "BUSY_WAIT", 0.2):
            status, events, images = CompileRun.run_compile(self)
        self.assertEqual(status, 4)
        self.assertIn("another z-image-consumer", events[-1]["error"])
        self.assertEqual(images, [])

    def test_an_image_meanwhile_leaves_the_record_to_the_compile(self):
        self.write(complete(self.dir))
        before = self.read()
        self.hold()
        engine = engine_at(self.dir, FakeBlocks())
        engine.blocks.spec = {**CALL, "heads": 31}
        started = time.monotonic()
        engine._remember_compiled({GRAPH})  # neither waits for a minute nor fails the image
        self.assertLess(time.monotonic() - started, precompile.RECORD_WAIT + 2)
        self.assertEqual(self.read(), before)
        self.assertIn(GRAPH, engine.compiled_keys)

    def test_the_writes_wait_for_each_other(self):
        self.entry("aotautograd/k/e")
        self.write(complete(self.dir))
        process = self.hold(1.5)
        started = time.monotonic()
        self.assertTrue(precompile.set_validated(self.dir, None))
        self.assertGreater(time.monotonic() - started, 0.5)  # after the other process let go
        process.wait()

    def test_each_writer_its_own_temporary_file(self):
        written = []
        real = models.write_json

        def spy(path, data, **dump):
            written.append(path)
            return real(path, data, **dump)

        with mock.patch.object(models, "write_json", side_effect=spy):
            self.assertTrue(precompile.write_record(self.dir, {"graphs": [GRAPH]}))
        self.assertEqual(written, [self.dir / precompile.GRAPHS])
        self.assertEqual(sorted(p.name for p in self.dir.iterdir() if p.name.endswith(".tmp")), [])

    def test_many_threads_write_and_none_is_lost_or_fails(self):
        self.entry("aotautograd/k/e")
        results = []

        def write(n):
            results.append(precompile.write_record(self.dir, {"graphs": [GRAPH], "call": {"inputs": [], "n": n}}))

        threads = [threading.Thread(target=write, args=(n,)) for n in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        self.assertEqual(results, [True] * 8)
        self.assertIn(self.read()["call"]["n"], range(8))

    def test_the_mark_only_on_the_compiles_own_record(self):
        self.entry("aotautograd/k/e")
        check = {"counts": 28, "entries": ["aotautograd/k/e"]}
        self.write(complete(self.dir, validated=None))
        # Another process wrote another call since the image: not this compile's record.
        self.write({**self.read(), "call": {**CALL, "heads": 31}})
        self.assertIn("another process", precompile.mark(self.dir, check, call=CALL))
        self.assertIsNone(self.read().get("validated"))
        # ... or the record of another cache directory.
        self.write(complete(self.dir, validated=None, call=CALL, inductor=str(self.dir / "x")))
        self.assertIn("directory", precompile.mark(self.dir, check, call=CALL))
        # ... or one that does not list the graph's files.
        self.write(complete(self.dir, validated=None, call=CALL))
        self.assertIn("files", precompile.mark(self.dir, {"counts": 28, "entries": ["aotautograd/z/e"]}, call=CALL))
        self.assertIsNone(precompile.mark(self.dir, check, call=CALL))
        self.assertEqual(precompile.state(self.dir), "compiled")

    def test_the_lock_is_entered_again_by_its_holder(self):
        with precompile.record_lock(self.dir):
            with precompile.record_lock(self.dir, timeout=0.1):
                self.assertTrue(precompile.write_record(self.dir, {"graphs": []}))
        other = []
        with precompile.record_lock(self.dir):
            thread = threading.Thread(target=lambda: other.append(_try_lock(self.dir)))
            thread.start()
            thread.join(5)
        self.assertEqual(other, [False])  # another thread of the process waits like another process


RUN_AS_MAIN = textwrap.dedent("""
    import runpy, sys
    from zimage_consumer import precompile
    from zimage_consumer.precompile import record_lock

    def run(snapshot, profile, emit, force=False, compile_dir=None):
        # What the compile's image does inside the compile (Engine._remember_compiled):
        # enter the lock the compile holds, through the package's module.
        with record_lock(compile_dir):
            with precompile.record_lock(compile_dir, timeout=0.5):
                print("entered", flush=True)
        return 0

    precompile.run = run
    sys.argv = ["precompile", "snapshot", "profile", "--compile-dir", sys.argv[1]]
    runpy.run_module("zimage_consumer.precompile", run_name="__main__")
""")


class RunAsAModule(TempDir):
    def test_python_m_runs_the_packages_module(self):
        # ``python -m zimage_consumer.precompile`` (the manager's subprocess) runs this file
        # as __main__: without handing over to the package's module, the compile held one
        # lock and its image waited for another, and the record was never written.
        done = subprocess.run([sys.executable, "-c", RUN_AS_MAIN, str(self.dir)], cwd=REPO, capture_output=True,
                              text=True, timeout=120)
        self.assertEqual((done.returncode, done.stdout.strip()), (0, "entered"), done.stderr[-2000:])


def _try_lock(directory):
    try:
        with precompile.record_lock(directory, timeout=0.2):
            return True
    except TimeoutError:
        return False


# ---- P2-4 -------------------------------------------------------------------------------

class InstallThenCompile(unittest.TestCase):
    """The command line asks the compile's subprocess whenever ConvRot, Triton and the
    machine profile are there: its parent has not initialised CUDA and cannot see that the
    GPU changed (``precompile.device``), the subprocess does."""

    def run_cli(self, compile_state, ready=(True, True, True)):
        from zimage_consumer import __main__ as cli
        asked = []
        convrot, triton, profile = ready

        class FakeManager:
            def __init__(self, root, profile=None):
                self.registry = mock.Mock(available=lambda id_: convrot, triton_ok=lambda: triton)
                self.profile = mock.Mock(is_file=lambda: profile)

            def install(self, target):
                raise downloads.NothingToDo("already installed")

            def compile_blockers(self):
                return [] if convrot and triton and profile else ["something is missing"]

            def compile_ready(self):
                return not self.compile_blockers()

            def shutdown(self):
                pass

            def precompile(self):
                asked.append("compile")
                task = Task("compile", "transformer-convrot")
                task.status, task.note = "done", "ConvRot is compiled already for this PyTorch, Triton, GPU and cache"
                return task

            def wait(self, task, timeout=None):
                return True

            def compile_state(self):
                return compile_state

        printed = []
        with mock.patch("zimage_consumer.downloads.Manager", FakeManager), \
                mock.patch("builtins.print", side_effect=lambda *a, **k: printed.append(" ".join(map(str, a)))):
            cli.main(["models", "install", "pack:performance"])
        return asked, printed

    def test_a_record_from_another_gpu_reads_compiled_here_and_the_subprocess_is_asked(self):
        asked, printed = self.run_cli({"state": "compiled", "needed": False, "ready": True})
        self.assertEqual(asked, ["compile"])
        self.assertIn("compiled already", printed[-1])

    def test_not_ready(self):
        for ready in ((True, False, True), (True, True, False), (False, True, True)):
            with self.subTest(ready=ready):
                asked, _ = self.run_cli({"state": "missing", "needed": False, "ready": False}, ready)
                self.assertEqual(asked, [])


# ---- P2-8 -------------------------------------------------------------------------------

class CompileWhenReady(unittest.TestCase):
    """The compile queued once, after whichever of its needs comes last: ConvRot installed,
    Triton checked, the machine measured."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)
        own_cache(self, self.root / ".zic-compile")
        self.profile = self.root / "profile.json"
        self.manager = Manager(self.root, profile=self.profile)
        self.have = {"convrot": False, "triton": False, "text": False}
        self.commands = []

        def run(task, command, timeout=None, on_line=None):
            self.commands.append(command)
            if command[1:3] == ["-m", "zimage_consumer.precompile"]:
                on_line(json.dumps({"done": True, "seconds": 30.0}) + "\n")
            elif Path(command[1]).name == "calibrate.py" and "--convrot-only" not in command:
                self.profile.write_text("{}", encoding="utf-8")

        def install_all(task):
            if "transformer-convrot" in task.components:
                self.have["convrot"] = True
            if "text-encoder-bf16" in task.components:
                self.have["text"] = True

        def triton(task):
            self.have["triton"] = True
            Manager._triton(self.manager, task)

        for patch in (mock.patch.object(self.manager, "_run", side_effect=run),
                      mock.patch.object(self.manager, "_install_all", side_effect=install_all),
                      mock.patch.object(self.manager, "_triton", side_effect=triton),
                      mock.patch.object(self.manager, "_calibration_weights", return_value=self.root),
                      mock.patch.object(self.manager.registry, "installed",
                                        side_effect=lambda: {"base"} | ({"text-encoder-bf16"} if self.have["text"]
                                                                        else set())),
                      mock.patch.object(self.manager.registry, "available",
                                        side_effect=lambda id_: id_ == "transformer-convrot" and self.have["convrot"]),
                      mock.patch.object(type(self.manager.registry), "triton_ok",
                                        lambda registry: self.have["triton"]),
                      mock.patch.object(triton_setup, "pin", return_value=None)):
            patch.start()
            self.addCleanup(patch.stop)

    def step(self, name):
        if name == "convrot":
            task = Task("install", "pack:performance", ["transformer-convrot"])
            self.manager._enqueue(task)
        elif name == "text":
            task = Task("install", "text-encoder-bf16", ["text-encoder-bf16"])
            self.manager._enqueue(task)
        elif name == "triton":
            task = self.manager.install_triton()
        else:
            task = self.manager.calibrate()
        self.assertTrue(self.manager.wait(task, timeout=30))
        self.assertEqual(task.status, "done", task.error)
        self.idle()

    def idle(self):
        deadline = time.monotonic() + 30
        while (self.manager.current is not None or self.manager.queue) and time.monotonic() < deadline:
            time.sleep(0.02)

    def compiles(self):
        return sum(c[1:3] == ["-m", "zimage_consumer.precompile"] for c in self.commands)

    def test_every_order(self):
        import itertools
        # The text encoder among them: installed last, it left the compile unqueued
        # (0.2.0's external review 6).
        for order in itertools.permutations(("convrot", "triton", "profile", "text")):
            with self.subTest(order=order):
                self.commands.clear()
                self.have.update(convrot=False, triton=False, text=False)
                self.profile.unlink(missing_ok=True)
                for i, name in enumerate(order):
                    self.step(name)
                    self.assertEqual(self.compiles(), 1 if i == 3 else 0, (order, name))

    def test_queued_once(self):
        self.have.update(convrot=True, triton=True, text=True)
        self.profile.write_text("{}", encoding="utf-8")
        gate = threading.Event()
        self.manager.exclusive = lambda task, drop=False: _waiting(gate)
        first = self.manager.precompile()
        self.assertIs(self.manager.precompile(), first)  # Compile now again: the same task
        self.assertIs(self.manager._schedule_compile(), first)
        gate.set()
        self.assertTrue(self.manager.wait(first, timeout=30))
        self.assertEqual(self.compiles(), 1)

    def test_nothing_queued_when_it_is_compiled(self):
        self.have.update(convrot=True, triton=True, text=True)
        self.profile.write_text("{}", encoding="utf-8")
        self.have.update(text=True)
        self.assertIsNotNone(self.manager._schedule_compile())  # ready and not compiled: queued ...
        self.idle()
        self.commands.clear()
        with mock.patch.object(precompile, "state_reason", return_value=("compiled", None)):
            self.assertIsNone(self.manager._schedule_compile())  # ... compiled: not
        self.idle()
        self.assertEqual(self.compiles(), 0)


@contextlib.contextmanager
def _waiting(gate):
    gate.wait(30)
    yield


# ---- P2-5 -------------------------------------------------------------------------------

SLOW = "import time\nprint('started', flush=True)\ntime.sleep(120)\n"


class StopTheManager(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)
        self.manager = Manager(self.root, profile=self.root / "profile.json")

    def test_the_running_task_its_process_and_the_worker_stop(self):
        started = threading.Event()
        pids = []

        def compile_task(task):
            def line(text):
                started.set()
            # A subprocess as the compile's: in a session of its own on POSIX.
            with mock.patch("zimage_consumer.downloads.subprocess.Popen", side_effect=_recording(pids)):
                self.manager._run(task, [sys.executable, "-c", SLOW], on_line=line)

        with mock.patch.object(self.manager, "_precompile", side_effect=compile_task), \
                mock.patch.object(type(self.manager.registry), "triton_ok", lambda registry: True), \
                mock.patch.object(self.manager.registry, "available", return_value=True):
            (self.root / "profile.json").write_text("{}", encoding="utf-8")
            task = self.manager.precompile()
            queued = Task("calibrate", "x")
            self.manager._enqueue(queued)
            self.assertTrue(started.wait(30))
            worker = self.manager._worker
            started_at = time.monotonic()
            self.assertTrue(self.manager.shutdown(timeout=30))
        self.assertLess(time.monotonic() - started_at, 25)
        self.assertEqual(task.status, "cancelled")
        self.assertEqual(queued.status, "cancelled")
        self.assertFalse(worker.is_alive())
        self.assertTrue(pids)
        self.assertFalse(_alive(pids[0]))
        with self.assertRaises(Refused):  # nothing new once stopped
            self.manager._enqueue(Task("calibrate", "x"))

    def test_an_idle_manager(self):
        self.assertTrue(self.manager.shutdown(timeout=5))

    def test_the_server_stops_it_on_exit(self):
        from zimage_consumer import server
        for name in ("app", "hosts"):
            if name in vars(server.Handler):
                self.addCleanup(setattr, server.Handler, name, vars(server.Handler)[name])
        manager = mock.Mock()
        fake = mock.Mock()
        fake.serve_forever.side_effect = KeyboardInterrupt
        with mock.patch.object(server, "Server", return_value=fake), \
                mock.patch.object(server, "start_app", return_value=mock.Mock(out=Path("."))), \
                mock.patch("builtins.print"):
            server.serve(lambda: None, manager=manager)
        manager.shutdown.assert_called_once()
        fake.server_close.assert_called_once()


def _recording(pids):
    real = subprocess.Popen

    def popen(*args, **kwargs):
        process = real(*args, **kwargs)
        pids.append(process.pid)
        return process
    return popen


def _alive(pid):
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:  # a zombie not yet reaped by its parent is not running
        with open(f"/proc/{pid}/stat") as stat:
            return stat.read().split()[2] != "Z"
    except OSError:
        return True


# ---- P3-3 -------------------------------------------------------------------------------

def _controls():
    sys.path.insert(0, str(REPO / "tools"))
    import negative_controls
    return negative_controls


class ControlsSelector(unittest.TestCase):
    def test_an_unmatched_or_empty_selector_selects_nothing_and_fails(self):
        controls = _controls()
        for argv in (["--only", "ZZ-NOPE"], ["--only"], ["--only", ","], ["--only", "PC1", "ZZ-NOPE"],
                     ["--only", "--no-weights"], ["--no-weights", "--only"]):
            with self.subTest(argv=argv), self.assertRaises(ValueError) as refused:
                controls.selected(argv)
            self.assertIn("--only", str(refused.exception))

    def test_what_it_selects(self):
        controls = _controls()
        self.assertEqual(controls.selected(["--no-weights"]), controls.MUTATIONS)
        chosen = controls.selected(["--only", "PC1,PC2", "--no-weights"])
        self.assertEqual([m[0][:3] for m in chosen], ["PC1", "PC2"])


class ControlsSelectorCommand(unittest.TestCase):
    def test_the_runner_exits_2_before_copying_anything(self):
        before = set(Path(tempfile.gettempdir()).glob("zic-negative-*"))
        done = subprocess.run([sys.executable, str(REPO / "tools" / "negative_controls.py"), "--no-weights",
                               "--only", "ZZ-NOPE"], cwd=REPO, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertEqual(done.stdout, "")
        self.assertIn("no control starts with ZZ-NOPE", done.stderr)
        self.assertEqual(set(Path(tempfile.gettempdir()).glob("zic-negative-*")), before)


if __name__ == "__main__":
    unittest.main()
