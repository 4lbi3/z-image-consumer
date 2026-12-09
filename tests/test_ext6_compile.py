"""0.2.0's external review 6, the compile and the model manager (docs/release-notes-0.2.0.md), each
fixed as an invariant enforced at one point, and every path to that point tested:

P2-2, P2-3. A compiled graph is trusted only on positive evidence, read once: ``precompile.load``
      reads ``graphs.json`` once and returns the record only when the inductor's cache serves
      its graph here, named by the compiled blocks' own cache keys
      (``CompiledBlocks.cache_keys``). Anything uncertain is not compiled: stale, priced cold,
      no warm-up. Every reader takes the record from it.
P2-4. One readiness, ``Manager.compile_blockers``: ConvRot, Triton, a text encoder and the
      machine profile. The scheduler, Compile now, the Models panel and the command line ask
      it, and it is asked again after every task that finishes.
P2-5. No process the manager started outlives it: every one is started as a
      ``downloads.ProcessTree`` (a process group led by a guard, or a Job Object) and stopped
      as a whole, every way out of the server and of ``models`` leads to one shutdown
      (``downloads.stopped_on_exit``), and a server killed outright still takes them along.

On the CPU, with the engine faked; the process trees are real."""

import contextlib
import itertools
import json
import logging
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from unittest import mock

from zimage_consumer import budget, compiled, downloads, precompile
from zimage_consumer.downloads import Manager, ProcessTree, Refused, Task

from tests.test_codex_engine import TempDir
from tests.test_precompile import GPU, VERSIONS, complete
from tests.test_warmup import CALL, FakeBlocks, engine_at

REPO = Path(__file__).resolve().parents[1]
GRAPH = budget.COMPILED_GRAPH
POSIX = os.name != "nt"


def planned_compile_s(directory):
    """What the planner charges the first ConvRot image of a process for the graph, with
    what the engine reads of the record in ``directory`` (``Engine.compiled_cached``)."""
    from tests import synthetic
    from zimage_consumer.engine import Engine
    engine = Engine.__new__(Engine)
    engine.compile_dir = Path(directory)
    plan = budget.plan(synthetic.inventory(), synthetic.laptop(), 1024, 1024, 5.5, 8.0, mode="performance",
                       convrot=synthetic.convrot(), allowed={"dit": {"convrot"}, "text": {"bf16"}},
                       compiled=set(), compiled_cached=engine.compiled_cached())
    return plan["seconds"]["compile"]


# ---- P2-2, P2-3: trusted only on positive evidence, read once ---------------------------

class Trust(TempDir):
    """Every kind of record, and every reader's answer: trusted (the graph served from the
    cache: priced as a load, warmed up at start) or not (priced cold, no warm-up, stale)."""

    def setUp(self):
        super().setUp()
        self.entry("aotautograd/k/e")  # the compiled blocks' graph, under its key k
        cold, cached = planned_compile_s(self.dir / "none"), None
        self.write(complete(self.dir, keys=["k"]))
        cached = planned_compile_s(self.dir)
        self.assertLess(cached, cold)
        self.cold, self.cached = cold, cached

    def cases(self):
        """(name, how the record and the cache are made, trusted)."""
        other = "fxgraph/ot/other/e"  # a graph of another program sharing the cache directory

        def own():
            self.write(complete(self.dir, keys=["k"]))

        def reviewers_case():  # the key logged has no file; a file of another key has
            self.entry(other)
            self.write(complete(self.dir, keys=["k-cold"]))

        def eager():  # no key at all (torch.compile disabled), other graphs in the cache
            self.entry(other)
            self.write(complete(self.dir, keys=[]))

        def others_named():  # the graph's file, and another's named as if it were the graph's
            self.entry(other)
            self.write(complete(self.dir, keys=["k"], entries=["aotautograd/k/e", other]))

        def earlier_build():  # every file of the directory, no key (0.2.0 before review 6)
            record = complete(self.dir, keys=["k"])
            del record["keys"]
            self.write(record)

        def file_gone():
            self.write(complete(self.dir, keys=["k"]))
            (self.cache / "aotautograd/k/e").unlink()

        def another_gpu():
            with mock.patch.object(precompile, "device", return_value="GPU A sm_86"):
                self.write(complete(self.dir, keys=["k"]))
            self.gpu = "GPU B sm_89"

        def no_gpu_recorded():  # read by a process that knows its GPU
            self.write(complete(self.dir, keys=["k"], device=None))
            self.gpu = "GPU A sm_86"

        def gpu_unknown_here():  # no CUDA in this process, no nvidia-smi to say (the command line, setup mode)
            self.write(complete(self.dir, keys=["k"]))
            self.gpu = None

        def another_directory():
            self.write(complete(self.dir, keys=["k"], inductor=str(self.dir / "elsewhere")))

        def other_versions():
            self.write(complete(self.dir, keys=["k"], triton="3.8.0"))

        def static_graphs():
            self.write(complete(self.dir, keys=["k"], graphs=[4096, 4160]))

        def malformed():
            self.write('{"graphs": [', raw=True)

        def missing():
            (self.dir / precompile.GRAPHS).unlink()

        return [("own", own, True), ("reviewer's case", reviewers_case, False), ("eager", eager, False),
                ("others named", others_named, False), ("earlier build", earlier_build, False),
                ("file gone", file_gone, False), ("another GPU", another_gpu, False),
                ("no GPU recorded", no_gpu_recorded, False), ("GPU unknown here", gpu_unknown_here, False),
                ("another directory", another_directory, False),
                ("other versions", other_versions, False), ("static graphs", static_graphs, False),
                ("malformed", malformed, False), ("missing", missing, False)]

    def test_every_reader_agrees(self):
        for name, make, trusted in self.cases():
            with self.subTest(case=name):
                shutil.rmtree(self.cache, ignore_errors=True)
                self.entry("aotautograd/k/e")
                self.gpu = GPU
                make()
                with mock.patch.object(precompile, "device", return_value=self.gpu):
                    record, why = precompile.load(self.dir)
                    self.assertEqual(record is not None, trusted, why)
                    self.assertEqual(why is None, trusted)
                    # The planner's price, the user-visible effect.
                    self.assertAlmostEqual(planned_compile_s(self.dir), self.cached if trusted else self.cold, 2)
                    self.assertEqual(precompile.cached_graphs(self.dir), {GRAPH} if trusted else set())
                    # The warm-up's call, and the warm-up itself.
                    self.assertEqual(precompile.recorded_call(self.dir), {"inputs": []} if trusted else None)
                    engine = engine_at(self.dir, FakeBlocks())
                    self.assertEqual(engine.warm_compiled()["state"], "warm" if trusted else "off")
                    # The Models panel and the command line (the manager reads state_reason).
                    state, reason = precompile.state_reason(self.dir)
                    self.assertEqual(state, "compiled" if trusted else "missing" if name == "missing" else "stale")
                    self.assertEqual(reason is None, trusted)
                    # The compile's mark: never on a record that is not trusted.
                    if not trusted and name != "missing":
                        self.assertIsNotNone(precompile.mark(self.dir, {"entries": ["aotautograd/k/e"]}))


class Attribution(TempDir):
    """The graph's files are named by its own cache keys, never by what is new or present in
    the directory."""

    def test_the_reviewers_case_names_nothing(self):
        before = precompile.cache_entries(self.cache)
        self.entry("fxgraph/ot/other/e")  # new since the image started, another key's
        self.assertEqual(precompile.graph_entries(self.cache, ["k"]), [])
        self.assertEqual(precompile.graph_entries(self.cache, []), [])
        self.assertEqual(before, [])

    def test_only_the_keys_files(self):
        self.entry("aotautograd/k/e")
        self.entry("fxgraph/kx/fkx/e")
        self.entry("aotautograd/other/e")
        self.assertEqual(precompile.graph_entries(self.cache, ["k", "fkx"]), ["aotautograd/k/e", "fxgraph/kx/fkx/e"])

    def test_the_compile_with_its_key_but_no_file_is_not_finished(self):
        from tests.test_codex_engine import CompileRun
        self.entry("fxgraph/ot/other/e")  # another program's, written during the image
        status, events, _ = CompileRun.run_compile(self, cached=False)
        self.assertEqual(events[-1]["entries"], 0)
        self.assertEqual(status, 3)
        self.assertIn("inductor's cache", events[-1]["error"])
        self.assertEqual(precompile.state(self.dir), "stale")
        self.assertAlmostEqual(planned_compile_s(self.dir), planned_compile_s(self.dir / "none"), 2)

    def test_the_compiled_blocks_keep_the_keys_of_their_own_compile_only(self):
        from tests.test_compiled import StubbedInductor, int8_block, run_blocks
        log = logging.getLogger(precompile.CACHE_LOGGERS[1])

        def compile_fx(graph, example_inputs):
            log.info("fx graph cache miss for key %s", "fblocks")
            return graph.forward

        modules = [int8_block(0)]
        blocks = compiled.CompiledBlocks("w8a8")
        blocks.install(modules)
        log.info("fx graph cache hit for key %s", "fbefore")  # another graph's lookup, outside the blocks' compile
        with StubbedInductor(), mock.patch("torch._inductor.compile_fx.compile_fx", compile_fx):
            run_blocks(blocks, modules, 64)
            run_blocks(blocks, modules, 96)  # the same graph: no lookup
        log.info("fx graph cache hit for key %s", "fafter")
        self.assertEqual((blocks.compiles, blocks.cache_keys), (1, ["fblocks"]))


class Images(TempDir):
    """What an image writes (``Engine._remember_compiled``), and how it is priced after."""

    def image(self, keys=()):
        engine = engine_at(self.dir, FakeBlocks(keys=keys))
        engine.blocks.spec = CALL
        engine._remember_compiled({GRAPH})
        return engine

    def test_an_eager_image_beside_other_graphs_is_priced_cold(self):
        self.entry("fxgraph/ot/other/e")
        self.image(keys=())
        self.assertEqual(self.read()["entries"], [])
        self.assertEqual(precompile.cached_graphs(self.dir), set())
        self.assertAlmostEqual(planned_compile_s(self.dir), planned_compile_s(self.dir / "none"), 2)

    def test_an_image_names_its_own_keys_files(self):
        self.entry("aotautograd/k/e")
        self.entry("fxgraph/ot/other/e")
        self.image(keys=["k"])
        self.assertEqual((self.read()["keys"], self.read()["entries"]), (["k"], ["aotautograd/k/e"]))
        self.assertEqual(precompile.cached_graphs(self.dir), {GRAPH})
        self.assertEqual(precompile.recorded_call(self.dir), CALL)

    def test_an_image_without_keys_keeps_a_trusted_records(self):
        self.entry("aotautograd/k/e")
        self.write(complete(self.dir, keys=["k"]))
        engine = engine_at(self.dir, FakeBlocks())
        engine.blocks.spec = {**CALL, "heads": 31}  # rewritten: another call
        engine._remember_compiled({GRAPH})
        self.assertEqual(self.read()["keys"], ["k"])
        self.assertEqual(precompile.state(self.dir), "compiled")

    def test_an_image_whose_own_keys_name_no_file_drops_the_records(self):
        # The record's key k has its file; this process looked the graph up under k2 and
        # left nothing (its cache write failed): k is not the key used here.
        self.entry("aotautograd/k/e")
        self.write(complete(self.dir, keys=["k"]))
        self.image(keys=["k2"])
        self.assertEqual(self.read()["keys"], ["k2"])
        self.assertEqual(precompile.cached_graphs(self.dir), set())
        self.assertEqual(precompile.state(self.dir), "stale")

    def test_an_image_whose_key_left_no_file(self):
        self.image(keys=["k"])  # the cache disabled
        self.assertEqual(precompile.cached_graphs(self.dir), set())
        self.assertIsNone(precompile.recorded_call(self.dir))


class OneRead(TempDir):
    """Every reader reads graphs.json once, and takes the graph, its provenance and its call
    from that one read."""

    def readers(self):
        from zimage_consumer.engine import Engine
        engine = Engine.__new__(Engine)
        engine.compile_dir = self.dir
        root = self.dir.parent / (self.dir.name + "-models")
        manager = Manager(root)
        manager.registry.root = root

        def record_compiled():
            image = engine_at(self.dir, FakeBlocks(keys=["k"]))
            image.blocks.spec = {**CALL, "heads": 33}
            image._record_compiled({GRAPH}, image.blocks.spec, ["k"])

        def compile_state():
            with mock.patch.object(type(manager), "compile_dir", property(lambda m: self.dir)):
                manager.compile_state()

        return [("cached_graphs", lambda: precompile.cached_graphs(self.dir)),
                ("recorded_call", lambda: precompile.recorded_call(self.dir)),
                ("state_reason", lambda: precompile.state_reason(self.dir)),
                ("mark", lambda: precompile.mark(self.dir, {"entries": ["aotautograd/k/e"]})),
                ("Engine.compiled_cached", engine.compiled_cached),
                ("Engine.warm_compiled", lambda: engine_at(self.dir, FakeBlocks()).warm_compiled()),
                ("Engine._record_compiled", record_compiled),
                ("Manager.compile_state", compile_state)]

    def test_each_reader_reads_once(self):
        self.entry("aotautograd/k/e")
        for name, read in self.readers():
            with self.subTest(reader=name):
                self.write(complete(self.dir, keys=["k"]))
                real = precompile.read_record
                with mock.patch.object(precompile, "read_record", side_effect=real) as reads:
                    read()
                self.assertEqual(reads.call_count, 1)

    def test_the_reviewers_two_snapshots(self):
        # GPU A here; the record replaced by GPU B's between two reads.
        self.entry("aotautograd/k/e")
        with mock.patch.object(precompile, "device", return_value="GPU A sm_86"):
            a = complete(self.dir, keys=["k"], call={**CALL, "heads": 1})
        b = {**a, "device": "GPU B sm_89", "call": {**CALL, "heads": 2}}
        self.write(a)
        with mock.patch.object(precompile, "device", return_value="GPU A sm_86"):
            for first, second, expected in ((a, b, 1), (b, a, None)):
                with self.subTest(first=first["device"]), \
                        mock.patch.object(precompile, "read_record", side_effect=[first, second]):
                    call = precompile.recorded_call(self.dir)
                    self.assertEqual(call and call["heads"], expected)


# ---- P2-4: one readiness ------------------------------------------------------------------

NEEDS = ("convrot", "triton", "text", "profile")


class Readiness(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)
        self.profile = self.root / "profile.json"
        self.manager = Manager(self.root, profile=self.profile)
        self.have = set()
        self.commands = []

        def available(id_):
            return {"transformer-convrot": "convrot", "text-encoder-bf16": "text", "base": "base"}.get(id_) in \
                self.have | {"base"}

        def run(task, command, timeout=None, on_line=None):
            self.commands.append(command)
            if command[1:3] == ["-m", "zimage_consumer.precompile"]:
                on_line(json.dumps({"done": True, "seconds": 30.0}) + "\n")

        for patch in (mock.patch.object(self.manager.registry, "available", side_effect=available),
                      mock.patch.object(type(self.manager.registry), "triton_ok",
                                        lambda registry: "triton" in self.have),
                      mock.patch.object(self.manager, "_run", side_effect=run)):
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(self.manager.shutdown, 10)  # before the patches are undone

    def give(self, needs):
        self.have = set(needs)
        if "profile" in needs:
            self.profile.write_text("{}", encoding="utf-8")
        else:
            self.profile.unlink(missing_ok=True)

    def test_every_combination(self):
        for count in range(len(NEEDS) + 1):
            for needs in itertools.combinations(NEEDS, count):
                with self.subTest(needs=needs):
                    self.give(needs)
                    ready = count == len(NEEDS)
                    blockers = self.manager.compile_blockers()
                    self.assertEqual(not blockers, ready, blockers)
                    self.assertEqual(len(blockers), len(NEEDS) - count)
                    self.assertEqual(self.manager.compile_ready(), ready)
                    state = self.manager.compile_state()  # what the Models panel's button follows
                    self.assertEqual((state["ready"], state["needed"], state["blockers"]),
                                     (ready, ready, blockers))
                    if ready:
                        continue
                    with self.assertRaises(Refused) as refused:  # Compile now, models compile
                        self.manager.precompile()
                    self.assertEqual(str(refused.exception), blockers[0])
                    self.assertIsNone(self.manager._schedule_compile())

    def test_asked_again_after_every_kind_of_task(self):
        # Each task brings the compile's last need (or, for the others, finds it all there),
        # then ends done, failed or cancelled (the bf16 encoder installed, then the FP8
        # conversion failing): the compile is queued once after it, whatever the task.
        steps = {"install": "_install_all", "verify": "_verify", "triton": "_triton", "calibrate": "_calibrate"}
        ends = {"done": None, "failed": Refused("the FP8 conversion failed"), "cancelled": downloads.Cancelled()}
        for (kind, method), (status, error) in itertools.product(steps.items(), ends.items()):
            for target in (("text-encoder-bf16", "transformer-fp8") if kind == "install" else (kind,)):
                with self.subTest(kind=kind, target=target, status=status):
                    self.commands.clear()
                    self.give(NEEDS[:3])

                    def bring(task, error=error):
                        self.give(NEEDS)
                        if error is not None:
                            raise error

                    with mock.patch.object(self.manager, method, side_effect=bring):
                        task = self.manager._enqueue(Task(kind, target, [target]))
                        self.assertTrue(self.manager.wait(task, timeout=30))
                        self.idle()
                    self.assertEqual(task.status, status, task.error)
                    self.assertEqual(self.compiles(), 1)

    def test_not_after_a_failed_compile(self):
        self.give(NEEDS)

        def fail(task, command, timeout=None, on_line=None):
            self.commands.append(command)
            raise Refused("zimage_consumer.precompile stopped (exit 3)")

        with mock.patch.object(self.manager, "_run", side_effect=fail):
            task = self.manager.precompile()
            self.assertTrue(self.manager.wait(task, timeout=30))
            self.idle()
        self.assertEqual((task.status, self.compiles()), ("failed", 1))
        # Nor after the next task: the panel shows the error and offers Compile now.
        with mock.patch.object(self.manager, "_verify", side_effect=lambda task: None):
            verify = self.manager._enqueue(Task("verify", "base", ["base"]))
            self.assertTrue(self.manager.wait(verify, timeout=30))
            self.idle()
        self.assertEqual(self.compiles(), 1)
        state = self.manager.compile_state()
        self.assertEqual((state["needed"], state["error"]), (True, "zimage_consumer.precompile stopped (exit 3)"))
        task = self.manager.precompile()  # asked for: it runs
        self.assertTrue(self.manager.wait(task, timeout=30))
        self.idle()
        self.assertEqual((task.status, self.compiles()), ("done", 2))

    def idle(self):
        deadline = time.monotonic() + 30
        while (self.manager.current is not None or self.manager.queue) and time.monotonic() < deadline:
            time.sleep(0.02)

    def compiles(self):
        return sum(c[1:3] == ["-m", "zimage_consumer.precompile"] for c in self.commands)

    def test_the_command_line_after_any_install(self):
        # Done or failed (the FP8 conversion after the bf16 encoder): the readiness asked,
        # and a failure is the command's status after it.
        from zimage_consumer import __main__ as cli
        for target, ready, status in (("text-encoder-bf16", True, "done"), ("transformer-fp8", True, "done"),
                                      ("text-encoder-fp8", True, "failed"), ("text-encoder-bf16", False, "done"),
                                      ("text-encoder-fp8", False, "failed")):
            with self.subTest(target=target, ready=ready, status=status):
                asked = []
                exits = []

                class FakeManager:
                    def __init__(self, root, profile=None):
                        self.registry = mock.Mock(available=lambda id_: True)

                    def install(self, target):
                        task = Task("install", target, [target])
                        task.status = status
                        return task

                    def compile_blockers(self):
                        return [] if ready else ["no text encoder is installed"]

                    def compile_ready(self):
                        return not self.compile_blockers()

                    def precompile(self):
                        asked.append("compile")
                        task = Task("compile", "transformer-convrot")
                        task.status = "done"
                        return task

                    def wait(self, task, timeout=None):
                        return True

                    def shutdown(self):
                        asked.append("shutdown")

                with mock.patch("zimage_consumer.downloads.Manager", FakeManager), mock.patch("builtins.print"):
                    try:
                        cli.main(["models", "install", target])
                    except SystemExit as exit:
                        exits.append(exit.code)
                self.assertEqual(asked, (["compile"] if ready else []) + ["shutdown"])
                self.assertEqual(bool(exits and exits[0]), status == "failed", exits)

    def test_the_command_line_plans_with_the_servers_profile(self):
        from zimage_consumer import __main__ as cli
        profiles = []

        class FakeManager:
            def __init__(self, root, profile=None):
                profiles.append(profile)

            def precompile(self):
                raise Refused("Triton is not checked")

            def shutdown(self):
                pass

        with mock.patch("zimage_consumer.downloads.Manager", FakeManager), self.assertRaises(SystemExit):
            cli.main(["models", "compile", "--machine", str(self.profile)])
        self.assertEqual(profiles, [self.profile])

    def test_the_command_line_stops_at_ctrl_c(self):
        # Ctrl+C (or SIGTERM, SIGHUP) during the install: cancelled, waited for, and nothing
        # after it, the compile neither.
        from zimage_consumer import __main__ as cli
        asked = []

        class FakeManager:
            def __init__(self, root, profile=None):
                self.registry = mock.Mock(available=lambda id_: True)

            def install(self, target):
                return Task("install", target, [target])

            def wait(self, task, timeout=None):
                if timeout is not None:
                    raise KeyboardInterrupt
                task.status = "done"  # it ended meanwhile
                return True

            def cancel(self, task_id):
                asked.append("cancel")

            def compile_blockers(self):
                return []

            def compile_ready(self):
                return True

            def precompile(self):
                asked.append("compile")

            def shutdown(self):
                asked.append("shutdown")

        with mock.patch("zimage_consumer.downloads.Manager", FakeManager), mock.patch("builtins.print"), \
                self.assertRaises(SystemExit) as exit:
            cli.main(["models", "install", "text-encoder-bf16"])
        self.assertEqual((asked, exit.exception.code), (["cancel", "shutdown"], 130))


# ---- P2-5: nothing the manager started outlives it ---------------------------------------

# A tool that starts a grandchild, which records its pid; the tool then waits (``wait``) or
# exits at once (``exit``). The grandchild (third argument): ``stubborn`` ignores SIGTERM
# (POSIX); ``polite`` takes half a second to exit on it, and writes ``.clean`` beside its pid
# then; ``daemon`` ignores it, in a session of its own, started by a parent that exits at
# once (it leaves the group, and its parent: a daemon's double fork).
TREE = textwrap.dedent("""
    import subprocess, sys, time
    kind = sys.argv[3] if len(sys.argv) > 3 else "stubborn"
    child = ("import os, signal, sys, time\\n"
             "def polite(number, frame):\\n"
             "    time.sleep(0.5)\\n"
             "    open(sys.argv[1] + '.clean', 'w').close()\\n"
             "    sys.exit(0)\\n"
             "if os.name != 'nt':\\n"
             "    signal.signal(signal.SIGTERM, polite if sys.argv[2] == 'polite' else signal.SIG_IGN)\\n"
             "open(sys.argv[1], 'w').write(str(os.getpid()))\\n"
             "time.sleep(120)\\n")
    if kind == "daemon":
        launcher = ("import subprocess, sys\\n"
                    "subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2], 'daemon'], start_new_session=True)\\n")
        subprocess.run([sys.executable, "-c", launcher, child, sys.argv[1]])
    else:
        subprocess.Popen([sys.executable, "-c", child, sys.argv[1], kind])
    deadline = time.time() + 30
    while time.time() < deadline:
        try:
            if open(sys.argv[1]).read():
                break
        except OSError:
            pass
        time.sleep(0.05)
    print("started", flush=True)
    if sys.argv[2] == "wait":
        time.sleep(120)
""")


def _alive(pid):
    from tests.test_ext5_compile import _alive as alive
    return alive(pid)


def _kill(pid):
    try:
        os.kill(pid, signal.SIGKILL if POSIX else signal.SIGTERM)
    except OSError:
        pass


def grandchild_of(test, pidfile):
    """The grandchild's pid, once ``TREE`` wrote it to ``pidfile`` (killed after ``test``)."""
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            text = Path(pidfile).read_text()
            if text:
                pid = int(text)
                test.addCleanup(_kill, pid)
                return pid
        except (OSError, ValueError):
            pass
        time.sleep(0.05)
    test.fail("the grandchild did not start")


class ProcessTrees(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.pidfile = self.dir / "grandchild.pid"
        patch = mock.patch.object(downloads, "STOP_WAIT", 1.0)
        patch.start()
        self.addCleanup(patch.stop)

    def grandchild(self):
        return grandchild_of(self, self.pidfile)

    def gone(self, pid, within=10):
        deadline = time.monotonic() + within
        while _alive(pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        return not _alive(pid)

    def tree(self, mode, kind="stubborn"):
        return ProcessTree([sys.executable, "-c", TREE, str(self.pidfile), mode, kind], stdout=subprocess.DEVNULL)

    def test_a_grandchild_outliving_its_tool_is_stopped(self):
        # The tool exits at once; its grandchild ignores SIGTERM (external review 6). POSIX:
        # the guard, the process waited for, exits once none is left under it; Windows: the
        # job ends them. stop() returns once they are all gone, not before (Windows: the
        # job's own count of its processes).
        tree = self.tree("exit")
        grandchild = self.grandchild()
        tree.process.wait(30)
        self.assertEqual(_alive(grandchild), not POSIX)
        tree.stop()
        self.assertFalse(_alive(grandchild))

    def test_stop_returns_once_they_are_gone(self):
        tree = self.tree("wait")
        grandchild = self.grandchild()
        tree.stop()
        self.assertFalse(_alive(grandchild))
        self.assertIsNotNone(tree.process.poll())

    @unittest.skipIf(POSIX, "the job's own count of its processes is Windows'")
    def test_stop_waits_for_the_jobs_count(self):
        # Terminating a job is asked, not waited for: stop() returns once the job's own
        # count says none of its processes is left. On the laptop they were gone before the
        # test looked, so a stop that did not wait (X6-C29) passed the test above; here the
        # count says "empty" only from its fourth reading.
        tree = self.tree("wait")
        self.grandchild()
        readings = []
        real = downloads._job_empty

        def counted(job):
            readings.append(real(job))
            return len(readings) >= 4 and readings[-1]

        with mock.patch.object(downloads, "_job_empty", counted):
            tree.stop()
        self.assertGreaterEqual(len(readings), 4)
        self.assertTrue(readings[-1])

    @unittest.skipUnless(POSIX, "SIGTERM and its grace are POSIX's (Windows: the job ends them at once)")
    def test_the_guard_outlives_its_groups_sigterm(self):
        # The group's SIGTERM (ProcessTree.stop) leaves the guard running until the rest is
        # gone: a server killed in the meantime still has it to end them.
        tree = self.tree("wait")
        grandchild = self.grandchild()
        os.killpg(tree.process.pid, signal.SIGTERM)
        time.sleep(0.3)
        self.assertTrue(_alive(grandchild))
        self.assertIsNone(tree.process.poll())
        tree.process.wait(30)
        self.assertFalse(_alive(grandchild))

    @unittest.skipUnless(POSIX, "SIGTERM and its grace are POSIX's (Windows: the job ends them at once)")
    def test_every_process_has_its_grace(self):
        # A grandchild that takes its time to exit on SIGTERM is given it, after its tool
        # exited too: SIGKILL comes only after the grace.
        for mode in ("exit", "wait"):
            with self.subTest(mode=mode):
                self.pidfile.unlink(missing_ok=True)
                clean = Path(str(self.pidfile) + ".clean")
                clean.unlink(missing_ok=True)
                tree = self.tree(mode, "polite")
                grandchild = self.grandchild()
                if mode == "wait":
                    tree.stop()
                else:
                    tree.process.wait(30)
                self.assertFalse(_alive(grandchild))
                self.assertTrue(clean.exists())

    @unittest.skipUnless(sys.platform.startswith("linux"), "the guard is its descendants' subreaper on Linux")
    def test_a_daemon_that_left_the_group(self):
        # A descendant in a session of its own, whose parent exited: not in the group, not
        # under the tool; the guard, its subreaper, still finds it.
        for mode in ("exit", "wait"):
            with self.subTest(mode=mode):
                self.pidfile.unlink(missing_ok=True)
                tree = self.tree(mode, "daemon")
                daemon = self.grandchild()
                self.assertNotEqual(os.getpgid(daemon), tree.process.pid)
                if mode == "wait":
                    tree.stop()
                else:
                    tree.process.wait(30)
                self.assertFalse(_alive(daemon))

    def test_a_grandchild_that_ignores_sigterm_beside_a_tool_that_exits_on_it(self):
        tree = self.tree("wait")
        grandchild = self.grandchild()
        started = time.monotonic()
        tree.stop()
        self.assertTrue(self.gone(grandchild, within=1))
        self.assertIsNotNone(tree.process.poll())
        self.assertLess(time.monotonic() - started, 15)

    def test_every_way_a_task_ends(self):
        # The manager's _run: the tool ends on its own, is cancelled, or runs out of time.
        manager = Manager(self.dir / "models")
        for mode, how in (("exit", None), ("wait", "cancel"), ("wait", "timeout")):
            with self.subTest(mode=mode, how=how):
                self.pidfile.unlink(missing_ok=True)
                task = Task("calibrate", "x")
                if how == "cancel":
                    threading.Thread(target=lambda: (self.grandchild(), task.cancel.set()), daemon=True).start()
                with contextlib.suppress(downloads.Cancelled, Refused):
                    manager._run(task, [sys.executable, "-c", TREE, str(self.pidfile), mode],
                                 timeout=3 if how == "timeout" else None)
                self.assertTrue(self.gone(self.grandchild(), within=1))


class StoppedOnExit(unittest.TestCase):
    """Every way out of the block calls stop() once: its end, an error, Ctrl+C, SIGTERM,
    SIGHUP; the handlers are restored after."""

    def ways(self):
        ways = [("end", lambda: None, None), ("error", lambda: 1 / 0, ZeroDivisionError),
                ("Ctrl+C", lambda: (_ for _ in ()).throw(KeyboardInterrupt()), KeyboardInterrupt)]
        if POSIX:
            for name in ("SIGTERM", "SIGHUP"):
                number = getattr(signal, name)
                ways.append((name, lambda number=number: (os.kill(os.getpid(), number), time.sleep(5)),
                             downloads.Terminated))
        return ways

    def test_every_way_out(self):
        for name, body, raised in self.ways():
            with self.subTest(way=name):
                before = {n: signal.getsignal(getattr(signal, n)) for n in ("SIGTERM", "SIGHUP") if hasattr(signal, n)}
                stops = []
                started = time.monotonic()
                try:
                    with downloads.stopped_on_exit(lambda: stops.append(1)):
                        body()
                except BaseException as error:  # noqa: B036
                    self.assertIsInstance(error, raised)
                else:
                    self.assertIsNone(raised)
                self.assertEqual(stops, [1])
                self.assertLess(time.monotonic() - started, 4)
                self.assertEqual({n: signal.getsignal(getattr(signal, n)) for n in before}, before)

    def test_a_second_signal_does_not_cut_the_stop_short(self):
        # Ctrl+C (and SIGTERM, SIGHUP) again while stop() runs: ignored until it returns.
        names = ["SIGINT"] + (["SIGTERM", "SIGHUP"] if POSIX else [])
        for first, second in itertools.product(["end", "Ctrl+C"], names):
            with self.subTest(first=first, second=second):
                before = {n: signal.getsignal(getattr(signal, n)) for n in names}
                stopped = []

                def stop():
                    signal.raise_signal(getattr(signal, second))
                    time.sleep(0.2)
                    stopped.append(1)

                with contextlib.suppress(KeyboardInterrupt):
                    with downloads.stopped_on_exit(stop):
                        if first == "Ctrl+C":
                            raise KeyboardInterrupt
                self.assertEqual(stopped, [1])
                self.assertEqual({n: signal.getsignal(getattr(signal, n)) for n in names}, before)

    def test_the_server_stops_with_its_terminal_closed(self):
        # SIGHUP: the terminal is gone, a word written to it raises OSError; the stop runs.
        from zimage_consumer import server
        for name in ("app", "hosts"):
            if name in vars(server.Handler):
                self.addCleanup(setattr, server.Handler, name, vars(server.Handler)[name])
        manager = mock.Mock()  # a task running (manager.current)
        fake = mock.Mock()
        fake.serve_forever.side_effect = KeyboardInterrupt

        def print_(*args, **kwargs):
            if args and "stopping" in str(args[0]):
                raise OSError(5, "Input/output error")

        with mock.patch.object(server, "Server", return_value=fake), \
                mock.patch.object(server, "start_app", return_value=mock.Mock(out=Path("."))), \
                mock.patch("builtins.print", side_effect=print_):
            server.serve(lambda: None, manager=manager)
        manager.shutdown.assert_called_once()

    def test_the_command_line_stops_its_manager(self):
        from zimage_consumer import __main__ as cli
        stopped = []

        class FakeManager:
            def __init__(self, root, profile=None):
                pass

            def precompile(self):
                raise Refused("Triton is not checked")

            def shutdown(self):
                stopped.append(1)

        with mock.patch("zimage_consumer.downloads.Manager", FakeManager), self.assertRaises(SystemExit):
            cli.main(["models", "compile"])
        self.assertEqual(stopped, [1])


SERVER = textwrap.dedent("""
    import sys, threading
    from pathlib import Path
    from zimage_consumer import downloads, server
    from zimage_consumer.downloads import Manager, Task
    downloads.STOP_WAIT = 2.0
    root = Path(sys.argv[1])
    manager = Manager(root / "models", profile=root / "profile.json")
    manager._calibrate = lambda task: manager._run(task, [sys.executable, "-c", sys.argv[2], sys.argv[3], "wait"])
    manager._enqueue(Task("calibrate", "x"))
    server.serve(lambda: None, port=0, out=str(root / "out"), manager=manager, can_build=lambda: False)
    print("server exited", flush=True)
""")


@unittest.skipUnless(POSIX, "SIGTERM is POSIX's way to stop a service (Windows: the Job Object, ProcessTree)")
class ServerStoppedBySigterm(unittest.TestCase):
    def test_no_process_of_its_task_survives(self):
        directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, directory, True)
        pidfile = directory / "grandchild.pid"
        server = subprocess.Popen([sys.executable, "-c", SERVER, str(directory), TREE, str(pidfile)], cwd=REPO,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.addCleanup(lambda: server.poll() is None and server.kill())
        grandchild = grandchild_of(self, pidfile)
        time.sleep(0.5)  # the server listening
        server.send_signal(signal.SIGTERM)
        out, _ = server.communicate(timeout=60)
        self.assertEqual(server.returncode, 0, out)
        self.assertIn("stopping the models' task", out)
        self.assertIn("server exited", out)
        self.assertFalse(_alive(grandchild), out)


@unittest.skipUnless(POSIX, "Windows: the Job Object, closed by the system with the server's last handle")
class ServerKilled(unittest.TestCase):
    """SIGKILL runs no handler: the group's guard (process_guard.py) sees its parent gone."""

    def test_no_process_of_its_task_survives(self):
        directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, directory, True)
        pidfile = directory / "grandchild.pid"
        server = subprocess.Popen([sys.executable, "-c", SERVER, str(directory), TREE, str(pidfile)], cwd=REPO,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(lambda: server.poll() is None and server.kill())
        grandchild = grandchild_of(self, pidfile)
        self.assertTrue(_alive(grandchild))
        server.kill()
        server.wait(30)
        deadline = time.monotonic() + 2.0 + 2 * downloads.KILL_WAIT + 10  # the SERVER's grace
        while _alive(grandchild) and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertFalse(_alive(grandchild))


if __name__ == "__main__":
    unittest.main()
