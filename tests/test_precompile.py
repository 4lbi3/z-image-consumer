"""ConvRot's blocks compiled at install time (zimage_consumer.precompile, docs/models.md#the-compile):
the sizes it checks, its record, the model manager's task and the command line. On the CPU:
the compile itself runs on the GPU (tests/test_compiled.py checks the graph with inductor
stubbed)."""

import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from zimage_consumer import budget, compiled, downloads, precompile, triton_setup
from zimage_consumer.downloads import Manager, Refused
from zimage_consumer.engine import MAX_SIDE, MIN_SIDE

VERSIONS = {"torch": "2.15.0+cu132", "triton": "3.9.0.post30"}
GPU = "Test GPU sm_89"  # the GPU the tests' process compiles for (precompile.device)


def versions():
    """This process's PyTorch, Triton and GPU, as the tests' records are written for them:
    a process that cannot tell its GPU trusts no record (0.2.0's external review 6)."""
    return (mock.patch.object(triton_setup, "torch_version", return_value=VERSIONS["torch"]),
            mock.patch.object(triton_setup, "triton_version", return_value=("triton-windows", VERSIONS["triton"])),
            mock.patch.object(precompile, "device", return_value=GPU))


def _spec(shape, dtype="bfloat16", parameter=False):
    stride, step = [], 1
    for size in reversed(shape):
        stride.insert(0, step)
        step *= size
    return {"shape": list(shape), "stride": stride, "dtype": dtype, "device": "cuda", "parameter": parameter,
            "requires_grad": False, "inference": not parameter}


# A call the warm-up can make (precompile.call_problem), laid out as a modulated block's
# (compiled.make_block_function): x, no mask, the frequencies, the modulation's input, the
# 6 norms, the modulation's weight and bias, each Linear's int8 weight and scale, no outliers.
CALL = {"heads": 30, "eps": 1e-05, "qk_eps": 1e-05, "mode": "w8a8", "dynamic": True,
        "inputs": [_spec([1, 4096, 3840]), None, _spec([1, 4096, 64, 2], "float32"), _spec([1, 256]),
                   *[_spec([3840], parameter=True)] * 6, _spec([15360, 256], parameter=True),
                   _spec([15360], parameter=True),
                   *[spec for _ in range(7) for spec in (_spec([3840, 3840], "int8", True),
                                                         _spec([3840], "float32", True))],
                   None, None]}


def complete(directory, keys=None, **fields):
    """A record the install-time compile left after its check passed, for this process's
    inductor cache (``precompile.environment``), which must be the test's own (inside
    ``directory``, or ``TORCHINDUCTOR_CACHE_DIR`` patched there): a file of the graph is
    put in it when it holds none, and the record and its mark name the graph's ``keys``
    and their files (by default the keys of every file the test put in the cache: the
    graph's own). ``fields`` replace its own."""
    directory = Path(directory)
    cache = precompile.inductor_dir(directory)
    if not precompile.cache_entries(cache):
        root = directory if directory.name != ".zic-compile" else directory.parent
        assert Path(os.path.abspath(cache)).is_relative_to(os.path.abspath(root)), (
            f"the test's inductor cache {cache} is not its own: patch TORCHINDUCTOR_CACHE_DIR")
        entry = cache / "aotautograd" / "zic-test-key" / "entry"
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.write_bytes(b"cached")
    environment = precompile.environment(directory, keys_in(cache) if keys is None else keys)
    return {**VERSIONS, "graphs": [budget.COMPILED_GRAPH], "call": CALL,
            "validated": {"counts": 40, "entries": environment["entries"]}, **environment, **fields}


def keys_in(cache):
    """The cache keys of the files in the inductor's cache ``cache`` (``aotautograd/KEY/...``,
    ``fxgraph/KE/KEY/...``)."""
    return sorted({entry.split("/")[1] if entry.startswith("aotautograd/") else entry.split("/")[2]
                   for entry in precompile.cache_entries(cache)})


def own_cache(test, directory):
    """``TORCHINDUCTOR_CACHE_DIR`` patched to ``directory``/inductor for ``test`` (an
    engine built by an earlier test set it for the process)."""
    patch = mock.patch.dict(os.environ, {"TORCHINDUCTOR_CACHE_DIR": str(Path(directory) / "inductor")})
    patch.start()
    test.addCleanup(patch.stop)


class Sizes(unittest.TestCase):
    def test_every_preset_and_the_custom_extremes_are_checked(self):
        from zimage_consumer.server import SIZES
        presets = precompile.preset_sizes()
        self.assertEqual(presets, [(w, h) for _, w, h in SIZES])
        self.assertEqual(len(presets), 11)
        counts = precompile.token_counts(presets + list(precompile.EXTREMES))
        for width, height in presets + list(precompile.EXTREMES):
            for caption in precompile.CAPTIONS:
                self.assertIn(budget.dit_tokens(width, height, caption), counts)
            self.assertIn(budget.dit_tokens(width, height, 0), counts)  # the noise refiners
        self.assertIn(budget.dit_tokens(MIN_SIDE, MIN_SIDE, 0), counts)  # the fewest tokens
        self.assertIn(budget.dit_tokens(MAX_SIDE, MAX_SIDE, 512), counts)  # the most
        self.assertTrue(all(compiled.MIN_ROWS <= c <= compiled.MAX_TOKENS for c in counts))

    def test_the_caption_lengths_are_the_padded_extremes(self):
        self.assertEqual(precompile.CAPTIONS, (budget.SEQ_MULTI_OF, 512))


class Record(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, True)
        own_cache(self, self.dir)
        for patch in versions():
            patch.start()
            self.addCleanup(patch.stop)

    def write(self, **record):
        (self.dir / precompile.GRAPHS).write_text(json.dumps(record), encoding="utf-8")

    def test_missing_compiled_and_stale(self):
        self.assertEqual(precompile.state(self.dir), "missing")
        self.write(**complete(self.dir))
        self.assertEqual(precompile.state(self.dir), "compiled")
        self.assertEqual(precompile.cached_graphs(self.dir), {budget.COMPILED_GRAPH})
        self.write(**complete(self.dir, triton="3.8.0"))  # Triton upgraded since
        self.assertEqual(precompile.state(self.dir), "stale")
        self.write(**complete(self.dir, torch="2.14.0"))  # PyTorch upgraded since
        self.assertEqual(precompile.state(self.dir), "stale")
        self.assertEqual(precompile.cached_graphs(self.dir), set())

    def first_compile_s(self):
        """What the planner charges the first ConvRot image of a process for its compile,
        with what the engine reads of this record (``Engine.compiled_cached``)."""
        from tests import synthetic
        from zimage_consumer.engine import Engine
        engine = Engine.__new__(Engine)
        engine.compile_dir = self.dir
        bf16 = synthetic.inventory()
        plan = budget.plan(bf16, synthetic.laptop(), 1024, 1024, 5.5, 8.0, mode="performance",
                           convrot=synthetic.convrot(), allowed={"dit": {"convrot"}, "text": {"bf16"}},
                           compiled=set(), compiled_cached=engine.compiled_cached())
        self.assertEqual(plan["profile"]["dit"], "convrot")
        return plan["seconds"]["compile"]

    def test_the_static_graphs_of_0_2_0_before_the_fix_are_not_the_compile(self):
        machine = budget.Machine.load(Path(__file__).resolve().parent / "data" / "laptop-machine.json")
        cold, cached = machine.compile_s + machine.compile_start_s, machine.compile_cached_s + machine.compile_start_s
        self.assertGreater(cold, cached)
        self.write(**complete(self.dir, graphs=[4096, 4160]))
        self.assertEqual(precompile.state(self.dir), "stale")
        # A complete record (this build's cache fields) still serves none of them: the
        # planner prices the dynamic graph cold, the price the user sees (control PG4;
        # external review 5: its mutant had left the plan right).
        self.assertAlmostEqual(self.first_compile_s(), cold, places=2)
        self.assertEqual(precompile.cached_graphs(self.dir), set())
        self.write(**complete(self.dir, graphs=[4096, budget.COMPILED_GRAPH]))
        self.assertAlmostEqual(self.first_compile_s(), cached, places=2)
        self.assertEqual(precompile.cached_graphs(self.dir), {budget.COMPILED_GRAPH})

    def test_the_engine_reads_the_same_record(self):
        from zimage_consumer.engine import Engine
        engine = Engine.__new__(Engine)
        engine.compile_dir = self.dir
        self.write(**complete(self.dir))
        self.assertEqual(engine.compiled_cached(), {budget.COMPILED_GRAPH})


class ManagerTask(unittest.TestCase):
    """The model manager compiles after Triton's check and measure, and on its own."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)
        self.profile = self.root / "profile.json"
        self.profile.write_text("{}", encoding="utf-8")
        own_cache(self, self.root / ".zic-compile")
        self.manager = Manager(self.root, profile=self.profile)
        self.commands, self.alone = [], []
        self.fail_compile = None
        self.already = False

        def run(task, command, timeout=None, on_line=None):
            self.commands.append(command)
            if command[1:3] == ["-m", "zimage_consumer.precompile"]:
                on_line(json.dumps({"phase": "compile", "estimate_s": 42.0}) + "\n")
                self.assertEqual(task.estimate_s, 42.0)
                self.assertEqual(task.phase, "compile")
                if self.fail_compile:
                    on_line(json.dumps({"error": self.fail_compile}) + "\n")
                    raise Refused("zimage_consumer.precompile stopped (exit 3)")
                if self.already:
                    on_line(json.dumps({"done": True, "already": True, "seconds": 0.4}) + "\n")
                    return
                on_line(json.dumps({"done": True, "seconds": 61.5}) + "\n")

        import contextlib

        @contextlib.contextmanager
        def exclusive(task, drop=False):
            self.alone.append(drop)
            yield

        self.manager.exclusive = exclusive
        for patch in (mock.patch.object(self.manager, "_run", side_effect=run),
                      mock.patch.object(self.manager.registry, "available",
                                        side_effect=lambda id_: id_ in ("transformer-convrot", "base",
                                                                         "text-encoder-bf16")),
                      mock.patch.object(triton_setup, "pin", return_value=None)):
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(self.manager.shutdown, 10)  # its worker stopped before the patches are undone

    def finish(self, task):
        self.assertTrue(self.manager.wait(task, timeout=30))
        return task

    def kinds(self):
        return [c[2] if c[1] == "-m" else Path(c[1]).name if c[1] != "-c" else "test" for c in self.commands]

    def triton_then_compile(self):
        """Triton's check, then the compile its end queued (a task of its own)."""
        with mock.patch.object(type(self.manager.registry), "triton_ok", return_value=True):
            task = self.finish(self.manager.install_triton())
            deadline = time.monotonic() + 30
            while (self.manager.current is not None or self.manager.queue) and time.monotonic() < deadline:
                time.sleep(0.02)
        compiled = self.manager.recent[0]
        self.assertEqual(compiled.kind, "compile")
        return task, compiled

    def test_the_triton_check_ends_with_the_compile(self):
        task, compiled = self.triton_then_compile()
        self.assertEqual(task.status, "done", task.error)
        self.assertEqual(compiled.status, "done", compiled.error)
        self.assertEqual(self.kinds(), ["test", "calibrate.py", "zimage_consumer.precompile"])
        self.assertEqual(self.alone, [True, True, True])  # each with the GPU to itself, the runtime dropped
        self.assertTrue(self.manager.registry.records()["compile"]["ok"])
        self.assertEqual(self.manager.registry.records()["compile"]["seconds"], 61.5)
        self.assertIsNone(task.note)

    def test_a_failed_compile_leaves_triton_checked_and_says_so(self):
        self.fail_compile = "1 other graph(s) compiled"
        task, compiled = self.triton_then_compile()
        self.assertEqual(task.status, "done")  # Triton is checked: ConvRot works, compiling at its first image
        self.assertTrue(self.manager.registry.records()["triton"]["ok"])
        self.assertEqual(compiled.status, "failed")
        self.assertIn("other graph", compiled.error)
        record = self.manager.registry.records()["compile"]
        self.assertFalse(record["ok"])
        self.assertIn("other graph", record["error"])
        self.assertEqual(self.kinds().count("zimage_consumer.precompile"), 1)  # a failed compile is not run again

    def test_the_compile_runs_alone_and_is_refused_without_its_needs(self):
        with mock.patch.object(type(self.manager.registry), "triton_ok", return_value=True):
            task = self.finish(self.manager.precompile())
        self.assertEqual(task.status, "done", task.error)
        self.assertEqual(self.kinds(), ["zimage_consumer.precompile"])
        self.assertEqual(self.commands[0][3:], [str(self.manager.registry.snapshot), str(self.profile)])
        with mock.patch.object(type(self.manager.registry), "triton_ok", return_value=False), \
                self.assertRaises(Refused):
            self.manager.precompile()
        self.profile.unlink()
        with mock.patch.object(type(self.manager.registry), "triton_ok", return_value=True), \
                self.assertRaises(Refused):
            self.manager.precompile()

    def test_the_page_is_told_when_the_compile_is_needed(self):
        with mock.patch.object(type(self.manager.registry), "triton_ok", return_value=True), \
                versions()[0], versions()[1], versions()[2]:
            state = self.manager.state()["compile"]
            self.assertEqual((state["state"], state["needed"]), ("missing", True))
            directory = self.root / ".zic-compile"
            directory.mkdir()
            (directory / precompile.GRAPHS).write_text(json.dumps(complete(directory)), encoding="utf-8")
            state = self.manager.compile_state()
            self.assertEqual((state["state"], state["needed"], state["reason"]), ("compiled", False, None))
            (directory / precompile.GRAPHS).write_text(json.dumps(complete(directory, torch="2.16.0")),
                                                       encoding="utf-8")
            state = self.manager.compile_state()
            self.assertEqual((state["state"], state["needed"]), ("stale", True))  # an upgrade: compile again
            self.assertIn("PyTorch or Triton", state["reason"])
        with mock.patch.object(type(self.manager.registry), "triton_ok", return_value=False):
            self.assertFalse(self.manager.compile_state()["needed"])  # Triton first

    def test_the_task_reports_its_estimate_and_its_compile_time(self):
        with mock.patch.object(type(self.manager.registry), "triton_ok", return_value=True):
            task = self.finish(self.manager.precompile())
        state = task.state()
        self.assertEqual(state["estimate_s"], 42.0)
        self.assertIsNotNone(state["compile_elapsed"])

    def test_a_compile_with_nothing_to_do_says_so_and_keeps_the_compile_time(self):
        # The laptop's check of the Codex fixes: `models compile` after Compile now printed
        # "done" and recorded the check's 0.4 s as the compile's time.
        with mock.patch.object(type(self.manager.registry), "triton_ok", return_value=True):
            self.finish(self.manager.precompile())
            self.already = True
            task = self.finish(self.manager.precompile())
        self.assertEqual(task.status, "done")
        self.assertIn("compiled already", task.note)
        self.assertEqual(self.manager.registry.records()["compile"]["seconds"], 61.5)


class CommandLine(unittest.TestCase):
    def test_models_compile_needs_no_target(self):
        from zimage_consumer import __main__ as cli
        with mock.patch.object(cli, "models_command") as command:
            cli.main(["models", "compile"])
        self.assertEqual(command.call_args[0][0].action, "compile")

    def test_installing_the_performance_pack_compiles_when_it_can(self):
        from zimage_consumer import __main__ as cli
        asked = []

        class FakeManager:
            def __init__(self, root, profile=None):
                self.registry = mock.Mock(available=lambda id_: True)

            def install(self, target):
                raise downloads.NothingToDo("already installed")

            def precompile(self):
                asked.append("compile")
                raise Refused("stop here")

            def compile_ready(self):
                return True

            def compile_blockers(self):
                return []

            def compile_state(self):
                return {"needed": True, "ready": True}

            def shutdown(self):
                pass

        with mock.patch("zimage_consumer.downloads.Manager", FakeManager), \
                mock.patch("builtins.print"), self.assertRaises(SystemExit) as stopped:
            cli.main(["models", "install", "pack:performance"])
        self.assertEqual(asked, ["compile"])
        self.assertEqual(str(stopped.exception), "stop here")


class Triton(unittest.TestCase):
    def test_fp_fusion_is_pinned_unless_the_user_set_it(self):
        code = "import os, zimage_consumer; print(os.environ['TRITON_DEFAULT_FP_FUSION'])"
        repo = Path(__file__).resolve().parents[1]
        for given, expected in ((None, "1"), ("0", "0")):
            environment = {k: v for k, v in os.environ.items() if k != "TRITON_DEFAULT_FP_FUSION"}
            if given is not None:
                environment["TRITON_DEFAULT_FP_FUSION"] = given
            out = subprocess.run([sys.executable, "-c", code], cwd=repo, env=environment, capture_output=True,
                                 text=True, timeout=120)
            self.assertEqual(out.stdout.strip(), expected, out.stderr)

    def test_the_triton_check_pins_it_too(self):
        self.assertIn('os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")', triton_setup.TEST)
        self.assertLess(triton_setup.TEST.index("TRITON_DEFAULT_FP_FUSION"), triton_setup.TEST.index("import torch"))

    def test_the_sm_warning_is_kept_off_the_console_and_others_are_not(self):
        compiled.quiet_inductor()
        compiled.quiet_inductor()  # once
        logger = logging.getLogger("torch._inductor.utils")
        self.assertEqual(sum(isinstance(f, compiled._Quiet) for f in logger.filters), 1)
        with self.assertLogs("torch._inductor.utils", level="WARNING") as seen, \
                self.assertLogs("zimage_consumer", level="INFO") as said:
            logger.warning("Not enough SMs to use max_autotune_gemm mode")
            logger.warning("Not enough SMs to use max_autotune_gemm mode")
            logger.warning("a real problem")
        self.assertEqual([r.getMessage() for r in seen.records], ["a real problem"])
        self.assertEqual(len(said.records), 1)
        self.assertEqual(said.records[0].levelno, logging.INFO)


if __name__ == "__main__":
    unittest.main()
