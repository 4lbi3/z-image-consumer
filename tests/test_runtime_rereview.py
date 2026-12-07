"""The external re-review of 0.2.0 (findings 5 and 6, and two of its P3 notes): a ConvRot
probe that fails does not stop the measure; the measure run by hand finds the installed
transformer for the disk; the Least preset always fits; a ConvRot retry reports the
whole request. CPU only: the GPU measures are stubbed, the disk is read for real."""

import contextlib
import http.client
import importlib.util
import json
import math
import mmap
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import unittest
from unittest import mock

import torch
from safetensors.torch import save_file

from zimage_consumer import budget, models, server
from zimage_consumer.engine import Engine, Request, Result

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_least_preset  # noqa: E402  (its engine helper: the performance pack alone, laptop profile)

ROOT = Path(__file__).resolve().parents[1]
GiB = 2**30


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class HostBuffer:
    """``streaming.PinnedBuffer`` without the driver: page-aligned host memory, not pinned."""

    def __init__(self, nbytes):
        self.mapping = mmap.mmap(-1, nbytes)
        self.tensor = torch.frombuffer(self.mapping, dtype=torch.uint8)

    def close(self):
        self.tensor = None
        try:
            self.mapping.close()
        except BufferError:
            pass


def gpu_stubs(calibrate):
    """Every measure that needs the GPU, with plausible figures."""
    return {"device_count_before_cuda": lambda: (None, None),
            "measure_context": lambda before=None: (6 * GiB, GiB // 2, "test"),
            "measure_copies": lambda: (10e9, 0.1), "measure_dequant": lambda: 50e9,
            "measure_lossless": lambda: 200e9,
            "measure_blocks": lambda snapshot, tokens: {t: t * 1e-5 for t in tokens},
            "measure_decodes": lambda snapshot, sizes: {s * s: s * s * 1e-6 for s in (512, 768, 1024)},
            "measure_decode_paths": lambda: {"move_Bps": 10e9, "read_Bps": 8e9, "write_Bps": 8e9,
                                             "scratch_s_per_GiB": 1.0},
            "measure_decode_probes": lambda snapshot, machine: (1.0, [{"seconds": 1.0}, {"seconds": 1.2}]),
            "run_image": mock.Mock(side_effect=AssertionError("no real image in these tests"))}


@contextlib.contextmanager
def calibrating(calibrate, argv, **extra):
    with contextlib.ExitStack() as stack:
        for name, function in {**gpu_stubs(calibrate), **extra}.items():
            stack.enter_context(mock.patch.object(calibrate, name, function))
        stack.enter_context(mock.patch.object(torch.cuda, "get_device_name", return_value="test GPU"))
        stack.enter_context(mock.patch.object(torch.cuda, "mem_get_info", return_value=(5 * GiB, 6 * GiB)))
        stack.enter_context(mock.patch.object(torch.cuda, "empty_cache"))
        stack.enter_context(mock.patch("sys.argv", ["calibrate.py", *map(str, argv)]))
        printed = []
        stack.enter_context(mock.patch("builtins.print", side_effect=lambda *a, **k: printed.append(" ".join(map(str, a)))))
        yield printed


# ---- finding 5: a ConvRot probe that fails ----------------------------------------------------


class ConvRotProbeFails(unittest.TestCase):
    """Triton imports, but ConvRot's block fails to compile: the general measure still saves
    the profile, with the base measures and ConvRot's defaults, and says why."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.snapshot = self.tmp / "models" / models.SNAPSHOT
        self.snapshot.mkdir(parents=True)
        self.profile = self.tmp / "profile.json"
        self.calibrate = load_tool("calibrate")

    def measure(self, *options):
        def failing(snapshot, tokens, rotate=256):
            raise RuntimeError("triton: compilation of ConvRot's block failed (injected)")

        convrot = self.snapshot.parent / f"{models.SNAPSHOT}-convrot" / "transformer"
        with mock.patch.object(models, "int8_component", lambda directory, rotate=None: convrot), \
                calibrating(self.calibrate, [self.snapshot, self.profile, "--quick", "--disk-dir", self.tmp, *options],
                            measure_disk=lambda directory: 2e9, measure_convrot=failing) as printed:
            self.calibrate.main()
        return printed

    def test_the_profile_is_saved_with_convrot_defaults(self):
        printed = self.measure()
        self.assertTrue(self.profile.is_file())
        machine = budget.Machine.load(self.profile)
        defaults = budget.Machine()
        self.assertEqual(machine.disk_Bps, 2e9)  # the base measures are kept
        self.assertEqual(machine.h2d_Bps, 10e9)
        self.assertEqual((machine.convrot_block_a, machine.convrot_block_b), (0.0, 0.0))  # CONVROT_BLOCK_RATIO
        self.assertEqual((machine.compile_s, machine.compile_cached_s),
                         (defaults.compile_s, defaults.compile_cached_s))
        saved = json.loads(self.profile.read_text(encoding="utf-8"))
        self.assertIn("injected", saved["measured"]["convrot_error"])
        self.assertNotIn("convrot", saved["measured"])
        self.assertTrue(any("ConvRot" in line and "injected" in line for line in printed), printed)

    def test_the_server_leaves_setup_mode(self):
        self.measure()

        class Built:  # what the engine needs of the profile: it loads
            def __init__(self, profile):
                self.machine = budget.Machine.load(profile)

            def refresh_weights(self):
                pass

            def reload_machine(self):
                pass

            def warm(self):
                pass

            def defaults(self):
                return {"vram_gib": 5.5, "ram_gib": 8.0}

        app = server.start_app(lambda: Built(self.profile), self.tmp / "outputs", manager=mock.Mock(),
                               can_build=self.profile.is_file)
        self.assertIsNotNone(app.engine)
        self.assertIsNone(app.engine_error)

    def test_convrot_only_says_why(self):
        server_profile = budget.Machine(name="t")
        server_profile.save(self.profile)
        with self.assertRaises(SystemExit) as raised:
            self.measure("--convrot-only")
        self.assertIn("injected", str(raised.exception))


# ---- finding 6: calibrate.py by hand with DF11 only ------------------------------------------


def write_component(directory, shards):
    directory.mkdir(parents=True, exist_ok=True)
    weight_map = {}
    for i, tensors in enumerate(shards, 1):
        name = f"diffusion_pytorch_model-{i:05d}-of-{len(shards):05d}.safetensors"
        save_file(tensors, str(directory / name))
        weight_map.update({tensor: name for tensor in tensors})
    (directory / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8")
    (directory / "config.json").write_text("{}", encoding="utf-8")


class DiskOfDf11(unittest.TestCase):
    """``calibrate.py SNAPSHOT PROFILE`` with DF11 and the bf16 text encoder only: the disk is
    read from the installed transformer (docs/models.md), not from the missing bf16 shards."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.snapshot = self.tmp / "models" / models.SNAPSHOT
        torch.manual_seed(0)
        blocks = [{f"layers.{i}.attention.to_q.weight": (torch.randn(512, 256) * 0.02).to(torch.bfloat16),
                   f"layers.{i}.attention_norm1.weight": torch.ones(256, dtype=torch.bfloat16)} for i in range(3)]
        blocks[-1]["x_embedder.weight"] = (torch.randn(256, 64) * 0.02).to(torch.bfloat16)
        write_component(self.snapshot / "transformer", blocks)
        write_component(self.snapshot / "text_encoder", [{"model.embed.weight": torch.zeros(8, 8, dtype=torch.bfloat16)}])
        convert = load_tool("convert_lossless")
        with mock.patch("sys.argv", ["convert_lossless.py", str(self.snapshot), "--component", "transformer",
                                     "--keep-free-gib", "0"]), mock.patch("builtins.print"):
            convert.main()
        self.df11 = Path(str(self.snapshot) + "-lossless") / "transformer"
        # The bf16 transformer goes; its config.json stays (the base files have it).
        for path in (self.snapshot / "transformer").iterdir():
            if path.name != "config.json":
                path.unlink()
        self.assertIsNotNone(budget.lossless_component(self.snapshot, self.df11.parent, "transformer"))
        self.assertIsNone(models.bf16_component(self.snapshot, "transformer"))
        self.profile = self.tmp / "profile.json"
        self.calibrate = load_tool("calibrate")

    def test_the_disk_is_read_from_df11(self):
        real, read = self.calibrate.measure_disk, []

        def measure_disk(directory, **kwargs):
            read.append(Path(directory))
            return real(directory, **kwargs)

        with mock.patch.object(self.calibrate, "PinnedBuffer", HostBuffer), \
                calibrating(self.calibrate, [self.snapshot, self.profile], measure_disk=measure_disk,
                            measure_into=lambda *args, **kwargs: False) as printed:
            self.calibrate.main()
        self.assertEqual(read, [self.df11])
        machine = budget.Machine.load(self.profile)
        self.assertGreater(machine.disk_Bps, 0)
        saved = json.loads(self.profile.read_text(encoding="utf-8"))
        self.assertEqual(saved["measured"]["disk_weights"], "lossless")
        self.assertTrue(any("quick" in line for line in printed), printed)

    def test_no_transformer_at_all_is_said(self):
        shutil.rmtree(self.df11.parent)
        with calibrating(self.calibrate, [self.snapshot, self.profile],
                         measure_into=lambda *args, **kwargs: False), self.assertRaises(SystemExit) as raised:
            self.calibrate.main()
        self.assertIn("--disk-dir", str(raised.exception))
        self.assertFalse(self.profile.exists())


# ---- P3: the Least preset at sizes where the rounding showed ----------------------------------


class LeastAtEverySize(unittest.TestCase):
    """ConvRot alone, laptop profile, through ``/api/plan``: the minimum keeps its precision
    and the page's rounding up to the slider's step (0.1 GiB of VRAM, then 0.5 GiB of RAM)
    gives a plan that fits, at 1008², 1312², 1648² (where 2 decimals rounded down) and 1024²."""

    def setUp(self):
        engine = test_least_preset.performance_pack_engine()
        self.addCleanup(shutil.rmtree, engine.root, True)
        self.assertEqual(engine.allowed["dit"], {"convrot"})
        app = server.App.__new__(server.App)
        app.engine = engine
        self.httpd = server.Server(("127.0.0.1", 0), server.Handler)
        port = self.httpd.server_address[1]
        patch = mock.patch.multiple(server.Handler, app=app, hosts={f"127.0.0.1:{port}"})
        patch.start()
        self.addCleanup(patch.stop)
        thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.port = port

    def plan(self, settings):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        try:
            connection.request("POST", "/api/plan", json.dumps(settings), {"Content-Type": "application/json"})
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            return json.loads(response.read())
        finally:
            connection.close()

    def check(self, size):
        settings = {"prompt": "a cat", "mode": "performance", "width": size, "height": size,
                    "vram_gib": 5.5, "ram_gib": 8.0}
        minimum = self.plan(settings)["minimum"]
        # The page: VRAM rounded up to the slider's 0.1, a new plan, then RAM up to its 0.5.
        settings["vram_gib"] = round(math.ceil(minimum["vram"] * 10) / 10, 1)
        self.assertGreaterEqual(settings["vram_gib"], minimum["vram"])
        answer = self.plan(settings)
        self.assertTrue(answer["ok"], f"{size}²: VRAM {settings['vram_gib']} from {minimum['vram']}: "
                                      f"{answer.get('reason')}")
        settings["ram_gib"] = round(math.ceil(answer["minimum"]["ram"] * 2) / 2, 1)
        answer = self.plan(settings)
        self.assertTrue(answer["ok"], f"{size}²: RAM {settings['ram_gib']}: {answer.get('reason')}")
        self.assertEqual(answer["profile"]["dit"], "convrot")
        # And it is the least on the slider: one step of VRAM less does not fit.
        less = dict(settings, vram_gib=round(settings["vram_gib"] - 0.1, 1))
        self.assertFalse(self.plan(less)["ok"], size)
        return minimum

    def test_1008(self):
        minimum = self.check(1008)
        self.assertNotEqual(round(minimum["vram"], 2), minimum["vram"])  # the case the review found

    def test_1312(self):
        self.check(1312)

    def test_1648(self):
        self.check(1648)

    def test_1024(self):
        self.check(1024)


if __name__ == "__main__":
    unittest.main()
