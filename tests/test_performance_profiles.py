"""The performance mode's profiles of 0.2.0 (docs/performance.md, "Profiles"): ConvRot's
compiled transformer, the step cache, their memory, the compile priced as a cost of the
first image, Triton's gate and the fallback. CPU only: the planner's inputs come from
``tests/data`` (synthetic.py); the engine is built without its weights."""

import json
from dataclasses import replace
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

from zimage_consumer import budget, models, server
from zimage_consumer.engine import Engine, Request

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synthetic  # noqa: E402


def fp8_of(inventory):
    def mark(items):
        return [replace(item, work_bytes=item.device_bytes, dequant_bytes=item.device_bytes) for item in items]

    return budget.Inventory(mark(inventory.text), mark(inventory.dit), mark(inventory.refiners), inventory.base,
                            inventory.vae, inventory.vae_config)


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bf16, cls.convrot, cls.machine = synthetic.inventory(), synthetic.convrot(), synthetic.laptop()
        cls.fp8 = fp8_of(cls.bf16)

    def plan(self, width=1024, height=1024, vram=5.5, ram=8.0, **options):
        options = {"mode": "performance", "fp8": self.fp8, "convrot": self.convrot, **options}
        return budget.plan(self.bf16, self.machine, width, height, vram, ram, **options)


class StepCacheMemory(Base):
    def test_its_reserve_is_the_float32_residual_per_token(self):
        self.assertEqual(budget.step_cache_reserve(4224, ()), 0)
        self.assertEqual(budget.step_cache_reserve(4224), 4224 * 3840 * 14)
        self.assertAlmostEqual(budget.step_cache_reserve(4224) / 2**20, 216.6, delta=0.1)

    def test_it_takes_vram_from_the_resident_blocks(self):
        args = (self.convrot, self.machine, 1024, 1024, 4.0, 4 * 2**30, 0)
        without = budget.evaluate(*args)
        with_cache = budget.evaluate(*args, step_cache=(7,))
        self.assertLess(with_cache["layout"]["available_MiB"], without["layout"]["available_MiB"])
        self.assertLessEqual(with_cache["layout"]["resident_blocks"], without["layout"]["resident_blocks"])
        self.assertEqual(with_cache["runtime"]["step_cache"], [7])
        self.assertNotIn("step_cache", without["runtime"])  # exact plans are as they were
        need = budget.minimum_vram_gib(self.convrot, self.machine, 1024, 1024, step_cache=(7,))
        self.assertAlmostEqual(need - budget.minimum_vram_gib(self.convrot, self.machine, 1024, 1024),
                               budget.step_cache_reserve(budget.dit_tokens(1024, 1024)) / 2**30, places=6)

    def test_compiled_blocks_keep_room_for_fragmentation(self):
        tokens = budget.dit_tokens(1024, 1024)
        self.assertEqual(budget.compiled_reserve(tokens, False), 0)
        self.assertAlmostEqual(budget.compiled_reserve(tokens, True) / 2**20, 253.4, delta=0.1)
        eager = replace(self.convrot, compiled=False)
        self.assertAlmostEqual(budget.minimum_vram_gib(self.convrot, self.machine, 1024, 1024)
                               - budget.minimum_vram_gib(eager, self.machine, 1024, 1024),
                               budget.compiled_reserve(tokens, True) / 2**30, places=6)
        args = (self.machine, 1024, 1024, 5.5, 6 * 2**30, 0)
        self.assertLess(budget.evaluate(self.convrot, *args)["layout"]["available_MiB"],
                        budget.evaluate(eager, *args)["layout"]["available_MiB"])
        exact = budget.plan(self.bf16, self.machine, 1024, 1024, 5.5, 8.0)  # not compiled: as before
        self.assertEqual(exact["layout"], budget.evaluate(self.bf16, self.machine, 1024, 1024, 5.5,
                                                          exact["runtime"]["ram_cache_gib"] * 2**30,
                                                          exact["runtime"]["dit_cache_blocks"],
                                                          slots=exact["runtime"]["slots"])["layout"])

    def test_a_skipped_step_is_faster(self):
        args = (self.convrot, self.machine, 1024, 1024, 5.5, 6 * 2**30, 0)
        full, skipped = budget.evaluate(*args), budget.evaluate(*args, step_cache=(7,))
        self.assertLess(skipped["seconds"]["denoise"], full["seconds"]["denoise"])


class ExactUnchanged(Base):
    def test_the_exact_mode_ignores_convrot_and_the_step_cache(self):
        reference = budget.plan(self.bf16, self.machine, 1024, 1024, 5.5, 8.0)
        options = {"convrot": self.convrot, "compiled": set(), "compiled_cached": set(), "step_cache": True}
        result = budget.plan(self.bf16, self.machine, 1024, 1024, 5.5, 8.0, **options)
        self.assertEqual(result["profile"], {"dit": "bf16", "text": "bf16", "decode": "exact"})
        self.assertEqual(result["seconds"], reference["seconds"])
        self.assertEqual(result["runtime"], reference["runtime"])
        self.assertNotIn("compile", result)
        self.assertTrue(result["exact"])

    def test_the_step_cache_is_never_exact(self):
        profile = {"dit": "bf16", "text": "bf16", "decode": "exact"}
        self.assertTrue(budget.is_exact(profile))
        self.assertFalse(budget.is_exact({**profile, "step_cache": [7]}))
        self.assertFalse(budget.is_exact({**profile, "dit": "convrot"}))
        self.assertEqual(budget.loss_of({**profile, "dit": "convrot", "step_cache": [7]}),
                         budget.LOSS["convrot"] + budget.LOSS["step_cache"])
        self.assertLess(budget.LOSS["convrot"], budget.LOSS["fp8"])  # 26.7 dB against 23.7 (docs/convrot.md)
        self.assertEqual(budget.gives_up({**profile, "dit": "convrot", "step_cache": [7], "decode": "tiles"}),
                         ["ConvRot int8 transformer", "step 7 reused", "tiled decode"])
        self.assertEqual(budget.gives_up(profile), [])


class ConvRotPlanning(Base):
    def test_its_graphs_are_one_per_token_count(self):
        self.assertEqual(budget.compile_keys(1024, 1024), {4096, 4224})
        self.assertEqual(budget.compile_keys(1280, 720), {3616, 3744})
        # The wide size's layers (with a short prompt) run on 1024²'s noise graph: one compile.
        self.assertEqual(budget.compile_keys(1344, 768, 64) - budget.compile_keys(1024, 1024), {4032})

    def test_the_compile_is_a_cost_of_the_first_image(self):
        keys = budget.compile_keys(1024, 1024)
        cold = self.plan(allowed={"dit": {"convrot"}, "text": {"bf16"}})
        self.assertEqual(cold["profile"]["dit"], "convrot")
        self.assertEqual(cold["seconds"]["compile"], 2 * self.machine.compile_s)
        self.assertEqual(cold["compile"], sorted(keys))
        cached = self.plan(allowed={"dit": {"convrot"}, "text": {"bf16"}}, compiled_cached=keys)
        self.assertEqual(cached["seconds"]["compile"], 2 * self.machine.compile_cached_s)
        self.assertGreaterEqual(cold["seconds"]["total_range"][0], cold["seconds"]["total"] - 0.1)  # the range too
        warm = self.plan(allowed={"dit": {"convrot"}, "text": {"bf16"}}, compiled=keys)
        self.assertNotIn("compile", warm["seconds"])
        self.assertEqual(warm["compile"], [])
        self.assertAlmostEqual(cold["seconds"]["total"] - warm["seconds"]["total"], 2 * self.machine.compile_s,
                               delta=0.02)

    def test_its_block_time_is_measured_or_a_ratio_of_the_bf16_block(self):
        machine = budget.Machine()
        self.assertAlmostEqual(machine.convrot_block_seconds(4224),
                               budget.CONVROT_BLOCK_RATIO * machine.block_seconds(4224))
        machine.convrot_block_a = 1e-5
        self.assertAlmostEqual(machine.convrot_block_seconds(4224), 4224e-5)
        old = budget.Machine.load(synthetic.DATA / "laptop-machine.json")  # a profile from before ConvRot
        self.assertEqual((old.convrot_block_a, old.compile_s), (0.0, 12.0))

    def test_warm_it_wins_the_performance_mode_with_the_step_cache_at_1024(self):
        result = self.plan(compiled=budget.compile_keys(1024, 1024))
        self.assertEqual(result["profile"], {"dit": "convrot", "text": "bf16", "decode": "exact", "step_cache": [7]})
        self.assertIn("rs", [budget.profile_code(a) for a in result["alternatives"]])
        bf16 = budget.plan(self.bf16, self.machine, 1024, 1024, 5.5, 8.0)
        self.assertLess(result["seconds"]["total"], bf16["seconds"]["total"] * 0.55)

    def test_the_ranking_counts_a_share_of_the_compile(self):
        result = self.plan(512, 512, compiled=set())
        loss = budget.loss_of(result["profile"])
        expected = ((result["seconds"]["total"] - (1 - budget.COMPILE_SHARE) * result["seconds"].get("compile", 0))
                    * (1 + budget.LOSS_PRICE[0] * loss) + budget.LOSS_PRICE[1] * loss)
        self.assertAlmostEqual(budget.score(result), expected)

    def test_format_plan_says_it(self):
        text = budget.format_plan(self.plan())
        self.assertIn("transformer convrot", text)
        self.assertIn("step cache [7]", text)
        self.assertIn("compile 24", text)


class Groups(Base):
    def test_a_group_never_has_the_step_cache(self):
        result = self.plan(images=2, compiled=budget.compile_keys(1024, 1024))
        self.assertNotIn("step_cache", result["profile"])
        self.assertFalse(any(a.get("step_cache") for a in result["alternatives"]))

    def test_later_groups_find_the_graphs_compiled(self):
        result = budget.plan_group(self.bf16, self.machine, 1024, 1024, 5.5, 8.0, 3, max_group=1, mode="performance",
                                   fp8=self.fp8, convrot=self.convrot)
        self.assertEqual(result["group"], 1)
        compiles = [p["seconds"].get("compile", 0.0) for p in result["plans"]]
        self.assertGreater(compiles[0], 0)
        self.assertEqual(compiles[1:], [0.0, 0.0])
        self.assertTrue(all(p["profile"].get("step_cache") == [7] for p in result["plans"]))

    def test_the_faster_valid_option_wins(self):
        result = budget.plan_group(self.bf16, self.machine, 1024, 1024, 5.5, 8.0, 4, mode="performance",
                                   fp8=self.fp8, convrot=self.convrot, compiled=budget.compile_keys(1024, 1024))
        fastest = min(seconds for _, seconds in result["candidates"])
        self.assertLessEqual(result["seconds"], fastest * 1.03)
        for plan in result["plans"]:
            if plan["request"].get("images", 1) > 1:
                self.assertNotIn("step_cache", plan["profile"])


class TritonGate(Base):
    def test_without_convrot_allowed_fp8_then_the_exact_weights(self):
        allowed = {"dit": {"bf16", "fp8"}, "text": {"bf16"}}  # ConvRot installed, Triton not checked
        result = self.plan(allowed=allowed)
        self.assertEqual({a["dit"] for a in result["alternatives"]}, {"bf16", "fp8"})  # the faster wins
        result = self.plan(allowed={"dit": {"fp8"}, "text": {"bf16"}})
        self.assertEqual(result["profile"]["dit"], "fp8")
        result = self.plan(allowed={"dit": {"bf16"}, "text": {"bf16"}})
        self.assertEqual(result["profile"]["dit"], "bf16")
        self.assertNotIn("compile", result["seconds"])

    def engine(self, triton):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, True)
        engine = Engine.__new__(Engine)
        engine.snapshot = root / models.SNAPSHOT
        engine.fp8_dir, engine.lossless_dir = root / "fp8", root / "lossless"
        engine.convrot_dir = root / "convrot"
        engine.lossless_wanted = False
        engine.compile_dir = root / ".zic-compile"
        engine.compiled_keys = set()
        found = mock.Mock()
        found.dit = {"bf16": root / "t", "convrot": root / "c"}
        found.text = {"bf16": root / "e"}
        found.allowed.return_value = {"dit": {"bf16", "convrot"}, "text": {"bf16"}}
        inventories = {"bf16": self.bf16, "convrot": replace(self.convrot, compiled=False)}
        with mock.patch.object(models, "planner_weights", return_value=found), \
                mock.patch.object(budget.Inventory, "from_snapshot",
                                  side_effect=lambda s, d=None, t=None: inventories["convrot" if d == root / "c"
                                                                                    else "bf16"]), \
                mock.patch.object(Engine, "triton_ready", return_value=triton):
            engine.refresh_weights()
        return engine

    def test_the_engine_offers_convrot_only_once_triton_is_checked(self):
        engine = self.engine(triton=False)
        self.assertEqual(engine.allowed["dit"], {"bf16"})
        self.assertTrue(engine.convrot.compiled)
        engine = self.engine(triton=True)
        self.assertEqual(engine.allowed["dit"], {"bf16", "convrot"})

    def test_triton_ready_reads_the_managers_record(self):
        engine = self.engine(triton=False)
        with mock.patch.object(models.Registry, "records", return_value={}):
            self.assertFalse(engine.triton_ready())
        with mock.patch.object(models.Registry, "records", side_effect=OSError("unreadable")):
            self.assertFalse(engine.triton_ready())


class TritonInThisProcess(Base):
    engine = TritonGate.engine

    def test_a_late_install_is_found_when_pytorch_was_not_asked_before(self):
        import torch.utils._triton as found
        from zimage_consumer import triton_setup
        for asked, expected_invalidate in ((False, True), (True, False)):
            has = mock.Mock(return_value=True)
            has.cache_info = mock.Mock(return_value=mock.Mock(currsize=int(asked)))
            package = mock.Mock()
            package.cache_info = mock.Mock(return_value=mock.Mock(currsize=0))
            with mock.patch.object(found, "has_triton", has), mock.patch.object(found, "has_triton_package", package),                     mock.patch("importlib.invalidate_caches") as invalidate:
                self.assertTrue(triton_setup.usable_here())
            self.assertEqual(invalidate.called, expected_invalidate)

    def test_a_process_told_no_triton_needs_a_restart(self):
        import torch.utils._triton as found
        from zimage_consumer import triton_setup
        has = mock.Mock(return_value=False)
        has.cache_info = mock.Mock(return_value=mock.Mock(currsize=1))
        with mock.patch.object(found, "has_triton", has):
            self.assertFalse(triton_setup.usable_here())
        with mock.patch.object(models.Registry, "records", return_value={"triton": {}}),                 mock.patch("zimage_consumer.triton_setup.state", return_value={"state": "available"}),                 mock.patch("zimage_consumer.triton_setup.usable_here", return_value=False):
            engine = self.engine(triton=False)
            self.assertFalse(engine.triton_ready())
            self.assertTrue(engine.triton_restart)
            with mock.patch.object(models, "missing_for", return_value={"download_GB": 0}):
                self.assertIn("restart the server", str(engine.missing("performance")))

    def test_the_inductor_cache_goes_beside_the_models_unless_the_user_chose(self):
        from zimage_consumer import engine as module
        source = Path(module.__file__).read_text(encoding="utf-8")
        self.assertIn('os.environ["TORCHINDUCTOR_CACHE_DIR"] = USER_INDUCTOR_CACHE or str(self.compile_dir / "inductor")',
                      source)

    def test_a_failed_compile_takes_convrot_out_of_the_plans(self):
        engine = self.engine(triton=True)
        convrot = {"profile": {"dit": "convrot", "text": "bf16", "decode": "exact"}}
        engine._compile_failed(convrot, RuntimeError("out of memory"))  # not a compile error
        self.assertIn("convrot", engine.allowed["dit"])
        error = type("TritonMissing", (RuntimeError,), {"__module__": "torch._inductor.exc"})("no triton here")
        engine._compile_failed({"profile": {"dit": "bf16", "text": "bf16", "decode": "exact"}}, error)
        self.assertIn("convrot", engine.allowed["dit"])  # another profile's failure
        engine._compile_failed(convrot, error)
        self.assertEqual(engine.allowed["dit"], {"bf16"})
        self.assertIn("TritonMissing: no triton here", engine.convrot_error)


class CompiledGraphs(Base):
    engine = TritonGate.engine

    def test_the_graphs_compiled_are_remembered_for_the_next_process(self):
        engine = self.engine(triton=True)
        versions = mock.patch("zimage_consumer.triton_setup.torch_version", return_value="2.15.0+cu132")
        triton = mock.patch("zimage_consumer.engine._triton_version", return_value="3.9.0")
        with versions, triton:
            self.assertEqual(engine.compiled_cached(), set())
            engine._remember_compiled([4096, 4224])  # plan["compile"]
            self.assertEqual(engine.compiled_keys, {4096, 4224})
            later = self.engine(triton=True)
            later.compile_dir = engine.compile_dir
            self.assertEqual(later.compiled_cached(), {4096, 4224})
            later._remember_compiled([1024])  # adds to what is there
            self.assertEqual(len(engine.compiled_cached()), 3)
        record = json.loads((engine.compile_dir / "graphs.json").read_text(encoding="utf-8"))
        self.assertEqual(record["torch"], "2.15.0+cu132")
        with mock.patch("zimage_consumer.triton_setup.torch_version", return_value="2.16.0"), triton:
            self.assertEqual(engine.compiled_cached(), set())  # another PyTorch compiles again

    def test_the_planner_is_told_what_is_compiled(self):
        engine = self.engine(triton=True)
        engine.compiled_keys = {4096}
        engine.prompt_cache = (16, None)
        engine.cached_now, engine.loaded, engine.runtime = set(), None, None
        engine.tokenizer = mock.Mock()
        with mock.patch.object(Engine, "caption_tokens", return_value=128), \
                mock.patch.object(Engine, "compiled_cached", return_value={4224}), \
                mock.patch.object(Engine, "_lossless", return_value=None):
            options = engine._plan_options([Request("a cat", 1024, 1024, 1, 5.5, 8.0, "performance")], True)
            self.assertIs(options["convrot"], engine.convrot)
            self.assertEqual(options["compiled"], {4096})
            self.assertEqual(options["compiled_cached"], {4224})
            exact = engine._plan_options([Request("a cat", 1024, 1024, 1, 5.5, 8.0, "exact")], True)
            self.assertIsNone(exact["convrot"])


class Metadata(unittest.TestCase):
    GOOD = {"request": {"prompt": "a cat", "width": 1024, "height": 1024, "seed": 1, "vram_gib": 5.5, "ram_gib": 8.0,
                        "mode": "performance"},
            "profile": {"dit": "convrot", "text": "bf16", "decode": "exact", "step_cache": [7]}, "exact": False,
            "pixels_sha256": "ab" * 32, "seconds": {"total": 15.1}, "predicted_seconds": 15.4, "steps": 8,
            "guidance_scale": 0.0, "created": "2026-12-07T10:00:00"}

    def test_a_convrot_image_with_the_step_cache_passes(self):
        clean = server.public_metadata(self.GOOD)
        self.assertEqual(clean["profile"], self.GOOD["profile"])

    def test_a_strange_step_cache_is_refused(self):
        for steps in ([0], [9], ["7"], [True], "7", [7.0]):
            data = json.loads(json.dumps(self.GOOD))
            data["profile"]["step_cache"] = steps
            self.assertIsNone(server.public_metadata(data), steps)


if __name__ == "__main__":
    unittest.main()
