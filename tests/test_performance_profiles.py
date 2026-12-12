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

from zimage_consumer import budget, models, precompile, server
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
    def test_one_graph_serves_every_size_and_caption_length(self):
        # 0.2.0's prompt fix: the compiled blocks' token dimension is dynamic.
        for width, height in ((256, 256), (512, 512), (1024, 1024), (1280, 720), (1344, 768), (2048, 2048)):
            for caption in range(32, 513, 32):
                self.assertEqual(budget.compile_keys(width, height, caption), {budget.COMPILED_GRAPH})

    def test_a_new_prompt_never_compiles_after_the_first_image(self):
        allowed = {"dit": {"convrot"}, "text": {"bf16"}}
        first = self.plan(allowed=allowed, caption_tokens=64, compiled=set())
        self.assertEqual(first["compile"], [budget.COMPILED_GRAPH])
        compiled = set(first["compile"])  # Engine._remember_compiled
        for width, height in ((1024, 1024), (512, 512), (1344, 768)):
            for caption in (32, 96, 160, 288, 512):
                later = self.plan(width, height, allowed=allowed, caption_tokens=caption, compiled=compiled)
                self.assertEqual(later["compile"], [], (width, height, caption))
                self.assertNotIn("compile", later["seconds"])
        # A restarted server: the graph from the cache on disk, for any first prompt and size.
        restarted = self.plan(1344, 768, allowed=allowed, caption_tokens=512, compiled=set(), compiled_cached=compiled)
        self.assertEqual(restarted["seconds"]["compile"],
                         round(self.machine.compile_cached_s + self.machine.compile_start_s, 2))

    def test_the_compile_is_a_cost_of_the_first_image(self):
        keys = budget.compile_keys(1024, 1024)
        cold = self.plan(allowed={"dit": {"convrot"}, "text": {"bf16"}})
        self.assertEqual(cold["profile"]["dit"], "convrot")
        # The first compiled image of the process also starts dynamo, inductor and Triton.
        start = self.machine.compile_start_s
        self.assertEqual(cold["seconds"]["compile"], self.machine.compile_s + start)
        self.assertEqual(cold["compile"], sorted(keys))
        cached = self.plan(allowed={"dit": {"convrot"}, "text": {"bf16"}}, compiled_cached=keys)
        self.assertEqual(cached["seconds"]["compile"], self.machine.compile_cached_s + start)
        self.assertGreaterEqual(cold["seconds"]["total_range"][0], cold["seconds"]["total"] - 0.1)  # the range too
        warm = self.plan(allowed={"dit": {"convrot"}, "text": {"bf16"}}, compiled=keys)
        self.assertNotIn("compile", warm["seconds"])
        self.assertEqual(warm["compile"], [])
        self.assertAlmostEqual(cold["seconds"]["total"] - warm["seconds"]["total"],
                               self.machine.compile_s + start, delta=0.02)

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

    def test_the_fp8_text_encoder_beside_convrot_pays_its_loss_in_full(self):
        # 2.6 dB for about a second (docs/performance.md): it took 2 units instead of 4, and
        # the planner chose it on the laptop.
        profile = {"dit": "convrot", "text": "bf16", "decode": "exact", "step_cache": [7]}
        self.assertEqual(budget.loss_of({**profile, "text": "fp8"}) - budget.loss_of(profile), budget.LOSS["fp8"])
        both = {"dit": "fp8", "text": "fp8", "decode": "exact"}
        self.assertEqual(budget.loss_of(both) - budget.loss_of({**both, "text": "bf16"}), budget.LOSS["two_weights"])

        half = [replace(i, host_bytes=i.host_bytes // 2, device_bytes=i.device_bytes // 2) for i in self.fp8.text]
        # The FP8 transformer: ConvRot's bytes, and a bf16 work buffer.
        dit, refiners = ([replace(i, work_bytes=b.device_bytes, dequant_bytes=b.device_bytes // 6)
                          for i, b in zip(getattr(self.convrot, part), getattr(self.bf16, part))]
                         for part in ("dit", "refiners"))
        machine = replace(self.machine, disk_Bps=1.6e9, text_layer_s=0.002)
        for size in (512, 1024):
            for vram, ram in ((3, 6), (3, 8), (3.5, 6), (4, 6)):
                with self.subTest(size=size, vram=vram, ram=ram):
                    result = budget.plan(self.bf16, machine, size, size, vram, ram, mode="performance",
                                         fp8=replace(self.fp8, text=half, dit=dit, refiners=refiners),
                                         convrot=self.convrot, compiled=budget.compile_keys(size, size))
                    # Nor FP8 in both, which won at 512² with 3 / 8 and 3.5 / 6 GiB: slower than ConvRot
                    # under the FP8 text encoder and farther from the original, its sum of losses is smaller.
                    self.assertEqual((result["profile"]["dit"], result["profile"]["text"]), ("convrot", "bf16"))
                    fastest = result["alternatives"][0]  # or the case would show nothing
                    self.assertEqual((fastest["dit"], fastest["text"]), ("convrot", "fp8"))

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
        self.assertIn(f"compile {round(self.machine.compile_s + self.machine.compile_start_s)}", text)


class Dominance(unittest.TestCase):
    def test_only_the_same_decode_and_steps_are_compared(self):
        # External review of 0.3.0, P2-5: FP8 in both with every step and the full decode was
        # dropped for a ConvRot candidate that was faster by its tiles or its skipped step.
        def candidate(dit, total, decode="exact", steps=()):
            return {"profile": {"dit": dit, "text": "fp8", "decode": decode, "step_cache": list(steps)},
                    "seconds": {"total": total}}
        fp8 = candidate("fp8", 10.0)
        for faster, dropped in ((candidate("convrot", 9.0), True), (candidate("convrot", 11.0), False),
                                (candidate("convrot", 9.0, "tiles"), False), (candidate("convrot", 9.0, steps=(7,)), False),
                                (candidate("bf16", 9.0), False)):
            with self.subTest(faster=faster):
                self.assertEqual(budget._without_dominated([fp8, faster]), [faster] if dropped else [fp8, faster])
        tiled = candidate("fp8", 10.0, "tiles", (7,))
        same = candidate("convrot", 9.0, "tiles", (7,))
        self.assertEqual(budget._without_dominated([fp8, tiled, same]), [fp8, same])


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
        triton = mock.patch("zimage_consumer.triton_setup.triton_version", return_value=("triton", "3.9.0"))
        gpu = mock.patch.object(precompile, "device", return_value="Test GPU sm_89")  # a process that knows its GPU
        from tests.test_precompile import own_cache
        from tests.test_warmup import FakeBlocks
        own_cache(self, engine.compile_dir)  # this test's inductor cache, with the graph's file under its key
        graph = precompile.inductor_dir(engine.compile_dir) / "aotautograd" / "perf-key" / "entry"
        graph.parent.mkdir(parents=True)
        graph.write_bytes(b"cached")
        engine.blocks = FakeBlocks(keys=["perf-key"])  # the image's compiled blocks (CompiledBlocks.cache_keys)
        with versions, triton, gpu:
            self.assertEqual(engine.compiled_cached(), set())
            engine._remember_compiled([budget.COMPILED_GRAPH])  # plan["compile"]
            self.assertEqual(engine.compiled_keys, {budget.COMPILED_GRAPH})
            later = self.engine(triton=True)
            later.compile_dir = engine.compile_dir
            self.assertEqual(later.compiled_cached(), {budget.COMPILED_GRAPH})
            later._remember_compiled([budget.COMPILED_GRAPH])  # nothing new: kept as it is
            self.assertEqual(engine.compiled_cached(), {budget.COMPILED_GRAPH})
        record = json.loads((engine.compile_dir / "graphs.json").read_text(encoding="utf-8"))
        self.assertEqual(record["torch"], "2.15.0+cu132")
        self.assertEqual(record["graphs"], [budget.COMPILED_GRAPH])
        with mock.patch("zimage_consumer.triton_setup.torch_version", return_value="2.16.0"), triton:
            self.assertEqual(engine.compiled_cached(), set())  # another PyTorch compiles again

    def test_the_graphs_of_0_2_0_before_the_fix_are_not_the_dynamic_one(self):
        # Its record listed token counts (one static graph each): the dynamic graph is not
        # in the inductor's cache yet, so the next process pays a compile, priced cold.
        engine = self.engine(triton=True)
        engine.compile_dir.mkdir(parents=True)
        path = engine.compile_dir / "graphs.json"
        with mock.patch("zimage_consumer.triton_setup.torch_version", return_value="2.15.0+cu132"), \
                mock.patch("zimage_consumer.triton_setup.triton_version", return_value=("triton", "3.9.0")):
            path.write_text(json.dumps({"torch": "2.15.0+cu132", "triton": "3.9.0", "graphs": [4096, 4160, 4224]}),
                            encoding="utf-8")
            self.assertEqual(engine.compiled_cached(), set())
            engine._remember_compiled([budget.COMPILED_GRAPH])
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["graphs"], [budget.COMPILED_GRAPH])

    def test_the_planner_is_told_what_is_compiled(self):
        engine = self.engine(triton=True)
        engine.compiled_keys = {4096}
        engine.prompt_cache = (16, None)
        engine.cached_now, engine.loaded, engine.runtime = set(), None, None
        engine.tokenizer = mock.Mock()
        with mock.patch.object(Engine, "caption_tokens", return_value=128), \
                mock.patch.object(Engine, "compiled_cached", return_value={4224}):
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


# ---- 0.2.0 review: groups, the compile start, the step cache's memory, ConvRot failures ------


class ReviewPlanner(Base):
    def test_a_group_never_has_convrot(self):
        # I3: a group runs its images in worker threads, where ConvRot was never measured.
        for images in (2, 3):
            result = self.plan(images=images, compiled=budget.compile_keys(1024, 1024))
            self.assertNotEqual(result["profile"]["dit"], "convrot")
            self.assertFalse(any(a["dit"] == "convrot" for a in result["alternatives"]))
        self.assertEqual(self.plan(compiled=budget.compile_keys(1024, 1024))["profile"]["dit"], "convrot")

    def test_with_convrot_alone_a_group_is_refused_and_one_image_runs_at_a_time(self):
        allowed = {"dit": {"convrot"}, "text": {"bf16"}}
        with self.assertRaises(budget.Infeasible) as refused:
            self.plan(images=2, allowed=allowed)
        self.assertIn("one image at a time", refused.exception.reason)
        result = budget.plan_group(self.bf16, self.machine, 1024, 1024, 5.5, 8.0, 3, mode="performance",
                                   fp8=self.fp8, convrot=self.convrot, allowed=allowed)
        self.assertEqual(result["group"], 1)
        self.assertTrue(all(p["profile"]["dit"] == "convrot" for p in result["plans"]))

    def test_the_process_start_is_paid_once(self):
        # Acceptance r4, open item 1: the first ConvRot image of a new process.
        keys = budget.compile_keys(1024, 1024)
        allowed = {"dit": {"convrot"}, "text": {"bf16"}}
        first = self.plan(allowed=allowed, compiled=set(), compiled_cached=keys)
        self.assertAlmostEqual(first["seconds"]["compile"],
                               self.machine.compile_cached_s + self.machine.compile_start_s)
        # A process that has compiled another size: nothing to compile, no start.
        later = self.plan(1344, 768, allowed=allowed, compiled=keys, compiled_cached=set())
        self.assertEqual(later["compile"], [])
        self.assertNotIn("compile", later["seconds"])
        self.assertEqual(budget.Machine().compile_start_s, budget.Machine.load(
            synthetic.DATA / "laptop-machine.json").compile_start_s)  # an older profile gets the default


class BudgetCommandLine(unittest.TestCase):
    """M16: the budget CLI plans ConvRot when given its directory, and its legend is whole."""

    def test_the_legend_names_every_code(self):
        import inspect
        source = inspect.getsource(budget.main)
        for code in ("d = FP8 transformer", "r = ConvRot transformer", "x = FP8 text encoder", "s = step cache",
                     "t = tiled decode", "c = compressed transformer", "k = compressed text encoder"):
            self.assertIn(code, source)

    def test_convrot_dir_is_planned(self):
        seen = {}
        real = budget.plan

        def plan(*args, **options):
            seen.update(options)
            return real(*args, **options)

        from zimage_consumer import models
        installed = models.Weights(dit={"bf16": "t"}, text={"bf16": "e"})  # the CLI adds --convrot-dir
        with mock.patch.object(budget.Inventory, "from_snapshot", side_effect=lambda *a, **k: synthetic.inventory()), \
                mock.patch.object(models, "planner_weights", return_value=installed), \
                mock.patch.object(models, "convrot_component", side_effect=lambda snapshot, d: d), \
                mock.patch.object(budget.Machine, "load", return_value=synthetic.laptop()), \
                mock.patch.object(budget, "plan", side_effect=plan), mock.patch("builtins.print"):
            # The weights are synthetic: --convrot-dir's check on files is
            # tests/test_convrot_staging.py's (third re-review of 0.2.0).
            budget.main(["--machine", "m.json", "--mode", "performance", "--convrot-dir", "x/transformer"])
        self.assertTrue(seen["convrot"].compiled)


class CompileFailures(unittest.TestCase):
    """M2: a ConvRot failure from its compiled blocks, whatever module raised it, stops
    ConvRot in the process, and the image is planned again without it, once."""

    def engine(self):
        engine = Engine.__new__(Engine)
        engine.convrot_error = None
        engine.allowed = {"dit": {"bf16", "convrot"}, "text": {"bf16"}}
        engine.inventory = object()
        return engine

    def test_a_triton_error_after_the_compile_counts(self):
        import torch
        engine = self.engine()
        error = RuntimeError("PTX: out of resources")
        error.zic_compiled_block = True
        self.assertTrue(engine._compile_failed({"profile": {"dit": "convrot"}}, error))
        self.assertEqual(engine.allowed["dit"], {"bf16"})
        engine = self.engine()
        oom = torch.OutOfMemoryError("CUDA out of memory")
        oom.zic_compiled_block = True
        self.assertFalse(engine._compile_failed({"profile": {"dit": "convrot"}}, oom))  # the budget's
        self.assertFalse(engine._compile_failed({"profile": {"dit": "bf16"}}, error))
        self.assertIsNone(engine.convrot_error)

    def test_the_compiled_block_marks_its_errors(self):
        import torch
        from zimage_consumer.compiled import CompiledBlocks
        blocks = CompiledBlocks("bf16")

        def failing(*args):
            raise RuntimeError("triton: launch failed")

        blocks.function = failing
        blocks.tensors = lambda block: [None] * 30
        x = torch.zeros(1, 4, 8)
        with self.assertRaises(RuntimeError) as raised:
            blocks(object(), x, None, None, None)
        self.assertTrue(raised.exception.zic_compiled_block)

    def test_the_image_is_planned_again_without_convrot(self):
        engine = self.engine()
        engine.lock = __import__("threading").Lock()
        calls, events = [], []

        def generate(request, progress, cancel):
            calls.append(set(engine.allowed["dit"]))
            if len(calls) == 1:
                error = RuntimeError("triton: launch failed")
                error.zic_compiled_block = True
                assert engine._compile_failed({"profile": {"dit": "convrot"}}, error)
                error.zic_convrot_failed = True
                raise error

            class Result:
                plan = {"profile": {"dit": "bf16"}}
            return Result()

        engine._generate = generate
        result = engine.generate(Request("a cat", mode="performance"), events.append)
        self.assertEqual(calls, [{"bf16", "convrot"}, {"bf16"}])
        self.assertEqual(events[0]["phase"], "retry")
        self.assertIn("launch failed", result.plan["convrot_fallback"])

    # External review 0.2.0, item 10: the retry needs another transformer.

    def failing_engine(self, dits):
        import tempfile
        import threading
        engine = self.engine()
        engine.allowed = {"dit": set(dits), "text": {"bf16"}}
        engine.lock = threading.Lock()
        engine.inventory = engine.convrot = object()
        engine.snapshot = Path(tempfile.mkdtemp()) / "Z-Image-Turbo"
        self.addCleanup(__import__("shutil").rmtree, engine.snapshot.parent, True)
        engine.calls = []

        def generate(request, progress, cancel):
            engine.calls.append(set(engine.allowed["dit"]))
            if not engine.mode_ready(request.mode):  # as the admission (Engine._admitted) does
                raise engine.missing(request.mode)
            if len(engine.calls) == 1:
                error = RuntimeError("triton: launch failed")
                error.zic_compiled_block = True
                assert engine._compile_failed({"profile": {"dit": "convrot"}}, error)
                error.zic_convrot_failed = True
                raise error

            class Result:
                plan = {"profile": {"dit": sorted(engine.allowed["dit"])[0]}}
            return Result()

        engine._generate = generate
        return engine

    def test_the_performance_pack_alone_has_no_alternative(self):
        engine = self.failing_engine({"convrot"})
        events = []
        with self.assertRaises(budget.Infeasible) as raised:
            engine.generate(Request("a cat", mode="performance"), events.append)
        self.assertEqual(len(engine.calls), 1)  # not made again without ConvRot: nothing to make it with
        self.assertNotIn("retry", [e["phase"] for e in events])
        for reason in (raised.exception.reason, engine.missing("performance").reason):
            self.assertIn("launch failed", reason)  # ConvRot's own error
            self.assertIn("install another transformer", reason)
            self.assertIn("restart the server", reason)
            self.assertNotIn("Triton", reason)
        self.assertEqual(raised.exception.needs["models"], "performance")

    def test_the_page_says_convrot_failed_not_download(self):
        app = server.App.__new__(server.App)
        engine = self.engine()
        engine.convrot_error, engine.triton_restart = "RuntimeError: triton: launch failed", False
        engine.allowed = {"dit": set(), "text": {"bf16"}}
        app.engine, app.building, app.engine_error = engine, False, None
        app.manager = mock.Mock()
        app.manager.state.return_value = {"packs": {"performance": {"ready": True, "plan": []}}}
        pack = app.models()["packs"]["performance"]
        self.assertFalse(pack["ready"])
        self.assertEqual(pack["convrot_failed"], engine.convrot_error)

    def test_the_performance_pack_with_the_exact_pack_retries(self):
        engine = self.failing_engine({"convrot", "bf16", "lossless"})
        events = []
        result = engine.generate(Request("a cat", mode="performance"), events.append)
        self.assertEqual(engine.calls, [{"convrot", "bf16", "lossless"}, {"bf16", "lossless"}])
        self.assertEqual([e["phase"] for e in events], ["retry"])
        self.assertIn("launch failed", result.plan["convrot_fallback"])


class PerformanceNote(unittest.TestCase):
    """M6: the command line's note on what the performance mode can choose."""

    def test_the_note_follows_what_is_installed(self):
        from zimage_consumer.__main__ import performance_note
        engine = Engine.__new__(Engine)
        engine.fp8, engine.convrot = None, object()
        engine.allowed = {"dit": {"bf16", "convrot"}, "text": {"bf16"}}
        self.assertIsNone(performance_note(engine))  # ConvRot: nothing to say
        engine.allowed = {"dit": {"bf16"}, "text": {"bf16"}}
        self.assertIn("Triton", performance_note(engine))
        engine.convrot = None
        self.assertIn("neither ConvRot nor the FP8", performance_note(engine))
        self.assertIn("step cache", performance_note(engine))
        engine.fp8, engine.allowed = object(), {"dit": {"bf16", "fp8"}, "text": {"bf16"}}
        self.assertIsNone(performance_note(engine))


class PeakRssSampling(unittest.TestCase):
    """M3: the RSS during an image, not only after it."""

    def test_a_transient_is_seen(self):
        import time
        from zimage_consumer.engine import PeakRss
        sampler = PeakRss(interval=0.01)
        before = sampler.peak
        transient = bytearray(256 << 20)  # touched: resident
        for offset in range(0, len(transient), 4096):
            transient[offset] = 1
        time.sleep(0.2)
        del transient
        peak = sampler.stop()
        self.assertGreater(peak - before, 200 << 20)
