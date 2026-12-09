"""Groups of images (docs/multi-image.md): the zig-zag order, one load of each streamed
unit for the whole group, per-image state, per-image generators, no batching, and the
planner's group model. CPU only."""

from collections import OrderedDict
from pathlib import Path
import sys
import threading
import unittest
from unittest import mock

from PIL import Image
import torch

from zimage_consumer import budget, group
sys.path.insert(0, str(Path(__file__).resolve().parent))
import synthetic  # noqa: E402
from zimage_consumer import engine as engine_module
from zimage_consumer.engine import Engine, Request
from zimage_consumer.runtime import CachedRefiner, ConsumerRuntime


class BatonOrder(unittest.TestCase):
    def test_every_image_runs_a_block_before_any_runs_the_next(self):
        log = []

        def job(image):
            def run():
                for block in range(3):
                    group.current().pass_turn()
                    log.append((block, image))
                return image
            return run

        self.assertEqual(group.run([job(i) for i in range(3)]), [0, 1, 2])
        self.assertEqual(log, [(block, image) for block in range(3) for image in range(3)])

    def test_a_barrier_waits_for_every_running_image_then_lets_them_go_in_order(self):
        log = []

        def job(image, blocks):
            def run():
                for block in range(blocks):
                    group.current().pass_turn()
                    log.append(("block", block, image))
                participants = group.current().barrier("decode")
                log.append(("decode", image, tuple(participants)))
            return run

        group.run([job(0, 1), job(1, 3), job(2, 2)])
        decodes = [entry for entry in log if entry[0] == "decode"]
        self.assertEqual(decodes, [("decode", i, (0, 1, 2)) for i in range(3)])
        self.assertEqual(log.index(decodes[0]), len(log) - 3)  # after every block of every image

    def test_an_image_that_ended_does_not_hold_a_barrier(self):
        log = []

        def ends():
            log.append("ended")

        def waits():
            group.current().pass_turn()
            log.append(tuple(group.current().barrier("text")))

        group.run([ends, waits, waits])
        self.assertEqual(log, ["ended", (1, 2), (1, 2)])

    def test_a_failure_stops_the_group_and_is_raised(self):
        reached = []

        def fails():
            group.current().pass_turn()
            raise ValueError("out of memory, say")

        def goes_on():
            for block in range(5):
                group.current().pass_turn()
                reached.append(block)

        with self.assertRaises(ValueError):
            group.run([goes_on, fails, goes_on])
        self.assertLess(len(reached), 4)

    def test_outside_a_group_there_is_no_worker(self):
        self.assertIsNone(group.current())
        seen = group.run([lambda: group.current().tag, lambda: group.current().tag], tags=["a", "b"])
        self.assertEqual(seen, ["a", "b"])


class FakeStream:
    """Records the loads; a unit must be acquired while it runs."""

    def __init__(self):
        self.events = []
        self.bound = set()

    def acquire(self, unit):
        self.bound.add(unit)
        self.events.append(("acquire", unit.name))

    def release(self, unit):
        self.bound.remove(unit)
        self.events.append(("release", unit.name))


class Block(torch.nn.Module):
    def __init__(self, unit, log, weight):
        super().__init__()
        self.unit, self.log, self.weight = unit, log, weight

    def forward(self, x):
        current = self.unit.runtime.dit
        if self.unit not in current["resident"]:
            assert self.unit in current["stream"].bound, f"{self.unit.name} runs unloaded"
        worker = group.current()
        self.log.append((self.unit.name, None if worker is None else worker.index))
        return torch.tanh(x * self.weight + 0.25)


class Unit:
    quantized = False

    def __init__(self, name, runtime, log, weight):
        self.name = name
        self.runtime = runtime
        self.module = Block(self, log, weight)


class RuntimeHooks(unittest.TestCase):
    """The runtime's own forward hooks, on small blocks and a fake stream."""

    def setUp(self):
        self.runtime = ConsumerRuntime.__new__(ConsumerRuntime)
        self.runtime.dit = None
        self.log = []
        self.units = [Unit(f"dit.layers.{i}", self.runtime, self.log, 0.5 + 0.1 * i) for i in range(5)]
        for unit in self.units:
            self.runtime._hook(unit, lambda: self.runtime.dit)
        self.resident = {self.units[2]}

    def phase(self, images):
        self.runtime.dit = {"stream": FakeStream(), "resident": self.resident, "timing_unit": None, "step": 1}
        if images > 1:
            self.runtime.dit.update(held={}, participants=images)
        return self.runtime.dit["stream"]

    def image(self, seed, steps=2):
        x = torch.randn(8, generator=torch.Generator().manual_seed(seed))
        for _ in range(steps):
            for unit in self.units:
                x = unit.module(x)
        return x

    def test_each_streamed_unit_is_loaded_once_per_step_for_the_whole_group(self):
        stream = self.phase(3)
        outputs = group.run([lambda seed=seed: self.image(seed) for seed in (1, 2, 3)])
        streamed = [u.name for u in self.units if u not in self.resident]
        expected = []
        for _ in range(2):
            for name in streamed:
                expected += [("acquire", name), ("release", name)]
        self.assertEqual(stream.events, expected)
        # Zig-zag: each block for image 0, 1, 2 before the next block
        names = [u.name for u in self.units]
        self.assertEqual(self.log, [(name, image) for _ in range(2) for name in names for image in range(3)])
        # Every image is the one it is alone
        for seed, output in zip((1, 2, 3), outputs):
            self.phase(1)
            alone = self.image(seed)
            self.assertTrue(torch.equal(output, alone))


class RefinerPerImage(unittest.TestCase):
    def test_each_image_reuses_its_own_context_refiner_output(self):
        calls = []

        class Block(torch.nn.Module):
            def forward(self, x, mask, freqs):
                calls.append(1)
                return x * 2

        refiner = CachedRefiner(Block())
        refiner.allow_reuse = True

        def image(value):
            def run():
                outputs = []
                for _ in range(3):  # steps
                    group.current().pass_turn()
                    outputs.append(refiner(torch.full((4,), float(value)), None, None))
                return outputs
            return run

        results = group.run([image(1), image(5)])
        self.assertEqual(len(calls), 2)  # once per image, then reused
        self.assertEqual(refiner.hits, 4)
        for value, outputs in zip((1, 5), results):
            for output in outputs:
                self.assertTrue(torch.equal(output, torch.full((4,), 2.0 * value)))


class FakePipe:
    def __init__(self, calls):
        self.calls = calls

    def __call__(self, prompt, height, width, num_inference_steps, guidance_scale, generator,
                 callback_on_step_end, callback_on_step_end_tensor_inputs):
        self.calls.append({"prompt": prompt, "generator": generator})
        if not isinstance(prompt, str) or not isinstance(generator, torch.Generator):
            raise TypeError("a batched call")
        latents = torch.randn(4, generator=generator)
        for step in range(num_inference_steps):
            callback_on_step_end(self, step, step, {"latents": latents})
        pixels = (latents.clamp(-2, 2) * 60 + 128).to(torch.uint8).numpy().reshape(2, 2, 1).repeat(3, axis=2)
        return mock.Mock(images=[Image.fromarray(pixels)], latents=latents)


class FakeRuntime:
    def __init__(self):
        self.calls = []
        self.text_encoder = torch.nn.Identity()
        self.transformer = torch.nn.Identity()

    def generate_group(self, prompts, jobs):
        return [job(FakePipe(self.calls)) for job in jobs]

    def cached_units(self):
        return set()

    def take_report(self):
        return {"ram_cache_MiB": 0}

    def abort(self):
        pass


class EngineGroup(unittest.TestCase):
    def setUp(self):
        engine = Engine.__new__(Engine)
        engine.machine, engine.inventory, engine.fp8 = synthetic.laptop(), synthetic.inventory(), None
        engine.prompt_cache, engine.io = (16, None), "direct"
        engine.runtime = engine.loaded = None
        engine.cached_now, engine.encoded = set(), OrderedDict()
        engine.lock, engine.busy, engine.device_view = threading.Lock(), False, None
        engine.vram_free_gib = lambda: 6.0
        engine.ram_room_gib = lambda: 64.0  # the host's free RAM is not the limit here
        engine.caption_tokens = lambda prompt: 128
        self.fake = FakeRuntime()

        def runtime_for(plan, request):
            engine.runtime, engine.loaded = self.fake, dict(engine_module.BF16)
            return 0.0

        engine._runtime_for = runtime_for
        self.engine = engine
        for patch in (mock.patch.object(engine_module, "generator", lambda seed: torch.Generator().manual_seed(seed)),
                      mock.patch.object(torch.cuda, "synchronize", lambda *a, **k: None),
                      mock.patch.object(torch.cuda, "reset_peak_memory_stats", lambda *a, **k: None),
                      mock.patch.object(torch.cuda, "max_memory_allocated", lambda *a, **k: 0),
                      mock.patch.object(torch.cuda, "max_memory_reserved", lambda *a, **k: 0)):
            patch.start()
            self.addCleanup(patch.stop)

    def requests(self):
        return [Request(prompt, 512, 512, seed, 5.5, 8.0) for prompt in ("a cat", "a dog") for seed in (7, 8)]

    def test_one_call_per_image_with_its_own_prompt_and_generator(self):
        requests = self.requests()
        results = self.engine.generate_group(requests)
        self.assertEqual(len(self.fake.calls), len(requests))
        for request, call, result in zip(requests, self.fake.calls, results):
            self.assertEqual(call["prompt"], request.prompt)
            self.assertEqual(call["generator"].initial_seed(), request.seed)
            self.assertIs(result.request, request)
        # The latents of each image are those of its own seed
        alone = [torch.randn(4, generator=torch.Generator().manual_seed(r.seed)) for r in requests]
        self.assertEqual(len({r.pixels_sha256 for r in results}), 2)  # two seeds, each twice
        for request, result, expected in zip(requests, results, alone):
            twin = next(other for other in results if other.request.seed == request.seed)
            self.assertEqual(result.pixels_sha256, twin.pixels_sha256)
        self.assertEqual(results[0].seconds["images"], 4)

    def test_a_group_must_share_size_mode_and_budgets(self):
        requests = self.requests()
        requests[1] = Request("a cat", 1024, 1024, 8, 5.5, 8.0)
        with self.assertRaises(ValueError):
            self.engine.generate_group(requests)

    def test_the_planner_chooses_a_group_at_512(self):
        self.assertGreater(self.engine.group_size(self.requests()), 1)
        self.assertEqual(self.engine.group_size(self.requests(), max_group=1), 1)


class GroupPlan(unittest.TestCase):
    def setUp(self):
        self.inventory, self.machine = synthetic.inventory(), synthetic.laptop()

    def plan(self, size, images, vram=5.5, ram=8.0):
        return budget.plan(self.inventory, self.machine, size, size, vram, ram, images=images)

    def test_one_image_is_the_plan_without_a_group(self):
        alone = budget.plan(self.inventory, self.machine, 1024, 1024, 5.5, 8.0)
        self.assertEqual(alone["seconds"], self.plan(1024, 1)["seconds"])
        self.assertEqual(alone["layout"], self.plan(1024, 1)["layout"])

    def test_the_other_images_state_is_reserved(self):
        one = budget.evaluate(self.inventory, self.machine, 1024, 1024, 5.5, 0, 0)
        four = budget.evaluate(self.inventory, self.machine, 1024, 1024, 5.5, 0, 0, images=4)
        state = budget.IMAGE_STATE_BYTES_PER_TOKEN * one["layout"]["tokens"]
        self.assertGreaterEqual(one["layout"]["available_MiB"] - four["layout"]["available_MiB"],
                                3 * state // budget.MiB)
        self.assertGreater(budget.minimum_vram_gib(self.inventory, self.machine, 2048, 2048, images=4),
                           budget.minimum_vram_gib(self.inventory, self.machine, 2048, 2048))

    def test_a_group_reads_the_weights_once(self):
        one, four = self.plan(512, 1), self.plan(512, 4)
        self.assertLess(four["seconds"]["per_image"], one["seconds"]["total"] / 2)
        self.assertLess(four["seconds"]["total"], 4 * one["seconds"]["total"])

    def test_every_slot_count_keeps_the_group_state_in_the_budget(self):
        """With the planner choosing the transformer's slots (exp/slots): whatever the
        count, the slots, the resident blocks and the work buffer leave room for the
        activations plus the other images' state."""
        blocks = self.inventory.dit + self.inventory.refiners
        unit = max(u.device_bytes for u in blocks)
        work = max(u.work_bytes for u in blocks) + max(u.dequant_bytes for u in blocks)
        checked = 0
        for size in (512, 1024):
            for vram in (3.5, 4.5, 5.5):
                for images in (2, 4):
                    for slots in (1, 2, 3, None):
                        try:
                            result = budget.plan(self.inventory, self.machine, size, size, vram, 6.0,
                                                 images=images, slots=slots)
                        except budget.Infeasible:
                            continue
                        layout = result["layout"]
                        if layout["available_MiB"] < 0:
                            continue
                        cap = budget.allocator_cap(vram, self.machine.context_bytes)
                        used = (self.inventory.base.device_bytes + (layout["slots"] + layout["resident_blocks"]) * unit
                                + work + budget.activation_reserve(layout["tokens"])
                                + budget.group_reserve(layout["tokens"], images))
                        with self.subTest(size=size, vram=vram, images=images, slots=slots):
                            self.assertLessEqual(used, cap)
                            self.assertEqual(result["runtime"]["slots"], layout["slots"])
                            self.assertEqual(result["runtime"]["images"], images)
                        checked += 1
        self.assertGreater(checked, 20)

    def test_a_group_launches_each_block_once_per_image(self):
        """A streamed block's slot is released after the last image's launch: with one slot
        the loader waits for every image's launch (budget.simulate's ``launch``)."""
        import dataclasses
        machine = dataclasses.replace(self.machine, launch_s=0.5)
        for images in (1, 3):
            result = budget.plan(self.inventory, machine, 512, 512, 3.5, 4.0, images=images, slots=1)
            streamed = len(self.inventory.dit) - result["layout"]["resident_blocks"]
            with self.subTest(images=images):
                self.assertGreater(streamed, 0)
                self.assertGreaterEqual(result["seconds"]["step"], streamed * images * machine.launch_s)

    def test_plan_group(self):
        chosen = budget.plan_group(self.inventory, self.machine, 512, 512, 5.5, 8.0, 8)
        self.assertGreater(chosen["group"], 1)
        self.assertEqual(sum(p["request"]["images"] for p in chosen["plans"]), 8)
        self.assertEqual(budget.group_sizes(7, 4), [4, 3])
        self.assertEqual(budget.group_sizes(8, 3), [3, 3, 2])


if __name__ == "__main__":
    unittest.main()
