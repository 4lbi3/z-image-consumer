"""The step cache (docs/step-cache.md, performance mode only): without a schedule
nothing changes; on a skipped step the stack's blocks do not run and its output is
its input plus the residual of the last full step; the loader does not fetch the
blocks of a skipped stack. CPU only."""

import unittest

import torch
from diffusers import ZImageTransformer2DModel

from zimage_consumer.runtime import (ConsumerRuntime, StepCache, StepCachedBlock, apply_residual,
                                     install_step_cache, stack_residual)


def tiny_model():
    torch.manual_seed(0)
    model = ZImageTransformer2DModel(in_channels=4, dim=64, n_layers=3, n_refiner_layers=2, n_heads=2,
                                     n_kv_heads=2, cap_feat_dim=32, axes_dims=[8, 12, 12], axes_lens=[64, 32, 32])
    # Zero-initialized parameters (pad tokens, modulation) would hide a wrong residual.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.05)
    return model.eval()


def inputs(step):
    generator = torch.Generator().manual_seed(100 + step)
    x = [torch.randn(4, 1, 8, 8, generator=generator)]
    captions = [torch.randn(10, 32, generator=torch.Generator().manual_seed(7))]  # the same at every step
    t = torch.tensor([1.0 - step / 8])
    return x, t, captions


def run(model, steps=4, cache=None):
    outputs = []
    with torch.no_grad():
        for step in range(steps):
            if cache is not None:
                cache.step = step + 1
            x, t, captions = inputs(step)
            outputs.append(model(x, t, captions, return_dict=False)[0][0])
    return outputs


def bitwise_equal(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.view(torch.int32), b.view(torch.int32))


class Counter(torch.nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale, self.calls = scale, 0

    def forward(self, x, *args):
        self.calls += 1
        return torch.tanh(x * self.scale) + x


class ResidualLogic(unittest.TestCase):
    def setUp(self):
        self.cache = StepCache([2, 4])
        self.blocks = [Counter(0.5 + 0.25 * i) for i in range(3)]
        self.stack = [StepCachedBlock(b, lambda: self.cache, "layers", i == 0, i == 2) for i, b in enumerate(self.blocks)]

    def through(self, x, step):
        self.cache.step = step
        for block in self.stack:
            x = block(x)
        return x

    def test_a_skipped_step_adds_the_residual_of_the_last_full_step_without_running_a_block(self):
        x1 = torch.randn(5, 7, dtype=torch.bfloat16)
        out1 = self.through(x1, 1)
        reference = x1
        for block in self.blocks:
            reference = torch.tanh(reference * block.scale) + reference
        self.assertTrue(torch.equal(out1, reference))  # a full step is the blocks themselves
        residual = out1.float() - x1.float()
        self.assertTrue(torch.equal(self.cache.residuals["layers"], residual))
        x2 = torch.randn(5, 7, dtype=torch.bfloat16)
        out2 = self.through(x2, 2)
        self.assertEqual([b.calls for b in self.blocks], [1, 1, 1])  # nothing ran at step 2
        self.assertTrue(torch.equal(out2, (x2.float() + residual).to(torch.bfloat16)))
        self.assertEqual(out2.dtype, torch.bfloat16)
        # Step 3 runs and replaces the residual; step 4 reuses that one, not step 1's.
        x3 = torch.randn(5, 7, dtype=torch.bfloat16)
        out3 = self.through(x3, 3)
        x4 = torch.randn(5, 7, dtype=torch.bfloat16)
        out4 = self.through(x4, 4)
        self.assertEqual([b.calls for b in self.blocks], [2, 2, 2])
        self.assertTrue(torch.equal(out4, apply_residual(x4, stack_residual(out3, x3))))
        self.assertEqual(self.cache.skipped, 2)

    def test_the_first_step_cannot_be_skipped_and_a_skip_needs_a_full_step_before_it(self):
        with self.assertRaises(ValueError):
            StepCache([1, 3])
        with self.assertRaises(RuntimeError):
            self.through(torch.randn(3), 2)

    def test_the_noise_refiners_are_skipped_only_when_asked(self):
        self.assertTrue(StepCache([3]).skips("layers", 3))
        self.assertFalse(StepCache([3]).skips("noise_refiner", 3))
        self.assertTrue(StepCache([3], noise_refiners=True).skips("noise_refiner", 3))
        self.assertFalse(StepCache([3], noise_refiners=True).skips("layers", 2))


    def test_a_residual_lives_only_from_the_full_step_before_a_skip_to_that_skip(self):
        # M1: the residual of a step is kept only when the next step skips, and freed
        # once the last skip that needs it has used it; nothing else is kept.
        cache = StepCache([7])
        blocks = [Counter(0.5 + 0.25 * i) for i in range(3)]
        layers = [StepCachedBlock(b, lambda: cache, "layers", i == 0, i == 2) for i, b in enumerate(blocks)]
        refiners = [StepCachedBlock(Counter(0.3), lambda: cache, "noise_refiner", i == 0, i == 1) for i in range(2)]
        held = []
        for step in range(1, 9):
            cache.step = step
            x = torch.randn(5, 7, dtype=torch.bfloat16)
            for block in refiners + layers:
                x = block(x)
            held.append(sorted(cache.residuals))
            self.assertEqual(cache.inputs, {})
        self.assertEqual(held, [[], [], [], [], [], ["layers"], [], []])
        self.assertEqual([b.calls for b in blocks], [7, 7, 7])
        # Two skips in a row share the residual and free it after the second.
        cache = StepCache([3, 4])
        layers = [StepCachedBlock(Counter(0.5), lambda: cache, "layers", i == 0, i == 1) for i in range(2)]
        held = []
        for step in range(1, 6):
            cache.step = step
            x = torch.randn(5, 7, dtype=torch.bfloat16)
            for block in layers:
                x = block(x)
            held.append(sorted(cache.residuals))
        self.assertEqual(held, [[], ["layers"], ["layers"], [], []])


class Transformer(unittest.TestCase):
    def test_without_a_schedule_the_transformer_gives_the_same_bits(self):
        model = tiny_model()
        plain = run(model)
        cache = None
        install_step_cache(model, lambda: cache)
        self.assertTrue(all(isinstance(b, StepCachedBlock) for b in list(model.layers) + list(model.noise_refiner)))
        for output, expected in zip(run(model), plain):  # no cache
            self.assertTrue(bitwise_equal(output, expected))
        cache = StepCache([])  # an empty schedule
        for output, expected in zip(run(model, cache=cache), plain):
            self.assertTrue(bitwise_equal(output, expected))

    def test_a_skipped_step_runs_the_final_layer_on_its_input_plus_the_residual(self):
        model = tiny_model()
        plain = run(model)
        cache = StepCache([2, 3])
        install_step_cache(model, lambda: cache)
        seen = {"first": [], "final": []}
        model.layers[0].register_forward_pre_hook(lambda m, a: seen["first"].append(a[0].clone()))
        model.all_final_layer["2-1"].register_forward_pre_hook(lambda m, a: seen["final"].append(a[0].clone()))
        calls = []
        for block in list(model.layers) + list(model.noise_refiner):
            block.block.register_forward_pre_hook(lambda m, a, block=block: calls.append(block.stack))
        outputs = run(model, cache=cache)
        self.assertTrue(bitwise_equal(outputs[0], plain[0]))  # step 1 runs in full
        residual = seen["final"][0].float() - seen["first"][0].float()
        for step in (1, 2):  # 0-based: steps 2 and 3 reuse step 1's residual
            expected = (seen["first"][step].float() + residual).to(seen["first"][step].dtype)
            self.assertTrue(torch.equal(seen["final"][step], expected))
        self.assertFalse(torch.equal(outputs[1], plain[1]))
        # Steps 1 and 4 run 2 noise refiners and 3 layers; steps 2 and 3 only the noise refiners.
        self.assertEqual(calls.count("layers"), 2 * 3)
        self.assertEqual(calls.count("noise_refiner"), 4 * 2)
        # Step 4 runs in full: its own inputs give the plain model's output for them.
        self.assertTrue(bitwise_equal(outputs[3], plain[3]))

    def test_skipping_the_noise_refiners_too(self):
        model = tiny_model()
        cache = StepCache([2], noise_refiners=True)
        install_step_cache(model, lambda: cache)
        calls = []
        for block in list(model.layers) + list(model.noise_refiner):
            block.block.register_forward_pre_hook(lambda m, a, block=block: calls.append(block.stack))
        run(model, steps=2, cache=cache)
        self.assertEqual(calls.count("noise_refiner"), 2)
        self.assertEqual(calls.count("layers"), 3)
        self.assertEqual(cache.skipped, 2)  # both stacks at step 2


class Unit:
    def __init__(self, name):
        self.name = name


class FakeStream:
    def __init__(self):
        self.extended = []

    def extend(self, units):
        self.extended.append([u.name for u in units])


class Prefetch(unittest.TestCase):
    """What the transformer's pre-hook queues for the loader thread, step after step."""

    def runtime(self, step_cache=None):
        runtime = ConsumerRuntime.__new__(ConsumerRuntime)
        runtime.refiners = []
        runtime.step_cache = step_cache
        streamed = [Unit("dit.noise_refiner.1")] + [Unit(f"dit.layers.{i}") for i in (0, 2, 3)]
        runtime.dit = {"stream": FakeStream(), "streamed": streamed, "step": 0, "calls": 0, "participants": 1}
        for _ in range(7):  # the calls of steps 2 to 8; step 1 is queued by _begin_transformer
            runtime._transformer_pre_hook(None, (None, None, None))
        return runtime.dit["stream"].extended

    def test_without_a_step_cache_every_step_fetches_every_streamed_block(self):
        everything = ["dit.noise_refiner.1", "dit.layers.0", "dit.layers.2", "dit.layers.3"]
        self.assertEqual(self.runtime(), [everything] * 7)

    def test_a_skipped_step_fetches_only_the_blocks_it_runs(self):
        everything = ["dit.noise_refiner.1", "dit.layers.0", "dit.layers.2", "dit.layers.3"]
        extended = self.runtime(StepCache([4, 6]))
        # Call k (steps 2..8) prefetches step k + 1 (steps 3..9).
        self.assertEqual(extended, [everything, ["dit.noise_refiner.1"], everything, ["dit.noise_refiner.1"],
                                    everything, everything, everything])
        extended = self.runtime(StepCache([4], noise_refiners=True))
        self.assertEqual(extended[1], [])


if __name__ == "__main__":
    unittest.main()
