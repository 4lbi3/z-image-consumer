"""The performance mode's ConvRot profile through the engine, on a real GPU. Skipped without
CUDA, Triton, or a snapshot whose ConvRot weights are installed beside it
(``SNAPSHOT-convrot``) and a machine profile: set ``ZIC_SNAPSHOT`` and ``ZIC_PROFILE``
(by default ``models/Z-Image-Turbo`` and ``profile.json`` of the checkout).

What it checks, at 512² and 5.5 / 8 GiB (two images with the same request):
- the planner chooses ConvRot, and the first image compiles what the plan said;
- the second image compiles nothing and the plan prices no compile;
- the device peak stays within the budget, the process RAM within its budget;
- the GPU memory allocated after each image is back to zero;
- the measured time is within 25% of the plan once warm.
The full matrix, with its evidence, is ``tools/release_perf_check.py``."""

import os
from pathlib import Path
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = Path(os.environ.get("ZIC_SNAPSHOT", ROOT / "models" / "Z-Image-Turbo"))
PROFILE = Path(os.environ.get("ZIC_PROFILE", ROOT / "profile.json"))


def ready():
    try:
        import torch
        if not torch.cuda.is_available():
            return "no CUDA"
        import triton  # noqa: F401
    except ImportError:
        return "no Triton"
    from zimage_consumer import models
    if models.int8_component(Path(str(SNAPSHOT) + "-convrot") / "transformer", rotate=256, snapshot=SNAPSHOT) is None:
        return f"no ConvRot weights beside {SNAPSHOT}"
    if not PROFILE.is_file():
        return f"no machine profile at {PROFILE}"
    return None


REASON = ready()


@unittest.skipIf(REASON, REASON or "")
class ConvRotOnTheGPU(unittest.TestCase):
    def test_two_images_compile_once_and_stay_within_the_budget(self):
        import torch
        from torch._dynamo.utils import counters
        from zimage_consumer.engine import Engine, Request
        engine = Engine(SNAPSHOT, PROFILE)
        if "convrot" not in engine.allowed["dit"]:
            self.skipTest("Triton is not checked in the models directory's record")
        from zimage_consumer import budget, precompile
        if budget.COMPILED_GRAPH not in precompile.cached_graphs(engine.compile_dir):
            # Without the install-time compile (or with a record of 0.2.0's per-token graphs)
            # the planner rightly prices a cold compile, and FP8 may win a small image.
            why = precompile.state_reason(engine.compile_dir)[1]
            self.skipTest(f"ConvRot's graph is not compiled here ({why}): run `python -m zimage_consumer models compile`")
        request = Request("a red fox in fresh snow", 512, 512, 42, 5.5, 8.0, "performance")
        for image in range(2):
            before = counters["stats"]["unique_graphs"]
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            result = engine.generate(request)
            seconds = time.monotonic() - started
            compiled = counters["stats"]["unique_graphs"] - before
            plan = result.plan
            self.assertEqual(plan["profile"]["dit"], "convrot")
            if image == 0:
                self.assertEqual(compiled, len(plan["compile"]))
            else:
                self.assertEqual((compiled, plan["compile"]), (0, []))
                self.assertNotIn("compile", plan["seconds"])
                self.assertLess(abs(seconds - plan["seconds"]["total"]) / seconds, 0.25)
            peak = torch.cuda.max_memory_reserved() + engine.machine.context_bytes
            self.assertLessEqual(peak, request.vram_gib * 2**30)
            self.assertLessEqual(result.memory["process_rss_GiB"], request.ram_gib)
            self.assertLess(torch.cuda.memory_allocated(), 16 * 2**20)


if __name__ == "__main__":
    unittest.main()
