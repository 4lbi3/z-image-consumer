"""External review 0.2.0, item 9: ``python -m zimage_consumer.budget`` with only the
performance pack installed (ConvRot's transformer, the bf16 text encoder, no bf16
transformer) plans from the installed weights, as the engine does, in a single plan and
in ``--table``. The weights' sizes come from ``tests/data`` (synthetic.py); the snapshot
on disk has the base files' layout: the transformer's config.json, no shard."""

import dataclasses
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from zimage_consumer import budget, models

import synthetic


def without_weights(inventory):
    """What ``Inventory.from_snapshot`` reads from a transformer directory that has its
    config.json and no shard: blocks of zero bytes."""
    def empty(item):
        return dataclasses.replace(item, host_bytes=0, device_bytes=0, slot_bytes=0, decode_bytes=0)
    return budget.Inventory(inventory.text, [empty(i) for i in inventory.dit], [empty(i) for i in inventory.refiners],
                            empty(inventory.base), inventory.vae, inventory.vae_config)


class PerformancePackAlone(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.snapshot = self.tmp / "models" / models.SNAPSHOT
        self.convrot = Path(str(self.snapshot) + "-convrot") / "transformer"
        (self.snapshot / "transformer").mkdir(parents=True)
        (self.snapshot / "transformer" / "config.json").write_text("{}", encoding="utf-8")
        self.convrot.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.tmp, True)
        installed = models.Weights(dit={"convrot": self.convrot}, text={"bf16": self.snapshot / "text_encoder"})

        def from_snapshot(snapshot, transformer_dir=None, text_encoder_dir=None):
            if transformer_dir is not None and Path(transformer_dir) == self.convrot:
                return synthetic.convrot()
            if transformer_dir is None or Path(transformer_dir) == self.snapshot / "transformer":
                return without_weights(synthetic.inventory())
            raise OSError(f"no weights in {transformer_dir}")

        for patch in (mock.patch.object(budget.Inventory, "from_snapshot", side_effect=from_snapshot),
                      mock.patch.object(models, "planner_weights", return_value=installed),
                      # The weights are synthetic: --convrot-dir's check on files is
                      # tests/test_convrot_staging.py's (third re-review of 0.2.0).
                      mock.patch.object(models, "convrot_component", side_effect=lambda snapshot, d: Path(d)),
                      mock.patch.object(budget, "fp8_inventory", return_value=None),
                      mock.patch.object(budget, "lossless_inventory", return_value=None),
                      mock.patch.object(budget.Machine, "load", return_value=synthetic.laptop())):
            patch.start()
            self.addCleanup(patch.stop)

    def run_cli(self, *extra):
        out = io.StringIO()
        with mock.patch("sys.stdout", out):
            budget.main(["--snapshot", str(self.snapshot), "--machine", "m.json", "--mode", "performance",
                         "--convrot-dir", str(self.convrot), *extra])
        return out.getvalue()

    def test_a_plan(self):
        result = json.loads(self.run_cli("--json"))
        self.assertEqual(result["profile"]["dit"], "convrot")

    def test_the_table(self):
        lines = self.run_cli("--table").splitlines()
        cells = " ".join(lines[2:])
        self.assertIn("r", cells)  # ConvRot planned somewhere in the grid
        self.assertNotIn("d", cells.replace("-", ""))  # no FP8: not installed


if __name__ == "__main__":
    unittest.main()
