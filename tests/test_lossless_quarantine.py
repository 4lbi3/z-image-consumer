"""External review 0.2.0, item 5: a bf16 shard in quarantine (a failed Verify moved it to
``.zic-staging/transformer-bf16/damaged/``) does not take the healthy compressed copy
(DF11) away. Its completeness comes from its own conversion record; the bf16 original is
compared only when it is complete and not recorded as damaged."""

import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import torch
from safetensors.torch import save_file

from zimage_consumer import budget, models

import synthetic

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("convert_lossless", ROOT / "tools" / "convert_lossless.py")
convert_lossless = importlib.util.module_from_spec(spec)
spec.loader.exec_module(convert_lossless)


def write_component(directory, shards, config):
    """A diffusers-style bf16 component: ``shards`` is a list of {name: tensor}; ``config``
    its config.json, which a copy's must match (models.copy_config_problem)."""
    directory.mkdir(parents=True, exist_ok=True)
    weight_map = {}
    for i, tensors in enumerate(shards, 1):
        name = f"diffusion_pytorch_model-{i:05d}-of-{len(shards):05d}.safetensors"
        save_file(tensors, str(directory / name))
        weight_map.update({tensor: name for tensor in tensors})
    (directory / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8")
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")


class QuarantinedOriginal(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.models = self.tmp / "models"
        self.snapshot = self.models / models.SNAPSHOT
        torch.manual_seed(0)
        first = {"layers.0.q": (torch.randn(320, 256) * 0.02).to(torch.bfloat16),
                 "layers.0.norm": torch.randn(320).to(torch.bfloat16)}
        second = {"layers.1.q": (torch.randn(320, 256) * 0.02).to(torch.bfloat16),
                  "x_embedder.weight": (torch.randn(256, 256) * 0.02).to(torch.bfloat16)}
        write_component(self.snapshot / "transformer", [first, second], {"n_layers": 2, "n_refiner_layers": 0})
        write_component(self.snapshot / "text_encoder", [{"model.embed.weight": torch.zeros(4, 4,
                                                                                         dtype=torch.bfloat16)}],
                        {"num_hidden_layers": 1})
        argv = ["convert_lossless.py", str(self.snapshot), "--component", "transformer", "--keep-free-gib", "0"]
        with mock.patch("sys.argv", argv), mock.patch("builtins.print"):
            convert_lossless.main()
        self.copy = Path(str(self.snapshot) + "-lossless")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def quarantine(self, record=True):
        """What a failed Verify does to the second shard of the bf16 transformer."""
        shard = self.snapshot / "transformer" / "diffusion_pytorch_model-00002-of-00002.safetensors"
        target = self.models / models.STAGING / "transformer-bf16" / "damaged"
        target.mkdir(parents=True)
        shutil.move(str(shard), str(target / shard.name))
        if record:
            models.Registry(self.models).record("transformer-bf16", damaged=[
                f"{models.SNAPSHOT}/transformer/{shard.name}"])

    def lossless(self):
        return budget.lossless_component(self.snapshot, self.copy, "transformer")

    def test_df11_stays_with_a_quarantined_shard(self):
        self.assertEqual(self.lossless(), self.copy / "transformer")
        self.quarantine()
        self.assertEqual(self.lossless(), self.copy / "transformer")
        found = models.planner_weights(self.snapshot)
        self.assertNotIn("bf16", found.dit)
        self.assertEqual(found.dit.get("lossless"), self.copy / "transformer")

    def test_df11_stays_with_a_missing_shard_not_recorded(self):
        self.quarantine(record=False)
        self.assertEqual(self.lossless(), self.copy / "transformer")

    def test_the_exact_mode_plans_df11_while_a_shard_is_quarantined(self):
        self.quarantine()
        allowed = models.planner_weights(self.snapshot).allowed()
        result = budget.plan(synthetic.inventory(), synthetic.laptop(), 1024, 1024, 5.5, 12.0, mode="exact",
                             lossless=synthetic.lossless(), allowed=allowed)
        self.assertEqual(result["profile"]["dit"], "lossless")
        self.assertTrue(result["exact"])

    def test_its_own_record_still_judges_the_copy(self):
        self.quarantine()
        # A tensor missing from the copy, with the original unusable: the record catches it.
        from safetensors.torch import load_file
        shard = next((self.copy / "transformer").glob("*00002-of-00002.safetensors"))
        tensors = load_file(str(shard))
        del tensors["x_embedder.weight"]
        save_file(tensors, str(shard))
        index = next((self.copy / "transformer").glob("*.index.json"))
        data = json.loads(index.read_text())
        del data["weight_map"]["x_embedder.weight"]
        index.write_text(json.dumps(data))
        self.assertIsNone(self.lossless())

    def test_a_complete_original_is_still_compared(self):
        marker = self.copy / "transformer" / convert_lossless.MARKER
        record = json.loads(marker.read_text())
        # The original gained a tensor the copy lacks: the copy is not of this original.
        write_component(self.snapshot / "transformer", [{"layers.9.extra": torch.zeros(2, dtype=torch.bfloat16)}],
                        {"n_layers": 2, "n_refiner_layers": 0})
        self.assertIsNone(self.lossless())
        marker.write_text(json.dumps(record))


if __name__ == "__main__":
    unittest.main()
