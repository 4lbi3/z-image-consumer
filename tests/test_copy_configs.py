"""The configs of the converted copies after the third external re-review of 0.2.0 (P1, on
4d8fa60): a DF11, FP8 or ConvRot copy whose ``config.json`` is not the base snapshot's
config of the same component is not available, not verified, not planned, and the
runtime refuses it; Repair writes a managed copy's config again from the base, here,
without the conversion. Also with the bf16 shards gone: the base snapshot's config
belongs to the base pack. Real converters on a tiny model; CPU only."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import torch
from diffusers import ZImageTransformer2DModel
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synthetic  # noqa: E402
import test_models as base  # noqa: E402  (helpers only)
import test_models_review as fixtures  # noqa: E402  (fixtures only)

from zimage_consumer import budget, models  # noqa: E402
from zimage_consumer.models import Component, File, Registry, Source  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
S = models.SNAPSHOT


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


convert_fp8 = load_tool("convert_fp8")
convert_lossless = load_tool("convert_lossless")

TEXT_CONFIG = {"architectures": ["Qwen3ForCausalLM"], "hidden_size": 256, "num_hidden_layers": 2,
               "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 128, "intermediate_size": 512,
               "vocab_size": 64, "torch_dtype": "bfloat16"}
# Each copy: (component id or None, copy directory, the snapshot's component, a key the
# model is built from).
COPIES = (("transformer-df11", f"{S}-lossless/transformer", "transformer", "n_layers"),
          ("transformer-fp8", f"{S}-fp8/transformer", "transformer", "n_layers"),
          ("text-encoder-fp8", f"{S}-fp8/text_encoder", "text_encoder", "num_hidden_layers"),
          (None, f"{S}-lossless/text_encoder", "text_encoder", "num_hidden_layers"))

def kind_of(directory):
    return "lossless" if "-lossless/" in directory else "fp8"


def write_snapshot(snapshot):
    """A two-layer Diffusers transformer and a two-layer text encoder in three shards
    each, with the catalog's shard names; the VAE's config and one tensor."""
    transformer = snapshot / "transformer"
    transformer.mkdir(parents=True)
    torch.manual_seed(0)
    model = ZImageTransformer2DModel(dim=192, n_heads=6, n_kv_heads=6, n_layers=2, n_refiner_layers=2,
                                     cap_feat_dim=64, axes_dims=[8, 8, 16]).bfloat16()
    model.save_config(transformer)
    state = model.state_dict()
    names, weight_map = list(state), {}
    for i in range(3):
        shard = f"diffusion_pytorch_model-{i + 1:05d}-of-00003.safetensors"
        part = {name: state[name].contiguous() for name in names[i::3]}
        save_file(part, str(transformer / shard))
        weight_map.update({name: shard for name in part})
    (snapshot / models.TRANSFORMER_INDEX).write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")

    text = snapshot / "text_encoder"
    text.mkdir()
    (text / "config.json").write_text(json.dumps(TEXT_CONFIG, indent=2), encoding="utf-8")
    (text / "generation_config.json").write_text('{"do_sample": true}', encoding="utf-8")
    tensors = {"model.embed_tokens.weight": torch.randn(64, 256), "model.norm.weight": torch.ones(256),
               **{f"model.layers.{i}.mlp.down_proj.weight": torch.randn(256, 512) for i in range(2)},
               **{f"model.layers.{i}.input_layernorm.weight": torch.ones(256) for i in range(2)}}
    names, weight_map = sorted(tensors), {}
    for i in range(3):
        shard = f"model-{i + 1:05d}-of-00003.safetensors"
        part = {name: tensors[name].bfloat16().contiguous() for name in names[i::3]}
        save_file(part, str(text / shard))
        weight_map.update({name: shard for name in part})
    (text / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")

    vae = snapshot / "vae"
    vae.mkdir()
    (vae / "config.json").write_text(synthetic.inventory().vae_config, encoding="utf-8")
    save_file({"decoder.x": torch.ones(2, dtype=torch.bfloat16)}, str(vae / "diffusion_pytorch_model.safetensors"))


def convert(tool, snapshot, output, component):
    argv = ["convert", str(snapshot), str(output), "--component", component]
    if tool is convert_lossless:
        argv += ["--keep-free-gib", "0"]
    with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
        tool.main()


TEMPLATE = None


def template():
    """The snapshot and its four copies, converted once for the whole module."""
    global TEMPLATE
    if TEMPLATE is None:
        TEMPLATE = Path(tempfile.mkdtemp())
        snapshot = TEMPLATE / S
        write_snapshot(snapshot)
        for component in ("transformer", "text_encoder"):
            convert(convert_lossless, snapshot, TEMPLATE / f"{S}-lossless", component)
            convert(convert_fp8, snapshot, TEMPLATE / f"{S}-fp8", component)
    return TEMPLATE


def tearDownModule():
    if TEMPLATE is not None:
        shutil.rmtree(TEMPLATE, True)


def drop_bf16(snapshot):
    """The bf16 shards removed, the base snapshot's configs and indexes kept (an install
    with the converted copies only)."""
    for name in ("transformer", "text_encoder"):
        for shard in (snapshot / name).glob("*.safetensors"):
            shard.unlink()


class Copies(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.root = self.tmp / "models"
        shutil.copytree(template(), self.root)
        self.snapshot = self.root / S
        self.registry = Registry(self.root)

    def variants(self, directory, key):
        original = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        return (("original", original, True), ("empty", {}, False),
                (f"{key} 2 -> 1", {**original, key: 1}, False))

    def planned(self, directory, role):
        found = models.planner_weights(self.snapshot)
        return getattr(found, role).get(kind_of(directory)) is not None

    def check_copies(self):
        for id_, path, name, key in COPIES:
            directory = self.root / path
            role = "dit" if name == "transformer" else "text"
            for label, config, usable in self.variants(directory, key):
                with self.subTest(copy=path, config=label):
                    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
                    component = (budget.lossless_component if kind_of(path) == "lossless"
                                 else budget.fp8_component)(self.snapshot, directory.parent, name)
                    self.assertEqual(component is not None, usable)
                    self.assertEqual(self.planned(path, role), usable)
                    if id_ is not None:
                        self.assertEqual(self.registry.available(id_), usable)
                        result = self.registry.verify(id_)
                        self.assertEqual(result["ok"], usable, result)
                        problem = result["files"][f"{path}/config.json"]
                        self.assertEqual(problem is None, usable, problem)
            (directory / "config.json").write_text(json.dumps(self.variants(directory, key)[0][1]),
                                                   encoding="utf-8")

    def test_a_copy_config_that_differs_from_the_base_is_refused_without_the_bf16_shards(self):
        drop_bf16(self.snapshot)
        self.check_copies()

    def test_a_copy_config_that_differs_from_the_base_is_refused_beside_the_bf16_shards(self):
        self.check_copies()

    def test_a_copy_without_its_base_config_is_refused(self):
        drop_bf16(self.snapshot)
        (self.snapshot / "transformer" / "config.json").unlink()
        self.assertIsNone(budget.lossless_component(self.snapshot, self.root / f"{S}-lossless", "transformer"))
        self.assertFalse(self.registry.available("transformer-df11"))

    def test_a_copy_equal_to_a_base_config_without_the_inventorys_keys_is_refused(self):
        """Equal is not enough when the base itself lacks what the inventory reads."""
        drop_bf16(self.snapshot)
        original = json.loads((self.snapshot / "transformer" / "config.json").read_text(encoding="utf-8"))
        for key in models.TRANSFORMER_CONFIG_KEYS:
            with self.subTest(missing=key):
                broken = {k: v for k, v in original.items() if k != key}
                for directory in (self.snapshot / "transformer", self.root / f"{S}-lossless" / "transformer"):
                    (directory / "config.json").write_text(json.dumps(broken), encoding="utf-8")
                self.assertIn("lacks", models.copy_config_problem(
                    self.snapshot, self.root / f"{S}-lossless" / "transformer", "transformer"))
                self.assertIsNone(budget.lossless_component(self.snapshot, self.root / f"{S}-lossless",
                                                            "transformer"))

    def test_fp8_text_with_float_layer_count_keeps_bf16_available(self):
        from types import SimpleNamespace
        from zimage_consumer.engine import Engine

        path = self.root / f"{S}-fp8/text_encoder/config.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        config["num_hidden_layers"] = float(config["num_hidden_layers"])
        path.write_text(json.dumps(config), encoding="utf-8")
        engine = SimpleNamespace(snapshot=self.snapshot, fp8_dir=Path(f"{self.snapshot}-fp8"),
                                 lossless_dir=Path(f"{self.snapshot}-lossless"), lossless_wanted=True,
                                 convrot_dir=Path(f"{self.snapshot}-convrot"), convrot_error=None,
                                 triton_ready=lambda: False)
        Engine.refresh_weights(engine)
        self.assertIn("bf16", engine.allowed["text"])
        self.assertNotIn("fp8", engine.allowed["text"])
        self.assertFalse(self.registry.verify("text-encoder-fp8")["ok"])

    def test_the_engine_does_not_offer_it(self):
        from types import SimpleNamespace
        from zimage_consumer.engine import Engine
        drop_bf16(self.snapshot)
        config = self.root / f"{S}-lossless/transformer/config.json"
        data = json.loads(config.read_text(encoding="utf-8"))
        config.write_text(json.dumps({**data, "n_layers": 1}), encoding="utf-8")
        stub = SimpleNamespace(snapshot=self.snapshot, fp8_dir=Path(f"{self.snapshot}-fp8"),
                               lossless_dir=Path(f"{self.snapshot}-lossless"), lossless_wanted=True,
                               convrot_dir=Path(f"{self.snapshot}-convrot"), convrot_error=None,
                               triton_ready=lambda: False)
        Engine.refresh_weights(stub)
        self.assertNotIn("lossless", stub.allowed["dit"])
        self.assertEqual(stub.allowed["dit"], {"fp8"})  # the FP8 copy, whose config is right

    def test_the_runtime_refuses_it_before_cuda(self):
        from zimage_consumer import runtime
        for path, name in ((f"{S}-lossless/transformer", "transformer"), (f"{S}-fp8/text_encoder", "text_encoder")):
            with self.subTest(path):
                directory = self.root / path
                config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
                key = "n_layers" if name == "transformer" else "num_hidden_layers"
                (directory / "config.json").write_text(json.dumps({**config, key: 1}), encoding="utf-8")
                with mock.patch.object(torch.cuda, "init", side_effect=AssertionError("reached CUDA")), \
                        self.assertRaises(ValueError) as raised:
                    runtime.ConsumerRuntime(self.snapshot, **{f"{name}_dir": directory})
                self.assertIn("config", str(raised.exception))


class Repair(fixtures.Isolated):
    """Repair of a managed copy whose config is wrong or missing: written again from the
    base snapshot, here, without its conversion (whose bf16 source may be gone) and with
    no download."""

    def setUp(self):
        super().setUp()
        shutil.copytree(template(), self.root)
        self.snapshot = self.root / S
        drop_bf16(self.snapshot)
        base_files = tuple(File(p.relative_to(self.root).as_posix(), p.stat().st_size, base.sha256(p.read_bytes()),
                                remote=p.relative_to(self.snapshot).as_posix())
                           for p in sorted(self.snapshot.rglob("*")) if p.is_file() and "index" not in p.name)
        base_comp = Component("base", "Base", "base", "base", None, S, base_files,
                              (Source("hub", fixtures.REPO, fixtures.REVISION),), 10**4)
        self.use(base_comp, *(models.component(i) for i in
                              ("transformer-bf16", "transformer-df11", "text-encoder-bf16", "text-encoder-fp8",
                               "transformer-fp8")))
        self.serve({})
        self.registry = self.manager.registry
        self.assertTrue(self.registry.available("base"))
        for id_ in ("transformer-df11", "text-encoder-fp8"):  # as the manager records a conversion
            comp = models.component(id_)
            files = {f.path: {"size": self.registry.path(f).stat().st_size,
                              "sha256": models.file_sha256(self.registry.path(f))} for f in comp.files}
            self.registry.record(id_, installed=models._now(), files=files)

    def repair(self, id_):
        self.hub.ranges.clear()
        with mock.patch.object(self.manager, "_run", side_effect=AssertionError("the conversion ran")):
            task = self.finish(self.manager.install(id_))
        self.assertEqual(task.status, "done", task.error)
        self.assertEqual(self.hub.ranges, [])
        return task

    def test_a_changed_config_is_written_again_from_the_base(self):
        for id_, name, key in (("transformer-df11", "transformer", "n_layers"),
                               ("text-encoder-fp8", "text_encoder", "num_hidden_layers")):
            with self.subTest(id_):
                comp = models.component(id_)
                config = self.registry.path(comp.directory) / "config.json"
                before = config.read_bytes()
                config.write_text(json.dumps({**json.loads(before), key: 1}), encoding="utf-8")
                self.assertFalse(self.registry.available(id_))
                self.assertEqual(self.registry.state(id_)["state"], "partial")
                # Priced as the config alone, and with no bf16 source to convert from.
                self.assertEqual(self.registry.resolve([id_]), [id_])
                self.assertEqual(self.registry.plan_bytes([id_])[2],
                                 (self.snapshot / name / "config.json").stat().st_size)
                self.repair(id_)
                self.assertEqual(json.loads(config.read_bytes()), json.loads(
                    (self.snapshot / name / "config.json").read_bytes()))
                self.assertTrue(self.registry.available(id_))
                self.assertEqual(self.finish(self.manager.verify(id_)).status, "done")

    def test_a_config_found_by_verify_and_moved_aside_is_written_again(self):
        comp = models.component("transformer-df11")
        config = self.registry.path(comp.directory) / "config.json"
        before = config.read_bytes()
        # The same JSON in other bytes: available, but not the bytes the manager recorded.
        config.write_text(json.dumps(json.loads(before)), encoding="utf-8")
        self.assertTrue(self.registry.available(comp.id))
        task = self.finish(self.manager.verify(comp.id))
        self.assertEqual(task.status, "failed")
        self.assertIn("config.json", task.error)
        self.assertFalse(self.registry.available(comp.id))
        self.repair(comp.id)
        self.assertEqual(config.read_bytes(), before)
        self.assertTrue(self.registry.available(comp.id))
        self.assertEqual(self.finish(self.manager.verify(comp.id)).status, "done")

    def test_a_missing_config_is_written_again(self):
        comp = models.component("transformer-df11")
        (self.registry.path(comp.directory) / "config.json").unlink()
        self.assertFalse(self.registry.available(comp.id))
        self.repair(comp.id)
        self.assertTrue(self.registry.available(comp.id))

    def test_the_exact_pack_repairs_the_copy_rather_than_download_the_original(self):
        comp = models.component("transformer-df11")
        (self.registry.path(comp.directory) / "config.json").write_text("{}", encoding="utf-8")
        packs = {"exact": {"title": "Exact", "dit": ("transformer-df11", "transformer-bf16"),
                           "text": ("text-encoder-fp8",)}}
        with mock.patch.object(models, "PACKS", packs):
            self.assertEqual(self.registry.pack_plan("exact"), ["transformer-df11"])

    def test_a_damaged_shard_still_needs_the_conversion(self):
        comp = models.component("transformer-df11")
        directory = self.registry.path(comp.directory)
        (directory / "config.json").write_text("{}", encoding="utf-8")
        shard = directory / "diffusion_pytorch_model-00001-of-00003.safetensors"
        data = bytearray(shard.read_bytes())
        data[-1] ^= 1
        shard.write_bytes(bytes(data))
        # The repair hashes the shards before it writes: a changed one needs the original.
        with mock.patch.object(self.manager, "_run", side_effect=AssertionError("the conversion ran")):
            try:
                task = self.finish(self.manager.install(comp.id))
                status, error = task.status, task.error or ""
            except Exception as refused:  # needs transformer-bf16 first
                status, error = "refused", str(refused)
        self.assertNotEqual(status, "done")
        self.assertIn("transformer-bf16", error)


class ConvRotConfig(fixtures.ConvRotFixture):
    """ConvRot's config, the same decision: one that differs from the snapshot's is not
    available or planned even when no digest was recorded for it (an import made before
    the manager recorded them), and Verify finds it."""

    def test_a_changed_layer_count_is_refused_without_a_record(self):
        self.assertEqual(self.finish(self.manager.install(self.comp.id)).status, "done")
        registry = Registry(self.root)
        key = self.config.relative_to(self.root).as_posix()
        registry.update(lambda data: data[self.comp.id]["files"].pop(key))
        config = json.loads(self.config.read_text(encoding="utf-8"))
        self.config.write_text(json.dumps({**config, "n_layers": 0}), encoding="utf-8")
        self.assertFalse(registry.available(self.comp.id))
        self.assertIsNone(self.engine().convrot)
        self.assertNotIn("convrot", models.planner_weights(self.root / S).dit)
        result = registry.verify(self.comp.id)
        self.assertFalse(result["ok"])
        self.assertIn("differs", result["files"][key])


if __name__ == "__main__":
    unittest.main()
