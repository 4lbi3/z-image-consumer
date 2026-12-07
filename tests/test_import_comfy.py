"""tools/import_comfy_int8.py: Comfy-Org's ConvRot layout into ours (docs/convrot.md, step 5)."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch
from safetensors import safe_open
from safetensors.torch import save_file

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from zimage_consumer.compiled import rotate_groups  # noqa: E402

DIM, HIDDEN, ADA = 256, 512, 256


def quant(config=None):
    text = json.dumps(config or {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256})
    return torch.tensor(list(text.encode("utf-8")), dtype=torch.uint8)


def originals(seed=0):
    g = torch.Generator().manual_seed(seed)

    def w(*shape):
        return (torch.randn(*shape, generator=g) * 0.05).to(torch.bfloat16)

    return {"layers.0.attention.to_q.weight": w(DIM, DIM), "layers.0.attention.to_k.weight": w(DIM, DIM),
            "layers.0.attention.to_v.weight": w(DIM, DIM), "layers.0.attention.to_out.0.weight": w(DIM, DIM),
            "layers.0.feed_forward.w1.weight": w(HIDDEN, DIM), "layers.0.feed_forward.w3.weight": w(HIDDEN, DIM),
            "layers.0.feed_forward.w2.weight": w(DIM, HIDDEN), "layers.0.adaLN_modulation.0.weight": w(4 * DIM, ADA),
            "layers.0.adaLN_modulation.0.bias": w(4 * DIM), "layers.0.attention.norm_q.weight": w(32),
            "layers.0.attention.norm_k.weight": w(32), "layers.0.attention_norm1.weight": w(DIM),
            "all_final_layer.2-1.linear.weight": w(64, DIM), "all_x_embedder.2-1.weight": w(DIM, 64),
            "cap_pad_token": w(1, DIM)}


def comfy_quantized(w):
    """Comfy's int8 and (N, 1) scale: ours, with each scale nudged down 3% (clipped)."""
    r = rotate_groups(w.float(), 256)
    amax = r.abs().amax(1, keepdim=True)
    scale = amax / 127 * 0.97
    q = (r / scale).round().clamp(-127, 127).to(torch.int8)
    return q, scale


def comfy_file(orig, path, bad_quant=False):
    out = {}
    q, s = zip(*(comfy_quantized(orig[f"layers.0.attention.to_{p}.weight"]) for p in "qkv"))
    out["layers.0.attention.qkv.weight"], out["layers.0.attention.qkv.weight_scale"] = torch.cat(q), torch.cat(s)
    out["layers.0.attention.qkv.comfy_quant"] = quant({"format": "int8_tensorwise"} if bad_quant else None)
    for ours, theirs in (("attention.to_out.0", "attention.out"), ("feed_forward.w1", "feed_forward.w1"),
                         ("feed_forward.w3", "feed_forward.w3"), ("feed_forward.w2", "feed_forward.w2"),
                         ("adaLN_modulation.0", "adaLN_modulation.0")):
        q, s = comfy_quantized(orig[f"layers.0.{ours}.weight"])
        out[f"layers.0.{theirs}.weight"], out[f"layers.0.{theirs}.weight_scale"] = q, s
        out[f"layers.0.{theirs}.comfy_quant"] = quant()
    for ours, theirs in (("layers.0.adaLN_modulation.0.bias", "layers.0.adaLN_modulation.0.bias"),
                         ("layers.0.attention.norm_q.weight", "layers.0.attention.q_norm.weight"),
                         ("layers.0.attention.norm_k.weight", "layers.0.attention.k_norm.weight"),
                         ("layers.0.attention_norm1.weight", "layers.0.attention_norm1.weight"),
                         ("all_final_layer.2-1.linear.weight", "final_layer.linear.weight"),
                         ("all_x_embedder.2-1.weight", "x_embedder.weight"), ("cap_pad_token", "cap_pad_token")):
        out[theirs] = orig[ours].float()
    save_file(out, str(path))
    return out


def snapshot(directory, orig):
    transformer = directory / "transformer"
    transformer.mkdir(parents=True)
    (transformer / "config.json").write_text('{"dim": 256}', encoding="utf-8")
    weight_map = {name: ("a.safetensors" if name.startswith("layers.") else "b.safetensors") for name in orig}
    (transformer / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8")


def run(*args):
    return subprocess.run([sys.executable, str(REPO / "tools" / "import_comfy_int8.py"), *map(str, args)],
                          capture_output=True, text=True)


def load(directory):
    tensors = {}
    for f in sorted(Path(directory).glob("*.safetensors")):
        with safe_open(str(f), "pt") as h:
            tensors.update({k: (h.get_tensor(k), f.name) for k in h.keys()})
    return tensors


class ImportComfyTest(unittest.TestCase):
    def test_layout_and_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            orig = originals()
            comfy = comfy_file(orig, tmp / "comfy.safetensors")
            snapshot(tmp / "snap", orig)
            result = run(tmp / "comfy.safetensors", tmp / "snap", tmp / "out")
            self.assertEqual(result.returncode, 0, result.stderr)
            target = tmp / "out" / "transformer"
            got = load(target)
            marker = json.loads((target / "CONVERSION_INT8.json").read_text(encoding="utf-8"))
            self.assertEqual(marker["policy"], {"rotate": 256})
            self.assertEqual(marker["summary"]["quantized"], 7)
            self.assertEqual(marker["summary"]["plain_not_bf16"], [])
            self.assertTrue((target / "config.json").exists())
            expected = set(orig) | {f"layers.0.{n}.weight_scale" for n in (
                "attention.to_q", "attention.to_k", "attention.to_v", "attention.to_out.0",
                "feed_forward.w1", "feed_forward.w3", "feed_forward.w2")}
            self.assertEqual(set(got), expected)
            self.assertEqual(set(marker["tensors"]), expected)
            # q, k and v: the rows of qkv, scales one per row.
            for i, p in enumerate("qkv"):
                q, shard = got[f"layers.0.attention.to_{p}.weight"]
                self.assertEqual(shard, "a.safetensors")
                self.assertTrue(torch.equal(q, comfy["layers.0.attention.qkv.weight"][i * DIM:(i + 1) * DIM]))
                s, _ = got[f"layers.0.attention.to_{p}.weight_scale"]
                self.assertEqual(s.shape, (DIM,))
                self.assertTrue(torch.equal(s, comfy["layers.0.attention.qkv.weight_scale"][i * DIM:(i + 1) * DIM, 0]))
            self.assertTrue(torch.equal(got["layers.0.attention.to_out.0.weight"][0],
                                        comfy["layers.0.attention.out.weight"]))
            # The rest: the original bf16, bit for bit, in the snapshot's shards.
            for name in ("layers.0.attention.norm_q.weight", "all_final_layer.2-1.linear.weight", "cap_pad_token",
                         "layers.0.adaLN_modulation.0.bias"):
                tensor, shard = got[name]
                self.assertEqual(tensor.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(tensor, orig[name]), name)
            self.assertEqual(got["cap_pad_token"][1], "b.safetensors")
            # adaLN: dequantized and rotated back, bf16, within the int8 error of the original.
            ada, _ = got["layers.0.adaLN_modulation.0.weight"]
            self.assertEqual(ada.dtype, torch.bfloat16)
            w = orig["layers.0.adaLN_modulation.0.weight"].double()
            self.assertLess(((ada.double() - w).norm() / w.norm()).item(), 0.02)
            # And the int8 product with a rotated input is the original product.
            x = torch.randn(5, DIM, dtype=torch.float64)
            q, s = got["layers.0.feed_forward.w1.weight"][0], got["layers.0.feed_forward.w1.weight_scale"][0]
            y = rotate_groups(x, 256) @ (q.double() * s.double().view(-1, 1)).T
            ref = x @ orig["layers.0.feed_forward.w1.weight"].double().T
            self.assertLess(((y - ref).norm() / ref.norm()).item(), 0.02)

    def test_refuses_other_quantization(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            orig = originals()
            comfy_file(orig, tmp / "comfy.safetensors", bad_quant=True)
            snapshot(tmp / "snap", orig)
            result = run(tmp / "comfy.safetensors", tmp / "snap", tmp / "out")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("convrot", result.stderr)
            self.assertFalse((tmp / "out" / "transformer" / "CONVERSION_INT8.json").exists())


if __name__ == "__main__":
    unittest.main()
