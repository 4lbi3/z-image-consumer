"""Time one real Z-Image DiT block and the VAE decoder, with their peak memory.

Uses the unmodified diffusers modules and the converted bfloat16 weights, at the
sequence lengths of 1024x1024 and 512x512 images with a 128-token caption.
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

DIM, HEADS = 3840, 30
CAPTION_TOKENS = 128


def cuda_time(fn, repeat=5, warmup=2):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeat):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / 1000 / repeat


def load_prefix(module, snapshot, prefix):
    index = json.loads((snapshot / "transformer/diffusion_pytorch_model.safetensors.index.json").read_text(encoding="utf-8"))
    state = {}
    for key, shard in index["weight_map"].items():
        if key.startswith(prefix):
            with safe_open(snapshot / "transformer" / shard, framework="pt", device="cuda") as handle:
                state[key[len(prefix):]] = handle.get_tensor(key)
    missing, unexpected = module.load_state_dict(state, strict=True, assign=True), None
    return module


def peak(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2**20


def bench_block(snapshot, results):
    from diffusers.models.transformers.transformer_z_image import ZImageTransformerBlock, RopeEmbedder
    with torch.device("meta"):
        block = ZImageTransformerBlock(0, DIM, HEADS, HEADS, 1e-5, True, modulation=True)
    block = load_prefix(block, snapshot, "layers.0.").eval()
    weights_MiB = torch.cuda.memory_allocated() / 2**20
    rope = RopeEmbedder(theta=256.0, axes_dims=[32, 48, 48], axes_lens=[1536, 512, 512])
    out = {"block_weights_MiB": round(weights_MiB, 1)}
    for side in (1024, 512):
        tokens = (side // 16) ** 2 + CAPTION_TOKENS
        x = torch.randn(1, tokens, DIM, dtype=torch.bfloat16, device="cuda")
        ids = torch.zeros(tokens, 3, dtype=torch.int32, device="cuda")
        ids[:, 1] = torch.arange(tokens, device="cuda") % 64
        freqs = rope(ids).unsqueeze(0)
        adaln = torch.randn(1, 256, dtype=torch.bfloat16, device="cuda")
        with torch.no_grad():
            run = lambda: block(x, None, freqs, adaln)
            seconds = cuda_time(run)
            activation = peak(run)
        out[f"{side}"] = {"tokens": tokens, "block_ms": round(seconds * 1000, 2),
                          "step_estimate_s_32_blocks": round(32 * seconds, 3),
                          "activation_peak_MiB": round(activation, 1)}
        del x, freqs
    results["dit_block"] = out
    del block
    torch.cuda.empty_cache()


def bench_vae(snapshot, results):
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(snapshot / "vae", torch_dtype=torch.bfloat16).to("cuda").eval()
    decoder_params = sum(p.numel() for p in vae.decoder.parameters())
    out = {"decoder_params_M": round(decoder_params / 1e6, 2),
           "all_params_M": round(sum(p.numel() for p in vae.parameters()) / 1e6, 2)}
    for side in (512, 1024, 1536):
        latents = torch.randn(1, 16, side // 8, side // 8, dtype=torch.bfloat16, device="cuda")
        try:
            with torch.no_grad():
                run = lambda: vae.decode(latents, return_dict=False)[0]
                seconds = cuda_time(run, repeat=2, warmup=1)
                activation = peak(run)
            out[f"{side}"] = {"decode_s": round(seconds, 3), "activation_peak_MiB": round(activation, 1)}
        except torch.OutOfMemoryError:
            out[f"{side}"] = "out of memory"
        del latents
        torch.cuda.empty_cache()
    results["vae"] = out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    results = {"device": torch.cuda.get_device_name(), "torch": torch.__version__}
    bench_block(args.snapshot, results)
    if (args.snapshot / "vae/diffusion_pytorch_model.safetensors").exists():
        bench_vae(args.snapshot, results)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
