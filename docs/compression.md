# Compressed weights: fewer bytes, the same bits

Exact mode reads every streamed transformer block from the disk or the RAM cache, and copies it to the GPU, at every step. On the laptop the disk is the bottleneck: at 512² the GPU waits for the weights most of the time. This page describes an optional copy of the weights that is **33% smaller and decodes on the GPU into exactly the same bytes**, so the image does not change by a single bit.

Work of December 6, 2026, on the VAST (RTX 3060 12 GB, torch 2.15.0+cu132). Evidence in [evidence/compression](evidence/compression/).

**In short:**
- **Size.** Transformer: 12.31 GB → 8.27 GB.
- **The same bytes.** Every tensor of the 34 blocks, decoded on the GPU, is byte-identical to the bf16 one.
- **The same images.** 81/81 images are identical to the original's references (51 with compressed weights, 30 bf16 controls), at 512² (4 budgets) and 1024² (3 budgets).
- **Speed.** Decoding a block costs 4.0 ms on the GPU. Copying it to the GPU costs a third less: 18.4 ms instead of 27.5 ms.
- **Time per image.** Even on the VAST, whose disk is 50% faster than the laptop's, a 512² takes 9–32% less. At 1024², where the step is limited by compute, it takes between 0.2% less and 2.9% more.
- **Opt-in.** The runtime uses it when given the converted directory. The planner's choice per image is the next step.

## The idea

A bf16 value is 1 sign bit, 8 exponent bits and 7 mantissa bits. In trained weights the sign and the mantissa look random, but the exponents are very concentrated: in Z-Image's transformer they carry **2.62 bits** of information out of 8. The idea comes from DFloat11 ([arXiv 2504.11651](https://arxiv.org/abs/2504.11651)):

- the sign and the mantissa stay as they are, one byte per value;
- the exponent is entropy coded with a Huffman code, one code per tensor.

A value then takes about 8 + 2.67 bits instead of 16. Every value is rebuilt from its own bits, so decoding gives back the source tensor **bit for bit, by construction**: no arithmetic is approximated and nothing is rounded.

The format and the kernel are our own ([`compress.py`](../zimage_consumer/compress.py)). They are simpler than DFloat11's and need no package beyond PyTorch. We do not use the DF11 conversion of Z-Image published by others: we convert our own verified bf16 snapshot.

## The format

Format `zic-lossless-bf16/1`. A compressed tensor `X` is stored as five tensors `X.lossless.<part>`, next to each other in the file:

| Part | Type | What |
|---|---|---|
| `lut` | int16[4096] | decoding table: the next 12 bits of a stream → symbol and code length |
| `tiles` | int64 per tile | where each tile's first stream starts, in bits |
| `lengths` | int16 per stream | the length in bits of each stream |
| `words` | int32 | the bit streams, one after the other, and 2 zero words |
| `sm` | uint8, the tensor's shape | sign and mantissa, one byte per value |

- **Codes of at most 12 bits** (length-limited Huffman, built with package-merge). The whole table is 4096 entries: it fits the GPU's shared memory, and one lookup decodes one exponent.
- **Tiles of 65 536 values, one per CUDA block of 256 threads.** Each thread decodes its own stream of 256 exponents in groups of 4 consecutive values, so it writes 8 bytes at a time and a warp writes 256 contiguous bytes.
- **No padding between streams.** Each stream starts where the previous one ends; the block finds the starts with a prefix sum of the lengths in shared memory. Beyond the code itself, the format costs 1/16 of a bit per value (the first version, with a 32-bit offset per stream and streams padded to words, cost 0.19).

Only bf16 matrices of at least 65 536 values inside the repeated blocks are compressed: 99.9% of the bytes. Norms, biases and the parts outside the blocks stay as they are.

| | bf16 | Compressed | Ratio |
|---|---:|---:|---:|
| Transformer, 34 blocks (whole snapshot) | 12.31 GB | 8.27 GB | 0.671 |
| Qwen3 text encoder, first shard (15 layers and the embedding table) | 3.96 GB | 2.92 GB | layers 0.674 |

The full text encoder would be about 4.9 GB instead of 7.3; it was not converted on the VAST for lack of disk space (see [Verification](#verification)).

## Where the decode happens

The runtime's path for a streamed block does not change: file → pinned RAM (or the RAM cache) → copy stream → GPU slot. Only fewer bytes travel. What changes is at the end of the copy:

1. the compressed tensors are copied into **the end of the slot**;
2. on the same copy stream, each tensor is decoded into its place at **the start of the slot**: the same place and the same bytes as in the bf16 slot;
3. the tensors stored as they are are copied last, into their places.

Then the block's parameters are bound to views of the slot, as before. The block's code is untouched, and the compute stream waits for the copy stream's event as before.

Decoding in place needs a slot a little longer than the bf16 block. The tensors are decoded in order, and each one's output must end before its own compressed bytes begin; it may overwrite the bytes of the tensors already decoded. The extra length is computed exactly for each block (`Unit.slot_bytes`): **at most 52 MiB per slot** for the transformer and 17 MiB for the text encoder, instead of the 234 MiB of a separate buffer.

**Resident blocks** stay decoded in VRAM, as bf16. They are decoded once, when the image starts, from a streaming slot not yet in use, so they cost no extra memory.

**The RAM cache holds the compressed bytes**: the same RAM holds about 49% more blocks.

## The kernel

About 60 lines of CUDA in [`compress.py`](../zimage_consumer/compress.py). They are compiled when the runtime starts with NVRTC, which ships with PyTorch on Linux and on Windows (the laptop's environment has `nvrtc64_130_0.dll`).

- **PyTorch's private API.** The compile goes through `torch.cuda._compile_kernel`. A single function, `compress.kernel`, uses it. If the API is missing or the compile fails, it raises `CodecUnavailable` with a clear message, and the bf16 weights still work.
- **A check before first use.** After compiling, the kernel decodes a test tensor (every one of the 65 536 bf16 bit patterns, plus gaussian values) and compares it with the source. A decoder that gives other bits is never used.
- **Compile time.** Compiling and checking takes 0.24 s once per process on the VAST. Nothing is written to disk, so there is no cache directory to manage on Windows.

| Block `layers.15` (362 MB bf16) | VAST |
|---|---:|
| Decode (all 15 tensors) | 4.0 ms, 90 GB/s written |
| Copy of a bf16 block from pinned RAM | 27.5 ms |
| Copy of the compressed block | 18.4 ms |
| Device-to-device copy of the bf16 block, for scale | 2.2 ms |
| Decode on a side stream while block-like matmuls run | adds 3.2 ms (1056 tokens), 3.7 ms (4128 tokens) |

The decode runs on the copy stream, but it competes with the compute for the GPU's cores: it hides little. When the step waits for the weights this costs nothing. When the step is limited by compute (1024² with a large RAM cache) it adds about 3.7 ms for each of the 24–30 streamed blocks, about 0.1 s per step.

## Converting

```bash
.venv/bin/python tools/convert_lossless.py models/Z-Image-Turbo --component transformer
# writes models/Z-Image-Turbo-lossless/transformer
```

- Each tensor is compressed on the CPU, **decoded again on the CPU and compared with its source** before it is written. `CONVERSION_LOSSLESS.json` records the format, the SHA-256 of every source tensor and of its decoded bytes (equal, or the conversion stops), and the SHA-256 of the stored parts.
- The record is removed first and written last: its presence means a complete conversion. Each shard is written under another name and renamed when whole.
- The transformer took 9.7 minutes on the VAST's CPU. The disk must hold 8.3 GB more; `--keep-free-gib` stops before a shard that would leave less.

## Using it

For now the compressed weights are opt-in, given to the runtime as other weights for a component, like the FP8 copies:

```bash
.venv/bin/python tools/capture.py models/Z-Image-Turbo benchmarks/corpus.json runs/x --runtime consumer \
    --vram-budget-gib 5.5 --ram-gib 6 --vae-tiling exact \
    --transformer-dir models/Z-Image-Turbo-lossless/transformer --items cat-512-s42
```

`ConsumerRuntime(transformer_dir=..., text_encoder_dir=...)` accepts them; the runtime recognizes the compressed tensors in the files. Still to come:
- the planner learns the smaller bytes, the decode time and the longer slots, and chooses per image between the bf16 and the compressed transformer when both are on disk (both exact);
- the interface and `check` know about the extra snapshot on disk.

## Verification

On the VAST, against the references of the original made on the same GPU:

- **Every tensor, on the GPU** ([check-transformer.log](evidence/compression/check-transformer.log)). `tools/lossless_check.py` loads each of the 34 transformer blocks twice through the runtime's code: into a streaming slot, decoded in place, and as a resident block. **34/34 blocks, 506 tensors (270 of them compressed), are byte-identical** to the bf16 blocks both ways. The text encoder's first shard: **15/15 layers identical** ([check-text-shard1.log](evidence/compression/check-text-shard1.log)).
- **Images** ([compare-m1.txt](evidence/compression/compare-m1.txt)). `capture.py` with its tensor hashes, compared with `compare_runs.py`: **21/21 images with the compressed transformer identical**, 109/109 tensors each:

  | Budget (VRAM / RAM) | Images |
  |---|---|
  | 5.5 / 6, 5.5 / 4, 4.5 / 8, 5.5 / 12 | `cat-512`, `portrait-512`, `landscape-512` |
  | 5.5 / 8, 4.0 / 6 | `hanfu-1024`, `cat-1024` |
  | 5.5 / 6 and 5.5 / 8 with 1 streaming slot | the same |

  As a control, the bf16 weights with the new code at 5.5 / 6 and 5.5 / 8: 5/5 identical.
- **A partly compressed text encoder** ([compare-m2text.txt](evidence/compression/compare-m2text.txt)). The text encoder's first shard compressed (layers 0–14) and the other shards as they are, with the compressed transformer: 5/5 images identical (`cat-512`, `portrait-512`, `landscape-512` at 5.5 / 6; `hanfu-1024`, `cat-1024` at 5.5 / 8).
- **The timing runs below** ([compare-t1.txt](evidence/compression/compare-t1.txt)): 50/50 images identical, 25 of them compressed.
- **Negative controls.**
  - One bit flipped in a block's compressed bytes as read: the check finds that tensor different ([check-flip.log](evidence/compression/check-flip.log)).
  - CPU tests ([test_compress.py](../tests/test_compress.py), [test_lossless.py](../tests/test_lossless.py)): a flipped bit in the streams or in a sign-mantissa byte changes the output; a slot one alignment shorter than computed makes a decode overlap its own input and is refused; a conversion whose decode differs from the source stops without its record; a compressed tensor with a missing part is refused.

## Timing

On the VAST, under the laptop's VRAM and RAM limits (the allocator's cap and the RAM budget given to the planner), with each budget run twice: bf16 weights, then compressed. One process for each, with 4 images at 512² or 3 at 1024², without `capture.py`'s tensor hashes. The planner chose the cache and the slots for both. The table gives the mean of the images after the first one of the process (the first one fills the RAM cache). All PNGs are identical between the two runs and to the references. Details per image: [timing-vast.txt](evidence/compression/timing-vast.txt).

| Size | VRAM / RAM | bf16: total (step) | Compressed: total (step) | Change |
|---|---|---:|---:|---:|
| 512² | 5.5 / 6 GiB | 13.77 s (1.22) | 9.33 s (0.74) | **−32%** |
| 512² | 5.5 / 4 GiB | 18.32 s (1.79) | 12.91 s (1.18) | **−30%** |
| 512² | 4.5 / 8 GiB | 11.14 s (0.94) | 8.85 s (0.76) | **−21%** |
| 512² | 5.5 / 12 GiB | 8.71 s (0.66) | 7.95 s (0.74) | **−9%** |
| 1024² | 5.5 / 8 GiB | 24.51 s (2.67) | 24.47 s (2.74) | −0.2% |
| 1024² | 4.0 / 6 GiB | 24.39 s (2.67) | 25.10 s (2.76) | +2.9% |
| 1024² | 5.5 / 12 GiB | 23.92 s (2.66) | 24.20 s (2.74) | +1.2% |

How to read it:
- **At 512² the step waits for the weights**, and a third fewer bytes cut the wait: 47 → 26 GB read from disk per image at 5.5 / 6 GiB, 73 → 54 GB copied to the GPU. The same RAM also holds more blocks.
- **At 1024² the step is limited by compute.** The decode adds about 0.07 s per step (3 ms for each of the 23 streamed blocks) and is not hidden. Where the longer slots cost a resident block (4.0 GiB: 4 instead of 5), the step loses a little more. The encode gains a little: the smaller blocks leave room in the RAM cache for more text encoder layers (22 instead of 16 at 5.5 / 8 GiB).
- **At 512² with 12 GiB** almost every block is already in RAM. The step is slower (0.74 s instead of 0.66 s) because of the decode, but the image is faster: the cache holds 24 text encoder layers instead of 5, and the encode takes 0.8 s instead of 1.8 s.
- **The laptop should gain more.** Its disk (2.4 GB/s) and its PCIe link (5.3 GB/s) are slower than the VAST's (3.7 and 13 GB/s). With the laptop's profile, the planner's model estimated 23–44% less at 512² and 10–27% less at 1024² with up to 6–8 GiB of RAM ([est-2.39.txt](evidence/compression/est-2.39.txt); estimated with the earlier 0.679 ratio). The laptop test is still to be done.
- **The planner does not know the decode yet.** Here it planned both runs with the same model (the compressed run's cache was sized with the smaller bytes). Once it knows the decode cost and the longer slots, it can avoid the compressed weights where they lose, and choose the bf16 ones if they are on disk.

## Limits

- When the step is limited by compute, not by the weights (1024² with a large RAM cache), the compressed weights are slightly slower (estimated +1–4%). With both snapshots on disk the planner will be able to choose the bf16 one for those images; both are exact.
- A GPU is needed to use the conversion, not to make it.
- Bits differ between GPUs, as always: the equivalence is checked against references made on the same GPU.
