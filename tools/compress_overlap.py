"""Cost of decoding on a side stream while the compute stream runs block-like matmuls."""
import sys, json, time, torch
sys.path.insert(0, ".")
from zimage_consumer import compress
torch.manual_seed(0)
tokens = int(sys.argv[1]) if len(sys.argv) > 1 else 4128
x = torch.randn(tokens, 3840, device="cuda", dtype=torch.bfloat16)
w1 = torch.randn(10240, 3840, device="cuda", dtype=torch.bfloat16) * 0.02
w2 = torch.randn(3840, 10240, device="cuda", dtype=torch.bfloat16) * 0.02
wq = torch.randn(3840, 3840, device="cuda", dtype=torch.bfloat16) * 0.02
def block():
    h = x
    for _ in range(4): h = h @ wq.t()
    for _ in range(3): torch.nn.functional.silu(x @ w1.t()) @ w2.t()
# a block's worth of compressed tensors (8 tensors like a DiT block, random gaussian weights)
shapes = [(15360, 256)] + [(3840, 3840)] * 4 + [(10240, 3840), (3840, 10240), (10240, 3840)]
enc = []
for s in shapes:
    t = (torch.randn(*s) * 0.02).to(torch.bfloat16)
    c = compress.encode(t)
    enc.append((c, compress.to_device(c), torch.empty(c.numel, dtype=torch.bfloat16, device="cuda")))
side = torch.cuda.Stream()
def decode(stream):
    for c, (wds, off, sm, lut), out in enc:
        compress.decode_into(out, wds, off, sm, lut, c.numel, stream=stream)
for _ in range(3): block(); decode(side)
torch.cuda.synchronize()
def timed(fn, n=10):
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / n
b = timed(block)
d = timed(lambda: decode(torch.cuda.current_stream()))
def both():
    decode(side); block()
o = timed(both)
print(json.dumps({"tokens": tokens, "block_ms": round(b*1e3, 2), "decode_ms": round(d*1e3, 2),
                  "overlapped_ms": round(o*1e3, 2), "added_ms": round((o-b)*1e3, 2)}))
