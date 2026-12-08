"""Z-Image-Turbo on consumer GPUs: the original pipeline with streamed weights."""

import os

# Triton's floating-point fusion, pinned (docs/performance.md#tritons-fp-fusion): Triton
# 3.9 defaults to on and warns that 3.10 will default to off, which would change
# ConvRot's kernels, so its pixels and maybe its speed, on an upgrade. Set before Triton
# is imported (importing this package comes first in every entry point and tool), and
# only when the user has not set it.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
