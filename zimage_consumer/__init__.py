"""Z-Image-Turbo on consumer GPUs: the original pipeline with streamed weights."""

import os

# Triton's floating-point fusion, pinned (docs/performance.md#tritons-fp-fusion): Triton
# 3.9 defaults to on and warns that 3.10 will default to off, which would change
# ConvRot's kernels, so its pixels and maybe its speed, on an upgrade. Set before Triton
# is imported (importing this package comes first in every entry point and tool), and
# only when the user has not set it.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

# The inductor's cache directory the user chose, if any (``engine.USER_INDUCTOR_CACHE``).
# PyTorch writes its own default into the variable the first time it is asked (importing
# ``torch._dynamo.utils`` is enough), so it is read here, when this package is first
# imported, before any of its modules imports torch: read later, PyTorch's default would
# pass for the user's choice, and the engine would compile into it rather than beside the
# models (found when 0.2.0's Codex review made the compile's record check the directory).
USER_INDUCTOR_CACHE = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
