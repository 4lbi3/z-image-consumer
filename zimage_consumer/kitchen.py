"""comfy-kitchen's fused ConvRot INT8 Linear as a torch custom op (docs/convrot.md).

comfy-kitchen (Comfy-Org, Apache-2.0, https://github.com/Comfy-Org/comfy-kitchen) is an
optional dependency, installed in the measurement environment only: its CUDA
``int8_linear(convrot=True)`` rotates the input per 256 channels (the same regular
Hadamard matrix as ``compiled.hadamard_regular``), quantizes it per token and multiplies
it with the int8 weight and its per-row scales, in fused kernels. Wrapped as
``zimage::kitchen_int8_linear`` so that a compiled block calls it without a graph break.
"""

import torch

_registered = False


def register():
    """Registers the op (once); raises ImportError without comfy-kitchen."""
    global _registered
    if _registered:
        return
    import comfy_kitchen

    @torch.library.custom_op("zimage::kitchen_int8_linear", mutates_args=())
    def kitchen_int8_linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, rotate: int) -> torch.Tensor:
        return comfy_kitchen.int8_linear(x.contiguous(), weight, scale, out_dtype=torch.bfloat16,
                                         convrot=True, convrot_groupsize=rotate)

    @kitchen_int8_linear.register_fake
    def _(x, weight, scale, rotate):
        return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.bfloat16)

    _registered = True


def linear(x, weight, scale, rotate):
    """``x`` (..., K) bf16 times the rotated int8 ``weight`` (N, K) with row scales."""
    register()
    shape = x.shape
    y = torch.ops.zimage.kitchen_int8_linear(x.reshape(-1, shape[-1]), weight, scale, rotate)
    return y.reshape(*shape[:-1], weight.shape[0])
