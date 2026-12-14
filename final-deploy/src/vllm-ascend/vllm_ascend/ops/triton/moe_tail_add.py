# SPDX-License-Identifier: Apache-2.0
"""Single-row MoE output addition without a multi-core Foreach launch."""

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

_MIN_VECTOR_WIDTH = 128
_MAX_VECTOR_WIDTH = 4096


@triton.jit
def _moe_tail_add_kernel(shared, routed, output, width: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    valid = offsets < width
    left = tl.load(shared + offsets, valid, 0).to(tl.float32)
    right = tl.load(routed + offsets, valid, 0).to(tl.float32)
    tl.store(output + offsets, left + right, valid)


def moe_tail_add(shared_output: torch.Tensor, fused_output: torch.Tensor) -> torch.Tensor:
    """Return the shared/routed sum, preserving native Foreach fallback semantics.

    A BF16 single row with contiguous features uses one Vector program. Other
    shapes, layouts, dtypes and devices retain the original Foreach operation.
    Inputs are read only and the output has fresh storage.
    """
    if (
        shared_output.ndim == 2
        and shared_output.shape[0] == 1
        and shared_output.shape == fused_output.shape
        and _MIN_VECTOR_WIDTH <= shared_output.shape[1] <= _MAX_VECTOR_WIDTH
        and shared_output.dtype == fused_output.dtype == torch.bfloat16
        and shared_output.device.type == "npu"
        and shared_output.device == fused_output.device
        and shared_output.stride(1) == fused_output.stride(1) == 1
    ):
        width = shared_output.shape[1]
        output = torch.empty_like(shared_output)
        _moe_tail_add_kernel[(1,)](
            shared_output, fused_output, output, width, BLOCK=triton.next_power_of_2(width), num_warps=1
        )
        return output
    return torch._foreach_add([shared_output], [fused_output])[0]


def _moe_tail_add_fake(shared_output: torch.Tensor, fused_output: torch.Tensor) -> torch.Tensor:
    return torch._foreach_add([shared_output], [fused_output])[0]


direct_register_custom_op(
    op_name="ascend_moe_tail_add",
    op_func=moe_tail_add,
    fake_impl=_moe_tail_add_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
