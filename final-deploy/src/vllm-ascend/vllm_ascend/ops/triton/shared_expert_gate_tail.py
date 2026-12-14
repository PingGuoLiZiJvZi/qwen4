# SPDX-License-Identifier: Apache-2.0
"""BF16 single-token shared gate dot, sigmoid, multiply and routed addition."""

import torch
import torch_npu
from vllm.triton_utils import tl, triton

_HIDDEN = 2048


@triton.jit
def _shared_expert_gate_tail_kernel(source, weight, shared, routed, output, HIDDEN: tl.constexpr):
    columns = tl.arange(0, HIDDEN)
    values = tl.load(source + columns).to(tl.float32)
    weights = tl.load(weight + columns).to(tl.float32)
    # Keep all three native BF16 materializations before the final add.
    gate = tl.sum(values * weights, 0).to(tl.bfloat16).to(tl.float32)
    scale = tl.sigmoid(gate).to(tl.bfloat16).to(tl.float32)
    shared_values = tl.load(shared + columns).to(tl.float32)
    routed_values = tl.load(routed + columns).to(tl.float32)
    gated = (shared_values * scale).to(tl.bfloat16).to(tl.float32)
    tl.store(output + columns, gated + routed_values)


def supports_shared_expert_gate_tail(
    source: torch.Tensor, weight: torch.Tensor, shared: torch.Tensor, routed: torch.Tensor
) -> bool:
    """Metadata check only; the owner proves bias-free unquantized gate semantics."""
    tensors = (source, weight, shared, routed)
    return (
        source.device.type == "npu"
        and all(tensor.device == source.device and tensor.dtype == torch.bfloat16
                and tensor.shape == (1, _HIDDEN) and tensor.is_contiguous() for tensor in tensors)
        and all(torch_npu.get_npu_format(tensor) in (0, 2) for tensor in tensors)
    )


def shared_expert_gate_tail(
    source: torch.Tensor, weight: torch.Tensor, shared: torch.Tensor, routed: torch.Tensor
) -> torch.Tensor:
    """Validated BF16 inputs; FP32 dot accumulation, with native BF16 boundaries.

    Outputs remain local TP partials when inputs are partials. This operator
    performs no communication; the owning runner retains its final reduction.
    """
    output = torch.empty_like(shared)
    _shared_expert_gate_tail_kernel[(1,)](
        source, weight, shared, routed, output, _HIDDEN, num_warps=1, enable_fp_fusion=False,
    )
    return output
