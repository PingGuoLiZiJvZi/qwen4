# SPDX-License-Identifier: Apache-2.0
"""Direct BF16 expert access for one token shared by eight local experts."""

import torch
import torch_npu
from vllm.triton_utils import tl, triton

_TOP_K = 8
_HIDDEN = 2048
_INTERMEDIATE = 256
_MAX_EXPERTS = 256
_OUTPUT_BLOCK = 64
_COMBINE_BLOCK = 256
_FUSED_GATE_K_BLOCK = 512
_FUSED_GATE_OUTPUT_BLOCK = 8


@triton.jit
def _single_token_gmm_kernel(source_ptr, weight_ptr, expert_ids_ptr, output_ptr,
                             K: tl.constexpr, N: tl.constexpr, BK: tl.constexpr,
                             BN: tl.constexpr, SHARED_INPUT: tl.constexpr):
    row = tl.program_id(0)
    expert = tl.load(expert_ids_ptr + row).to(tl.int32)
    columns = tl.program_id(1) * BN + tl.arange(0, BN)
    offsets = tl.arange(0, BK)
    accumulator = tl.full((BK, BN), 0, tl.float32)
    for start in range(0, K, BK):
        kk = start + offsets
        source_offset = kk if SHARED_INPUT else row * K + kk
        values = tl.load(source_ptr + source_offset, kk < K, 0).to(tl.float32)
        matrix = tl.load(weight_ptr + expert * K * N + kk[:, None] * N + columns[None, :],
                         (kk[:, None] < K) & (columns[None, :] < N), 0).to(tl.float32)
        accumulator += values[:, None] * matrix
    tl.store(output_ptr + row * N + columns, tl.sum(accumulator, 0), columns < N)


@triton.jit
def _single_token_contiguous_k_gmm_kernel(
    source_ptr, weight_ptr, expert_ids_ptr, output_ptr,
    K: tl.constexpr, N: tl.constexpr, BK: tl.constexpr,
    BN: tl.constexpr, SHARED_INPUT: tl.constexpr,
):
    row = tl.program_id(0)
    expert = tl.load(expert_ids_ptr + row).to(tl.int32)
    columns = tl.program_id(1) * BN + tl.arange(0, BN)
    offsets = tl.arange(0, BK)
    accumulator = tl.full((BN, BK), 0, tl.float32)
    for start in range(0, K, BK):
        kk = start + offsets
        source_offset = kk if SHARED_INPUT else row * K + kk
        values = tl.load(source_ptr + source_offset, kk < K, 0).to(tl.float32)
        matrix = tl.load(
            weight_ptr + expert * K * N + columns[:, None] * K + kk[None, :],
            (columns[:, None] < N) & (kk[None, :] < K), 0,
        ).to(tl.float32)
        accumulator += matrix * values[None, :]
    tl.store(output_ptr + row * N + columns, tl.sum(accumulator, 1), columns < N)


@triton.jit
def _single_token_contiguous_k_gate_up_kernel(
    source_ptr, weight_ptr, expert_ids_ptr, output_ptr,
    K: tl.constexpr, INTERMEDIATE: tl.constexpr,
    BK: tl.constexpr, BN: tl.constexpr,
):
    row = tl.program_id(0)
    expert = tl.load(expert_ids_ptr + row).to(tl.int32)
    columns = tl.program_id(1) * BN + tl.arange(0, BN)
    offsets = tl.arange(0, BK)
    gate_accumulator = tl.full((BN, BK), 0, tl.float32)
    up_accumulator = tl.full((BN, BK), 0, tl.float32)
    for start in range(0, K, BK):
        kk = start + offsets
        values = tl.load(source_ptr + kk).to(tl.float32)
        gate = tl.load(
            weight_ptr + expert * K * 2 * INTERMEDIATE
            + columns[:, None] * K + kk[None, :],
        ).to(tl.float32)
        up = tl.load(
            weight_ptr + expert * K * 2 * INTERMEDIATE
            + (columns[:, None] + INTERMEDIATE) * K + kk[None, :],
        ).to(tl.float32)
        gate_accumulator += gate * values[None, :]
        up_accumulator += up * values[None, :]
    # The native activation consumes BF16 GMM1 results. Preserve that boundary
    # even though the projected pair is no longer written to device memory.
    gate = tl.sum(gate_accumulator, 1).to(tl.bfloat16).to(tl.float32)
    up = tl.sum(up_accumulator, 1).to(tl.bfloat16).to(tl.float32)
    activation = gate / (1. + tl.exp(-gate)) * up
    tl.store(output_ptr + row * INTERMEDIATE + columns, activation)


def contiguous_k_moe_weight_views(gate_up: torch.Tensor, down: torch.Tensor):
    """Return logical [E,K,N] views sharing original physical [E,N,K] bytes.

    Also accept an already-installed view, so repeated post-load processing
    cannot transpose it twice. No data is copied and neither input is mutated.
    The owner checks NPU format, topology and optional feature compatibility.
    """
    if not (
        gate_up.dtype == down.dtype == torch.bfloat16
        and gate_up.ndim == down.ndim == 3
        and _TOP_K <= gate_up.shape[0] <= _MAX_EXPERTS
        and down.shape[0] == gate_up.shape[0]
    ):
        return None
    views = []
    for weight, reduction, width in (
        (gate_up, _HIDDEN, 2 * _INTERMEDIATE), (down, _INTERMEDIATE, _HIDDEN),
    ):
        if weight.shape[1:] == (width, reduction) and weight.is_contiguous():
            views.append(weight.transpose(1, 2))
        elif weight.shape[1:] == (reduction, width) and weight.stride() == (
            reduction * width, 1, reduction,
        ):
            views.append(weight)
        else:
            return None
    return tuple(views)


def _supported_weight_layout(weight: torch.Tensor) -> bool:
    return weight.is_contiguous() or weight.stride() == (
        weight.shape[1] * weight.shape[2], 1, weight.shape[1],
    )


@triton.jit
def _single_token_combine_kernel(projected_ptr, probabilities_ptr, output_ptr,
                                 HIDDEN: tl.constexpr, TOP_K: tl.constexpr,
                                 BLOCK: tl.constexpr):
    columns = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    experts = tl.arange(0, TOP_K)
    values = tl.load(projected_ptr + experts[:, None] * HIDDEN + columns[None, :],
                     columns[None, :] < HIDDEN, 0).to(tl.float32)
    # AllGather's native unpermutation first casts probabilities to BF16.
    probabilities = tl.load(probabilities_ptr + experts).to(tl.bfloat16).to(tl.float32)
    result = tl.sum(values * probabilities[:, None], 0)
    tl.store(output_ptr + columns, result, columns < HIDDEN)


def supports_single_token_moe(
    source: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    expert_ids: torch.Tensor,
    probabilities: torch.Tensor,
) -> bool:
    """Check metadata only; callers must prove local, valid, distinct expert ids.

    No device data is read on the host. Bias, activation, EP/EPLB, router-weight
    placement and LoRA eligibility belong to the owning quant method.
    """
    tensors = (source, gate_up_weight, down_weight, expert_ids, probabilities)
    if not (
        source.device.type == "npu"
        and all(tensor.device == source.device for tensor in tensors)
        and all(tensor.is_contiguous() for tensor in (source, expert_ids, probabilities))
        and source.dtype == gate_up_weight.dtype == down_weight.dtype == torch.bfloat16
        and source.shape == (1, _HIDDEN)
        and gate_up_weight.ndim == down_weight.ndim == 3
        and _TOP_K <= gate_up_weight.shape[0] <= _MAX_EXPERTS
        and down_weight.shape[0] == gate_up_weight.shape[0]
        and gate_up_weight.shape[1:] == (_HIDDEN, 2 * _INTERMEDIATE)
        and down_weight.shape[1:] == (_INTERMEDIATE, _HIDDEN)
        and _supported_weight_layout(gate_up_weight)
        and _supported_weight_layout(down_weight)
        and expert_ids.shape == probabilities.shape == (1, _TOP_K)
        and expert_ids.dtype in (torch.int32, torch.int64)
        and probabilities.dtype in (torch.bfloat16, torch.float32)
    ):
        return False
    return all(torch_npu.get_npu_format(tensor) in (0, 2) for tensor in tensors)


def _single_token_gmm(
    source: torch.Tensor, weight: torch.Tensor, expert_ids: torch.Tensor, shared_input: bool
) -> torch.Tensor:
    reduction, width = weight.shape[1:]
    output = torch.empty((_TOP_K, width), device=source.device, dtype=source.dtype)
    if weight.stride(1) == 1:
        reduction_block, output_block = (512, 16) if shared_input else (256, 32)
        _single_token_contiguous_k_gmm_kernel[(_TOP_K, triton.cdiv(width, output_block))](
            source, weight, expert_ids, output, reduction, width,
            reduction_block, output_block, shared_input, num_warps=1,
        )
        return output
    # Wider contiguous BF16 reads avoid the measured narrow-tile amplification.
    reduction_block = 256 if shared_input else 128
    _single_token_gmm_kernel[(_TOP_K, triton.cdiv(width, _OUTPUT_BLOCK))](
        source, weight, expert_ids, output, reduction, width,
        reduction_block, _OUTPUT_BLOCK, shared_input, num_warps=1,
    )
    return output


def single_token_moe_gate_up(
    source: torch.Tensor, weight: torch.Tensor, expert_ids: torch.Tensor
) -> torch.Tensor:
    """Validated single-token inputs; preserve BF16 GMM1/activation boundaries."""
    if weight.stride(1) == 1:
        output = torch.empty((_TOP_K, _INTERMEDIATE), device=source.device, dtype=source.dtype)
        _single_token_contiguous_k_gate_up_kernel[
            (_TOP_K, triton.cdiv(_INTERMEDIATE, _FUSED_GATE_OUTPUT_BLOCK))
        ](
            source, weight, expert_ids, output, _HIDDEN, _INTERMEDIATE,
            _FUSED_GATE_K_BLOCK, _FUSED_GATE_OUTPUT_BLOCK, num_warps=1,
        )
        return output
    return torch_npu.npu_swiglu(_single_token_gmm(source, weight, expert_ids, True))


def single_token_moe_down(
    activation: torch.Tensor, weight: torch.Tensor, expert_ids: torch.Tensor
) -> torch.Tensor:
    """BF16 down projection in the original top-k order, with FP32 accumulation."""
    return _single_token_gmm(activation, weight, expert_ids, False)


def single_token_moe_combine(projected: torch.Tensor, probabilities: torch.Tensor) -> torch.Tensor:
    """Weight BF16 expert outputs using BF16 probabilities and sum in FP32."""
    output = torch.empty((1, _HIDDEN), device=projected.device, dtype=projected.dtype)
    _single_token_combine_kernel[(triton.cdiv(_HIDDEN, _COMBINE_BLOCK),)](
        projected, probabilities, output, _HIDDEN, _TOP_K, _COMBINE_BLOCK, num_warps=1,
    )
    return output
