# SPDX-License-Identifier: Apache-2.0
"""Small BF16 grouped GEMV on Vector cores, without padding token rows."""

import torch
import torch_npu
from vllm.triton_utils import tl, triton

_MAX_ROWS = 8
_MAX_EXPERTS = 256
_REDUCTION_WIDTH = 256
_OUTPUT_WIDTH = 2048


@triton.jit
def _topk_row_experts_kernel(topk_ids, row_experts, TOP_K: tl.constexpr):
    offsets = tl.arange(0, TOP_K)
    ids = tl.load(topk_ids + offsets).to(tl.int32)
    # Native top-k ids are distinct. Rank the eight ids to match the
    # expert-sorted expanded rows, avoiding a scan of every expert's count.
    ranks = tl.sum((ids[:, None] > ids[None, :]).to(tl.int32), 1)
    tl.store(row_experts + ranks, ids)


@triton.jit
def _row_experts_kernel(groups, row_experts, EXPERTS: tl.constexpr, ROWS: tl.constexpr,
                        GROUP_TYPE: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_R: tl.constexpr):
    experts = tl.arange(0, BLOCK_E)
    rows = tl.arange(0, BLOCK_R)
    # Valid group counts/ends are bounded by ROWS <= 8. Ascend Vector has
    # no native INT64 scan; retaining that dtype makes a tiny scan scalarize.
    ends = tl.load(groups + experts, experts < EXPERTS, 0).to(tl.int32)
    if GROUP_TYPE == 1:
        ends = tl.cumsum(ends, 0)
    before = (ends[:, None] <= rows[None, :]) & (experts[:, None] < EXPERTS)
    indices = tl.sum(before.to(tl.int32), 0)
    tl.store(row_experts + rows, indices, rows < ROWS)


@triton.jit
def _small_batch_gmm_kernel(source, weights, row_experts, output,
                            EXPERTS: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
                            BK: tl.constexpr, BN: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.program_id(1) * BN + tl.arange(0, BN)
    expert = tl.load(row_experts + row)
    offsets = tl.arange(0, BK)
    accumulator = tl.full((BK, BN), 0, tl.float32)
    for start in range(0, K, BK):
        kk = start + offsets
        values = tl.load(source + row * K + kk, kk < K, 0).to(tl.float32)
        matrix = tl.load(weights + expert * K * N + kk[:, None] * N + columns[None, :],
                         (expert < EXPERTS) & (kk[:, None] < K) & (columns[None, :] < N), 0).to(tl.float32)
        accumulator += values[:, None] * matrix
    result = tl.sum(accumulator, 0)
    tl.store(output + row * N + columns, result, columns < N)


def try_small_batch_gmm(
    source: torch.Tensor,
    weights: torch.Tensor,
    groups: torch.Tensor,
    group_list_type: int,
    topk_ids: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """BF16 inputs/weights, FP32 accumulation, BF16 output; None means fallback.

    Only the measured small down-projection shape is selected. Counts and
    cumulative group ends are mapped on device; there is no host tensor read.
    Other sizes, layouts, formats and dtypes keep the original grouped matmul.
    """
    if not (
        source.device.type == "npu"
        and source.device == weights.device == groups.device
        and source.dtype == weights.dtype == torch.bfloat16
        and source.ndim == 2
        and 1 <= source.shape[0] <= _MAX_ROWS
        and source.shape[1] == _REDUCTION_WIDTH
        and weights.ndim == 3
        and 1 <= weights.shape[0] <= _MAX_EXPERTS
        and weights.shape[1:] == (_REDUCTION_WIDTH, _OUTPUT_WIDTH)
        and groups.ndim == 1
        and groups.numel() == weights.shape[0]
        and groups.dtype in (torch.int32, torch.int64)
        and group_list_type in (0, 1)
        and source.is_contiguous()
        and weights.is_contiguous()
        and groups.is_contiguous()
        and torch_npu.get_npu_format(weights) in (0, 2)
    ):
        return None
    rows, reduction = source.shape
    experts, _, width = weights.shape
    row_experts = torch.empty(rows, device=source.device, dtype=torch.int32)
    if (
        topk_ids is not None
        and rows == _MAX_ROWS
        and topk_ids.shape == (1, _MAX_ROWS)
        and topk_ids.device == source.device
        and topk_ids.dtype in (torch.int32, torch.int64)
        and topk_ids.is_contiguous()
    ):
        # The caller must prove the ids use this weight tensor's expert
        # numbering, with no EP remap or redundancy translation.
        _topk_row_experts_kernel[(1,)](topk_ids, row_experts, _MAX_ROWS, num_warps=1)
    else:
        _row_experts_kernel[(1,)](
            groups, row_experts, experts, rows, group_list_type,
            triton.next_power_of_2(experts), triton.next_power_of_2(rows), num_warps=1,
        )
    output = torch.empty((rows, width), device=source.device, dtype=source.dtype)
    _small_batch_gmm_kernel[(rows, triton.cdiv(width, 64))](
        source, weights, row_experts, output, experts, reduction, width, 128, 64, num_warps=1,
    )
    return output
