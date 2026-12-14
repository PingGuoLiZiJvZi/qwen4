# SPDX-License-Identifier: Apache-2.0
"""Reuse each paged BF16 key across four heads in single-token QSA decode."""

import torch
import torch_npu
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.qwen4_decode_kernels import native_qsa_enabled

_HEADS = 4
_HEAD_DIM = 128
_PAGE_SIZE = 32
_COMPRESS_RATIO = 4
_TOP_K = 512
_KEY_TILE = 32
_MAX_SEQUENCE_LENGTH = 32768
_HEADS_TL = tl.constexpr(_HEADS)
_HEAD_DIM_TL = tl.constexpr(_HEAD_DIM)
_PAGE_SIZE_TL = tl.constexpr(_PAGE_SIZE)
_COMPRESS_RATIO_TL = tl.constexpr(_COMPRESS_RATIO)


@triton.jit
def _decode_indexer_scores_kernel(
    query, cache, weights, table, lengths, output,
    PAGE_STRIDE: tl.constexpr, TOKEN_STRIDE: tl.constexpr,
    MAX_GROUPS: tl.constexpr, KEY_TILE: tl.constexpr,
):
    positions = tl.program_id(0) * KEY_TILE + tl.arange(0, KEY_TILE)
    length = tl.minimum(tl.load(lengths) // _COMPRESS_RATIO_TL, MAX_GROUPS)
    if tl.program_id(0) * KEY_TILE < length:
        dims = tl.arange(0, _HEAD_DIM_TL)
        valid = positions < length
        pages = tl.load(table + positions // _PAGE_SIZE_TL, valid, other=0).to(tl.int64)
        keys = tl.load(
            cache + pages[:, None] * PAGE_STRIDE
            + (positions % _PAGE_SIZE_TL)[:, None] * TOKEN_STRIDE + dims[None, :],
            valid[:, None], other=0,
        ).to(tl.float32)
        scores = tl.full((KEY_TILE,), 0, tl.float32)
        for head in tl.static_range(_HEADS_TL):
            values = tl.load(query + head * _HEAD_DIM_TL + dims).to(tl.float32)
            dot = tl.sum(keys * values[None, :], 1)
            weight = tl.load(weights + head).to(tl.float32)
            scores += tl.maximum(dot, 0.) * weight
        tl.store(output + positions, tl.where(valid, scores, float('-inf')), positions < MAX_GROUPS)
    else:
        # A fixed score allocation keeps all lengths and page changes replay
        # safe. Inactive tiles only clear scores; they do not run padded QK.
        tl.store(output + positions, float('-inf'), positions < MAX_GROUPS)


def supports_single_token_indexer(query, cache, weights, table, lengths, max_seq_len) -> bool:
    """Metadata-only eligibility; the owner proves one complete query suffix."""
    tensors = (query, cache, weights, table, lengths)
    return (
        isinstance(max_seq_len, int)
        and 0 < max_seq_len <= _MAX_SEQUENCE_LENGTH
        and query.device.type == "npu"
        and all(tensor.device == query.device for tensor in tensors)
        and query.shape == (1, _HEADS, _HEAD_DIM)
        and query.dtype == cache.dtype == torch.bfloat16
        and query.is_contiguous()
        and cache.ndim == 4
        and cache.shape[1:] == (_PAGE_SIZE, 1, _HEAD_DIM)
        and cache.stride(0) >= _PAGE_SIZE * _HEAD_DIM
        and cache.stride(1) == _HEAD_DIM
        and cache.stride(3) == 1
        and weights.shape == (1, _HEADS)
        and weights.dtype == torch.float32
        and weights.is_contiguous()
        and lengths.shape == (1,)
        and lengths.dtype == table.dtype == torch.int32
        and lengths.is_contiguous()
        and table.ndim == 2 and table.shape[0] == 1 and table.stride(1) == 1
        and table.shape[1] * _PAGE_SIZE >= triton.cdiv(max_seq_len, _COMPRESS_RATIO)
        and all(torch_npu.get_npu_format(tensor) in (0, 2) for tensor in (query, cache))
    )


def single_token_indexer(query, cache, weights, table, lengths, max_seq_len) -> torch.Tensor:
    """Return INT64 score-sorted group IDs, consumed by the existing packer.

    All selected valid groups precede -inf padding. For fewer than 512 visible
    groups the existing packer reads only the valid prefix and writes -1 for
    the rest; the raw padded IDs are unspecified. FP32 dot/relu/weight/sum
    boundaries match LI-v2, with ordinary reduction-order rounding differences.
    """
    groups = max(_TOP_K, triton.next_power_of_2(triton.cdiv(max_seq_len, _COMPRESS_RATIO)))
    if native_qsa_enabled():
        scores = torch.ops.vllm.qwen4_decode_scores(query, cache, weights, table, lengths, max_seq_len)
        return torch.topk(scores, _TOP_K, sorted=True).indices.reshape(1, _TOP_K)
    scores = torch.empty(groups, device=query.device, dtype=torch.float32)
    _decode_indexer_scores_kernel[(triton.cdiv(groups, _KEY_TILE),)](
        query, cache, weights, table, lengths, scores, cache.stride(0), cache.stride(1),
        groups, _KEY_TILE, num_warps=1, enable_fp_fusion=False,
    )
    # Keep INT64 indices: the packer accepts them directly, avoiding a cast.
    return torch.topk(scores, _TOP_K, sorted=True).indices.reshape(1, _TOP_K)
