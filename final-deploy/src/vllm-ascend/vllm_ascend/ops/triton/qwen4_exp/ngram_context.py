# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Gather rollback-aware PLE history and fill graph padding in one launch."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _prepare_ngram_context_kernel(
    context,
    request_indices,
    computed_lengths,
    history,
    live_requests,
    capacity,
    context_width,
    context_stride,
    request_stride,
    lengths_stride,
    history_stride,
    history_columns,
    history_rows,
    eos_token,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    rows = offsets // context_width
    columns = offsets % context_width
    valid = rows < capacity
    live = valid & (rows < live_requests)
    # Keep masked lanes' addresses inside the allocation too. On Ascend,
    # masked scalar gathers can still touch a cache line under expandable
    # segments; history[-1/-2] points into an unmapped page at the base.
    index_row = tl.where(live, rows, 0)
    request = tl.load(request_indices + index_row * request_stride, mask=live, other=0).to(tl.int64)
    request = tl.where(request < 0, request + history_rows, request)
    valid_request = live & (request >= 0) & (request < history_rows)
    request = tl.where(valid_request, request, 0)
    end = tl.load(computed_lengths + request * lengths_stride, mask=valid_request, other=0).to(tl.int64)
    position = end + columns - context_width
    in_history = valid_request & (position >= 0) & (position < history_columns)
    safe_position = tl.where(in_history, position, 0)
    tokens = tl.load(history + request * history_stride + safe_position, mask=in_history, other=eos_token)
    output_row = tl.where(valid, rows, 0)
    tl.store(context + output_row * context_stride + columns, tokens, mask=valid)


def prepare_ngram_context(
    context: torch.Tensor,
    request_indices: torch.Tensor,
    computed_lengths: torch.Tensor,
    history: torch.Tensor,
    live_requests: int,
    eos_token: int,
) -> torch.Tensor:
    """Fill the fixed-address context in place; return the same tensor.

    Values come from the current GPU computed lengths, including rollback.
    Only live rows read request state; unused capacity and negative history
    positions receive EOS. No host tensor reads or temporary device tensors.
    """
    if context.ndim != 2 or history.ndim != 2 or request_indices.ndim != 1 or computed_lengths.ndim != 1:
        raise ValueError("ngram context expects 2-D context/history and 1-D request indices/lengths")
    if context.stride(1) != 1 or history.stride(1) != 1:
        raise ValueError("ngram context/history must have contiguous inner dimensions")
    if not 0 <= live_requests <= min(context.shape[0], request_indices.shape[0]):
        raise ValueError("live request count exceeds context/index capacity")
    if history.shape[0] > computed_lengths.numel():
        raise ValueError("computed length capacity is smaller than history request capacity")
    if any(t.device != context.device for t in (history, request_indices, computed_lengths)):
        raise ValueError("ngram preparation inputs must be on the same device")
    if history.numel() == 0 or request_indices.numel() == 0:
        if live_requests:
            raise ValueError("live requests require nonempty token history and request indices")
        context.fill_(eos_token)
        return context
    from vllm_ascend.ops.single_token_ngram import maybe_native_ngram_context

    if maybe_native_ngram_context(context,request_indices,computed_lengths,history,live_requests,eos_token):
        return context
    if context.numel():
        _prepare_ngram_context_kernel[(triton.cdiv(context.numel(), 128),)](
            context, request_indices, computed_lengths, history, live_requests,
            context.shape[0], context.shape[1], context.stride(0), request_indices.stride(0),
            computed_lengths.stride(0), history.stride(0), history.shape[1], history.shape[0], eos_token,
            BLOCK=128,
        )
    return context
