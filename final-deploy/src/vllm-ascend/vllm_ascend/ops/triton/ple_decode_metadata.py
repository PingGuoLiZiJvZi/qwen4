# SPDX-License-Identifier: Apache-2.0
"""Prepare graph-stable single-request PLE decode state in one launch."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _prepare_ple_decode_metadata_kernel(
    table, lengths, query, states, initial,
    TABLE_COLUMN_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    PREFIX_CACHING: tl.constexpr,
):
    length = tl.load(lengths)
    column = tl.maximum((length - 1) // BLOCK_SIZE, 0) if PREFIX_CACHING else 0
    state = tl.load(table + column * TABLE_COLUMN_STRIDE)
    query_length = tl.load(query + 1) - tl.load(query)
    tl.store(states, state)
    tl.store(initial, length > query_length)


def prepare_ple_decode_metadata(
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_states: torch.Tensor,
    block_size: int,
    prefix_caching: bool,
) -> None:
    """Write one INT32 state slot and BOOL initial-state flag in place.

    The owning builder validates a single unpadded decode row. Inputs reside
    on the same NPU, lengths/query are contiguous INT32, and the block table
    may have a strided column view. Output buffers are retained by the builder
    across model graph capture and replay. There is no host synchronization.
    """
    _prepare_ple_decode_metadata_kernel[(1,)](
        block_table, seq_lens, query_start_loc, state_indices, has_initial_states,
        block_table.stride(1), block_size, prefix_caching, num_warps=1,
    )
