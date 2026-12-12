# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#
"""CANN Torch LightningIndexerV2 adapter for Qwen3.8 QSA."""

from __future__ import annotations

from typing import Protocol

import torch

from vllm_ascend.ops.li_metadata_diagnostic import (
    LI_METADATA_DIAGNOSTIC_ENABLED, run_li_metadata_with_diagnostic,
)
from vllm.utils.torch_utils import canonicalize_singleton_dim_strides

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.models.qwen4_exp.capabilities import use_qsa_hotpath
from vllm_ascend.ops.triton.qwen4_exp.decode_indexer import (
    single_token_indexer as select_single_token_groups,
    supports_single_token_indexer,
)
from vllm_ascend.ops.triton.qwen4_exp.lightning_v2_prepare import prepare_qsa_lightning_v2_inputs
from vllm_ascend.ops.triton.qwen4_exp.qsa import pack_qsa_group_indices_npu

_HEAD_DIM = 128


class QSAIndexerMetadataProtocol(Protocol):
    """Metadata fields consumed by the Ascend sparse QSA implementation."""

    num_actual_tokens: int
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    token_to_req: torch.Tensor
    logical_positions: torch.Tensor
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor


def qsa_select_paged_tokens_lightning_v2(
    query: torch.Tensor,
    compressed_key_cache: torch.Tensor,
    attn_metadata: QSAIndexerMetadataProtocol,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
    *,
    single_token_indexer: bool = False,
    return_prepared_selection: bool = False,
    main_key: torch.Tensor | None = None,
    main_value: torch.Tensor | None = None,
    main_key_cache: torch.Tensor | None = None,
    main_value_cache: torch.Tensor | None = None,
    main_slot_mapping: torch.Tensor | None = None,
    main_source_row_map: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    """Select QSA groups with native request-batched LightningIndexerV2.

    Preserve the original request batch and page table.
    The QSA producer must provide packed, contiguous query suffixes: local row i
    of request r has logical position seq_lens[r] - query_len[r] + i. The upstream
    QSA builder establishes this relationship. Request boundaries start at zero
    and their final live boundary equals the number of live query rows. Positions
    and token_to_req must describe those same rows; arbitrary reordering is not
    supported. These are value-level preconditions, not host tensor reads here.

    Keep padded request capacity and derive the active ranges from device
    query boundaries. Clamp boundaries to the supplied query rows so padded
    requests have zero query length when the caller trims the query tensor.
    Generate the Liv2 schedule from the same boundaries used by the kernel.

    A3 uses a compact INT32 output buffer. Other profiles preserve the
    established wide layout and clear unused columns before packing. Later MTP
    steps continue to reuse the buffer without invoking selection.
    """
    # CANN checks even singleton-axis strides strictly. Cache views may have
    # an arbitrary stride on the size-one head axis; normalize metadata only,
    # preserving storage, storage offset and the physical stride between pages.
    compressed_key_cache = canonicalize_singleton_dim_strides(compressed_key_cache)
    # Request counts and packing buffers follow the QSA builder contract.
    # Leave operator input and tiling validation to the upstream implementation.
    rows = query.shape[0]
    requests = attn_metadata.seq_lens.shape[0]
    hotpath = use_qsa_hotpath()
    packed_width = token_topk // compress_ratio + compress_ratio - 1
    output_width = packed_width if hotpath else token_topk + compress_ratio - 1
    if out is None:
        out = torch.empty((rows, output_width), dtype=torch.int32, device=query.device)
    elif out.ndim != 2 or out.shape[0] < rows or out.shape[1] != output_width:
        raise ValueError("QSA selection output does not match the hardware buffer layout")
    if not rows:
        return (out, None) if return_prepared_selection else out

    # Register CANN Torch operators lazily in the executing worker.
    import cann_ops_transformer  # noqa: F401

    # Metadata uses original-token lengths. Only request-sized arrays are
    # materialized; there is no token-wise length or page-table gather.
    lengths = attn_metadata.seq_lens[:requests]
    compressed_lengths = getattr(attn_metadata, "qsa_compressed_lengths", None)
    residual_lengths = getattr(attn_metadata, "qsa_residual_lengths", None)
    cu_seqlens_q = getattr(attn_metadata, "qsa_cu_seqlens_q", None)
    prepared_rows = int(getattr(attn_metadata, "qsa_num_live_tokens", attn_metadata.num_actual_tokens))
    weights = getattr(attn_metadata, "qsa_score_weights", None)
    if (
        compressed_lengths is None
        or residual_lengths is None
        or cu_seqlens_q is None
        or weights is None
        or rows != prepared_rows
        or weights.shape[1] < query.shape[1]
    ):
        weights, cu_seqlens_q, compressed_lengths, residual_lengths = prepare_qsa_lightning_v2_inputs(
            query, lengths, attn_metadata.query_start_loc, compress_ratio
        )
    else:
        compressed_lengths = compressed_lengths[:requests]
        residual_lengths = residual_lengths[:requests]
        cu_seqlens_q = cu_seqlens_q[: requests + 1]
        weights = weights[:rows, : query.shape[1]]
    common = dict(
        cu_seqlens_q=cu_seqlens_q,
        seqused_k=compressed_lengths,
        cmp_residual_k=residual_lengths,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=compress_ratio,
    )
    block_topk = token_topk // compress_ratio
    max_seq_len = getattr(attn_metadata, "max_seq_len", None)
    if (return_prepared_selection and not hotpath and main_key is None
            and single_token_indexer and requests == 1 and rows == prepared_rows
            and compress_ratio == 4 and block_topk == 512):
        from vllm_ascend.ops.qsa_selection import maybe_native_qsa_selection

        prepared_selection = maybe_native_qsa_selection(
            query, compressed_key_cache, weights, attn_metadata.block_table,
            lengths, attn_metadata.logical_positions[:rows],
            attn_metadata.token_to_req[:rows], max_seq_len, out,
        )
        if prepared_selection is not None:
            return out, prepared_selection
    if (
        single_token_indexer and requests == 1
        and compress_ratio == 4 and block_topk == 512
        and rows == prepared_rows
        and supports_single_token_indexer(
            query, compressed_key_cache, weights, attn_metadata.block_table,
            lengths, max_seq_len,
        )
    ):
        groups = select_single_token_groups(
            query, compressed_key_cache, weights, attn_metadata.block_table,
            lengths, max_seq_len,
        ).unsqueeze(1)
    else:
        # Only native LI consumes this schedule. The custom selector uses
        # device lengths directly and must not launch an unused AICPU tiler.
        # A deferred or trimmed native fallback regenerates its own schedule.
        metadata = getattr(attn_metadata, "qsa_lightning_v2_metadata", None)
        if metadata is None or rows != prepared_rows:
            if LI_METADATA_DIAGNOSTIC_ENABLED:
                metadata = run_li_metadata_with_diagnostic(
                    torch.ops.cann_ops_transformer.lightning_indexer_metadata,
                    query.shape[1], 1, _HEAD_DIM, block_topk,
                    diagnostic_site="lightning_indexer:forward_fallback",
                    diagnostic_metadata=attn_metadata, diagnostic_rows=rows,
                    diagnostic_requests=requests, diagnostic_source_seq=lengths,
                    diagnostic_source_cu=attn_metadata.query_start_loc[: requests + 1],
                    batch_size=requests, **common,
                )
            else:
                metadata = torch.ops.cann_ops_transformer.lightning_indexer_metadata(
                    query.shape[1], 1, _HEAD_DIM, block_topk,
                    batch_size=requests, **common,
                )
        groups, _ = torch.ops.cann_ops_transformer.lightning_indexer(
            query,
            compressed_key_cache,
            weights,
            block_topk,
            block_table=attn_metadata.block_table[:requests],
            metadata=metadata,
            return_value=0,
            **common,
        )
    if (
        get_ascend_config().enable_independent_qsa_selection_tail
        and return_prepared_selection and not hotpath and main_key is None
        and rows == requests == prepared_rows and rows in (2, 4, 8)
        and compress_ratio == 4 and block_topk == 512
    ):
        from vllm_ascend.ops.independent_qsa_selection_tail import maybe_independent_qsa_selection_tail

        prepared_selection = maybe_independent_qsa_selection_tail(
            query, groups.squeeze(1), attn_metadata.logical_positions[:rows], lengths,
            attn_metadata.token_to_req[:rows], max_seq_len, out, attn_metadata, cu_seqlens_q,
        )
        if prepared_selection is not None:
            return out, prepared_selection
    if (
        get_ascend_config().enable_small_query_selection_tail
        and return_prepared_selection and not hotpath and main_key is None
        and requests == 1 and rows == prepared_rows == 3
        and compress_ratio == 4 and block_topk == 512
    ):
        from vllm_ascend.ops.small_query_selection_tail import maybe_small_query_selection_tail

        prepared_selection = maybe_small_query_selection_tail(
            query, groups.squeeze(1), attn_metadata.logical_positions[:rows], lengths,
            attn_metadata.token_to_req[:rows], max_seq_len, out,
        )
        if prepared_selection is not None:
            return out, prepared_selection
    if not hotpath:
        out.fill_(-1)
    pack_args = (
        groups.squeeze(1),
        attn_metadata.logical_positions[:rows],
        lengths,
        attn_metadata.token_to_req[:rows],
        compress_ratio,
        token_topk,
        out[:rows, :packed_width],
    )
    if main_key is None or not hotpath:
        pack_qsa_group_indices_npu(*pack_args)
    else:
        pack_qsa_group_indices_npu(
            *pack_args,
            key=main_key,
            value=main_value,
            key_cache=main_key_cache,
            value_cache=main_value_cache,
            slot_mapping=main_slot_mapping,
            source_row_map=main_source_row_map,
        )
    return (out, None) if return_prepared_selection else out
