"""Borrow the worker's registered BF16 Engram table for both decode kernels."""
from typing import NamedTuple

import torch


class EngramPointers(NamedTuple):
    ptrs: torch.Tensor
    start: int
    end: int


def pointers_for(embedding):
    """Bind the ETP-local AscendPLEHostEmbedding while vLLM owns its mapping."""
    from vllm_ascend.models.deepseek_v41.engram.npu import CHUNK_ROWS

    table = getattr(embedding, "_host_table", None)
    if table is None or table.tensor is None or table.ptrs is None:
        raise ValueError("Mega decode requires an active vLLM host Engram table")
    shard = embedding.shard_indices
    start, end = shard.org_vocab_start_index, shard.org_vocab_end_index
    data, ptrs = table.tensor, table.ptrs
    if (embedding.tp_size != 2 or CHUNK_ROWS != 1 << 22 or not 0 <= start < end
            or data.dtype != torch.bfloat16 or data.ndim != 2 or data.size(1) != 128
            or data.size(0) < end - start or not data.is_contiguous()
            or ptrs.dtype != torch.int64 or not ptrs.is_contiguous()
            or ptrs.shape != ((data.size(0) + CHUNK_ROWS - 1) // CHUNK_ROWS,)):
        raise ValueError("expected TP2 BF16 Engram shards with 128 columns and 4M-row chunks")
    return EngramPointers(ptrs, start, end)
