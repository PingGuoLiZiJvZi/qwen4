# SPDX-License-Identifier: Apache-2.0
"""CPU admission for a bounded B1 graph inside an otherwise 1M Qwen4 service.

The runner must exclude long requests before selecting this graph. This module
never reads NPU tensor values, changes real lengths, or authorizes replay from
metadata alone. Importing it does not initialize torch/NPU or native libraries.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from numbers import Integral
from typing import Any, Iterator

SHORT_CONTEXT_MAX_SEQ_LEN = 32768
SHORT_CONTEXT_TABLE_COLUMNS = 260
SHORT_CONTEXT_DOMAIN_TAG = "qwen4-b1-context-le32768-v1"


@dataclass(frozen=True)
class ShortContextDecodeDomain:
    """A step-local proof produced from trusted CPU ordinary-decode metadata."""

    total_sequence_length: int
    for_capture: bool

    @property
    def cache_key(self) -> str:
        # Actual length is dynamic; graph identity is the fixed supported bound.
        return SHORT_CONTEXT_DOMAIN_TAG


_ACTIVE_DOMAIN: ContextVar[ShortContextDecodeDomain | None] = ContextVar(
    "qwen4_short_context_decode_domain", default=None,
)


def _cpu_integer_prefix(values: Any, count: int) -> tuple[int, ...] | None:
    """Accept CPU Python/NumPy integers, never torch/device-backed scalars."""
    if not isinstance(values, (tuple, list)):
        if type(values).__module__.split(".", 1)[0] != "numpy":
            return None
        if getattr(values, "ndim", None) != 1:
            return None
    if len(values) < count:
        return None
    result = []
    for value in values[:count]:
        if isinstance(value, bool) or not isinstance(value, Integral):
            return None
        result.append(int(value))
    return tuple(result)


def _cpu_boolean_prefix(values: Any, count: int) -> tuple[bool, ...] | None:
    if not isinstance(values, (tuple, list)):
        if type(values).__module__.split(".", 1)[0] != "numpy" or getattr(values, "ndim", None) != 1:
            return None
    if len(values) < count:
        return None
    result = []
    for value in values[:count]:
        is_numpy_bool = type(value).__module__ == "numpy" and type(value).__name__ in ("bool_", "bool")
        if type(value) is not bool and not is_numpy_bool:
            return None
        result.append(bool(value))
    return tuple(result)


def short_context_length_is_safe(seq_lens_np: Any, *, num_reqs: int = 1) -> bool:
    """Use a CPU total-length bound including the token scheduled this step.

    This is only the early dispatch length predicate. It does not establish
    no-MTP, no-prefill, or physical-B1 admission; the runner owns those checks.
    """
    lengths = _cpu_integer_prefix(seq_lens_np, 1) if num_reqs == 1 else None
    return bool(lengths is not None and 1 <= lengths[0] <= SHORT_CONTEXT_MAX_SEQ_LEN)


def short_context_decode_domain(
    batch: Any, config: Any, *, for_capture: bool = False,
) -> ShortContextDecodeDomain | None:
    """Prove the exact ordinary B1 graph domain from CPU batch/config fields.

    Capture uses the existing q1 dummy (actual CPU/device length one). No
    synthetic 1M length is silently clamped. A missing/untrusted CPU bound is a
    rejection, even when the current device sequence might happen to be short.
    """
    parallel = config.parallel_config
    if (
        config.speculative_config is not None
        or getattr(config, "lora_config", None) is not None
        or getattr(config, "kv_transfer_config", None) is not None
        or parallel.tensor_parallel_size != 2
        or any(getattr(parallel, name, None) != 1 for name in (
            "prefill_context_parallel_size", "decode_context_parallel_size",
            "pipeline_parallel_size", "data_parallel_size",
        ))
        or bool(getattr(batch, "is_dummy", False)) != bool(for_capture)
        or batch.has_prefill or not batch.decode_graph_eligible
        or batch.num_reqs != 1 or batch.num_reqs_after_padding != 1
        or batch.num_tokens != 1 or batch.num_tokens_after_padding != 1
        or batch.num_draft_tokens != 0
        or batch.pcp is not None or batch.dcp_local_seq_lens is not None
        or batch.max_query_len not in (None, 1)
        or _cpu_integer_prefix(batch.query_start_loc_np, 2) != (0, 1)
        or _cpu_integer_prefix(batch.num_scheduled_tokens, 1) != (1,)
        or not short_context_length_is_safe(batch.seq_lens_np)
    ):
        return None
    phases = getattr(batch, "is_prefilling_np", None)
    if _cpu_boolean_prefix(phases, 1) != (False,):
        return None
    prompt_tail = getattr(batch, "prefill_runs_as_decode_np", None)
    if prompt_tail is not None and _cpu_boolean_prefix(prompt_tail, 1) != (False,):
        return None
    drafts = getattr(batch, "num_draft_tokens_per_req", None)
    if drafts is not None and _cpu_integer_prefix(drafts, 1) != (0,):
        return None
    lengths = _cpu_integer_prefix(batch.seq_lens_np, 1)
    assert lengths is not None
    return ShortContextDecodeDomain(lengths[0], bool(for_capture))


@contextmanager
def short_context_decode_scope(
    domain: ShortContextDecodeDomain | None,
) -> Iterator[None]:
    """Scope the complete preparation transaction, including child replay."""
    if domain is not None and (
        not isinstance(domain, ShortContextDecodeDomain)
        or isinstance(domain.total_sequence_length, bool)
        or not isinstance(domain.total_sequence_length, Integral)
        or not 1 <= domain.total_sequence_length <= SHORT_CONTEXT_MAX_SEQ_LEN
    ):
        raise ValueError("A bounded B1 scope needs a valid CPU decode domain")
    token = _ACTIVE_DOMAIN.set(domain)
    try:
        yield
    finally:
        _ACTIVE_DOMAIN.reset(token)


def short_context_decode_active() -> bool:
    return _ACTIVE_DOMAIN.get() is not None


def canonical_short_context_page_table(table: Any) -> Any:
    """Alias the first260 IDs of a one-row unit-column-stride INT32 table.

    This is a metadata-only zero-copy view: it retains the original pointer and
    storage offset. A wider original row stride is irrelevant for one row, but
    the final view is canonical [260,1] for the old CANN/native descriptor ABI.
    Calling this function alone does not prove any context-length bound.
    """
    if (
        table.ndim != 2 or tuple(table.shape[:1]) != (1,)
        or table.shape[1] < SHORT_CONTEXT_TABLE_COLUMNS or table.stride(1) != 1
        or table.stride(0) <= 0
    ):
        raise ValueError("Short-context QSA requires one dense table row with at least260 columns")
    return table[0, :SHORT_CONTEXT_TABLE_COLUMNS].view(1, SHORT_CONTEXT_TABLE_COLUMNS)


def bounded_qsa_page_table(table: Any) -> Any:
    """Use the same bounded table contract for common build and table updates."""
    if not short_context_decode_active():
        return table
    import torch
    import torch_npu

    if table.device.type != "npu" or table.dtype != torch.int32 or torch_npu.get_npu_format(table) not in (0, 2):
        raise RuntimeError("Bounded B1 QSA table must be plain NPU INT32 storage")
    return canonical_short_context_page_table(table)


def bounded_qsa_common_metadata(common: Any, *, role: str) -> Any:
    """Copy only main/compressed common metadata inside an admitted scope.

    Raw ring metadata must retain its complete original contract. Original
    common metadata and device lengths/page IDs are never mutated.
    """
    if role not in ("main", "compressed", "raw"):
        raise ValueError(f"Unknown QSA metadata role: {role}")
    domain = _ACTIVE_DOMAIN.get()
    if domain is None or role == "raw":
        return common
    import torch
    import torch_npu

    table = common.block_table_tensor
    tensors = (table, common.seq_lens, common.query_start_loc, common.slot_mapping)
    starts = common.query_start_loc_cpu
    valid = (
        common.num_reqs == common.num_actual_tokens == common.max_query_len == 1
        and getattr(common, "pcp_context", None) is None
        and starts.device.type == "cpu" and tuple(starts.shape) == (2,)
        and starts.tolist() == [0, 1]
        and tuple(common.seq_lens.shape) == (1,)
        and tuple(common.query_start_loc.shape) == (2,)
        and tuple(common.slot_mapping.shape) == (1,)
        and table.dtype == common.seq_lens.dtype == common.query_start_loc.dtype == torch.int32
        and common.slot_mapping.dtype in (torch.int32, torch.int64)
        and table.device.type == "npu"
        and all(t.device == table.device and torch_npu.get_npu_format(t) in (0, 2) for t in tensors)
    )
    phases = getattr(common, "is_prefilling", None)
    if phases is not None:
        valid = valid and phases.device.type == "cpu" and tuple(phases.shape) == (1,) and not bool(phases.tolist()[0])
    # Check an available host mirror too. It must be the same trusted total as
    # the admission proof, never a CPU stale lower bound under speculation.
    host_lengths = getattr(common, "seq_lens_cpu", None)
    if host_lengths is not None:
        valid = valid and host_lengths.device.type == "cpu" and tuple(host_lengths.shape) == (1,)
        if valid:
            valid = host_lengths.tolist() == [domain.total_sequence_length]
    if not valid:
        raise RuntimeError("Bounded B1 graph received incompatible QSA common metadata before capture/replay")
    view = bounded_qsa_page_table(table)
    return common.replace(max_seq_len=SHORT_CONTEXT_MAX_SEQ_LEN, block_table_tensor=view)


def mark_short_context_metadata(metadata: Any) -> Any:
    """Expose fixed domain identity to graph caches without storing live proof."""
    if short_context_decode_active():
        metadata.qsa_short_context_domain = SHORT_CONTEXT_DOMAIN_TAG
    return metadata


def single_token_indexer_metadata_supported(layer: Any, metadata: Any) -> bool:
    """Match the available scorer domain before omitting original LI tiling.

    Query values do not exist yet in preparation. The loaded BF16 indexer and
    cache layouts establish their fixed ABI; the opaque forward still retains
    its complete runtime validation and fallback for unexpected query layouts.
    """
    indexer = layer.indexer
    limit = getattr(metadata, "max_seq_len", None)
    if not (
        getattr(indexer, "_ascend_single_token_indexer", False)
        and type(limit) is int and 0 < limit <= SHORT_CONTEXT_MAX_SEQ_LEN
        and metadata.num_actual_tokens == 1
        and getattr(metadata, "num_prefills", None) == 0
        and getattr(metadata, "num_decodes", None) == 1
        and getattr(metadata, "num_decode_tokens", None) == 1
        and getattr(metadata, "max_query_len", None) == 1
        and getattr(metadata, "pcp_context", None) is None
        and getattr(indexer, "index_n_heads", None) == 4
        and getattr(indexer, "index_kv_heads", None) == 1
        and getattr(indexer, "index_head_dim", None) == 128
        and getattr(indexer, "compress_ratio", None) == 4
        and getattr(indexer, "token_topk", None) == 2048
    ):
        return False
    import torch
    import torch_npu

    cache = getattr(getattr(indexer, "compressed_key_cache", None), "kv_cache", None)
    table, lengths = metadata.block_table, metadata.seq_lens
    if cache is None:
        return False
    return bool(
        getattr(indexer, "indexer_dtype", None) == torch.bfloat16
        and cache.dtype == torch.bfloat16 and cache.ndim == 4
        and tuple(cache.shape[1:]) == (32, 1, 128) and cache.shape[0] > 0
        and cache.stride(0) >= 4096 and cache.stride(1) == 128 and cache.stride(3) == 1
        and tuple(lengths.shape) == (1,) and lengths.dtype == torch.int32 and lengths.is_contiguous()
        and table.ndim == 2 and table.shape[0] == 1 and table.stride(1) == 1
        and table.shape[1] * 128 >= limit
        and table.dtype == torch.int32 and cache.device.type == "npu"
        and all(t.device == cache.device and torch_npu.get_npu_format(t) in (0, 2)
                for t in (cache, table, lengths))
    )
