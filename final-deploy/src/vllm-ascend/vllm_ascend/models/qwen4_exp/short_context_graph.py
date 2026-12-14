# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
"""CPU admission for a B1 graph whose QSA kernels cover at most 32K tokens."""

from __future__ import annotations

from numbers import Integral
from typing import Any

import numpy as np

SHORT_CONTEXT_LIMIT = 32768


def short_context_b1_enabled(config: Any, ascend_config: Any) -> bool:
    """Scope the restricted graph to the existing ordinary-decode native paths."""
    from vllm.config.compilation import CUDAGraphMode

    parallel = config.parallel_config
    sizes = config.compilation_config.decode_cudagraph_capture_request_sizes or ()
    return (
        config.speculative_config is None
        and config.lora_config is None
        and config.kv_transfer_config is None
        and parallel.tensor_parallel_size == 2
        and parallel.prefill_context_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
        and parallel.pipeline_parallel_size == 1
        and parallel.data_parallel_size == 1
        and not ascend_config.sparse_kv_offload_config.enabled
        and config.compilation_config.cudagraph_mode in (
            CUDAGraphMode.FULL_DECODE_ONLY, CUDAGraphMode.FULL_AND_PIECEWISE,
        )
        and 1 in sizes
        and config.model_config.max_model_len > SHORT_CONTEXT_LIMIT
        and getattr(ascend_config, "enable_single_token_indexer", False) is True
        and getattr(ascend_config, "enable_native_qsa", False) is True
        and getattr(ascend_config, "enable_native_qsa_selection", False) is True
        and getattr(ascend_config, "enable_native_gbsa", False) is True
    )


def _one_cpu_integer(values: Any) -> int | None:
    # Only numpy host metadata is accepted; int(Tensor) could synchronize an NPU.
    if not isinstance(values, np.ndarray) or values.shape != (1,) or values.dtype.kind not in "iu":
        return None
    return int(values[0])


def _false_cpu_flag(values: Any) -> bool:
    return (
        values is None
        or isinstance(values, np.ndarray)
        and values.shape == (1,)
        and values.dtype.kind == "b"
        and not bool(values[0])
    )


def short_context_dispatch_admitted(
    batch_state: Any, req_states: Any, *, dummy_run: bool, context_len: int,
    num_reqs: int, num_tokens: int, uniform_token_count: int | None,
    max_query_len: int | None,
) -> bool:
    """Prove the future InputBatch CPU upper bound before graph dispatch."""
    if (num_reqs, num_tokens, uniform_token_count, max_query_len) != (1, 1, 1, 1):
        return False
    if dummy_run:
        return (
            isinstance(context_len, Integral) and not isinstance(context_len, bool)
            and 0 <= int(context_len) < SHORT_CONTEXT_LIMIT
        )
    if (
        batch_state is None
        or getattr(batch_state, "has_prefill", True)
        or not getattr(batch_state, "decode_graph_eligible", False)
        or not _false_cpu_flag(getattr(batch_state, "is_prefilling_np", None))
        or not _false_cpu_flag(getattr(batch_state, "prefill_runs_as_decode_np", None))
        or getattr(batch_state, "num_tokens", None) != 1
        or _one_cpu_integer(getattr(batch_state, "num_scheduled_tokens", None)) != 1
    ):
        return False
    drafts = getattr(batch_state, "num_draft_tokens_np", None)
    if drafts is not None and _one_cpu_integer(drafts) != 0:
        return False
    index = _one_cpu_integer(getattr(batch_state, "idx_mapping_np", None))
    computed = getattr(req_states, "num_computed_tokens_np", None)
    if (
        index is None or index < 0 or not isinstance(computed, np.ndarray)
        or computed.ndim != 1 or computed.dtype.kind not in "iu" or index >= computed.size
    ):
        return False
    # Match GPUModelRunner.prepare_inputs' conservative CPU upper bound,
    # including the current query token. Convert before addition to avoid wrap.
    return 0 <= int(computed[index]) < SHORT_CONTEXT_LIMIT


def short_context_prepared_admitted(batch: Any, *, for_capture: bool) -> bool:
    """Recheck the exact CPU geometry used to build attention metadata."""
    if (
        batch is None
        or (getattr(batch, "num_reqs", None), getattr(batch, "num_reqs_after_padding", None),
            getattr(batch, "num_tokens", None), getattr(batch, "num_tokens_after_padding", None)) != (1, 1, 1, 1)
        or getattr(batch, "num_draft_tokens", None) != 0
        or getattr(batch, "has_prefill", True)
        or not getattr(batch, "decode_graph_eligible", False)
        or getattr(batch, "pcp", None) is not None
        or getattr(batch, "dcp_local_seq_lens", None) is not None
        or getattr(batch, "fast_prefill", None) is not None
        or getattr(batch, "max_query_len", None) not in (None, 1)
        or not _false_cpu_flag(getattr(batch, "is_prefilling_np", None))
        or not _false_cpu_flag(getattr(batch, "prefill_runs_as_decode_np", None))
        or _one_cpu_integer(getattr(batch, "num_scheduled_tokens", None)) != 1
    ):
        return False
    offsets = getattr(batch, "query_start_loc_np", None)
    if (
        not isinstance(offsets, np.ndarray) or offsets.shape != (2,)
        or offsets.dtype.kind not in "iu" or tuple(offsets) != (0, 1)
    ):
        return False
    seq_lens = getattr(batch, "seq_lens_np", None)
    # Runtime Ascend batches retain the max_num_reqs CPU backing array;
    # make_dummy instead returns its live prefix. Inspect only the live row.
    if not isinstance(seq_lens, np.ndarray) or seq_lens.ndim != 1 or seq_lens.size < 1:
        return False
    upper_bound = _one_cpu_integer(seq_lens[:1])
    if upper_bound is None or not 0 < upper_bound <= SHORT_CONTEXT_LIMIT:
        return False
    # set_dummy_context updates the upstream CPU upper-bound tensor, while
    # Ascend's additional seq_lens_np view can still hold the initial q=1.
    cpu_bound = getattr(batch, "seq_lens_cpu_upper_bound", None)
    if cpu_bound is None or getattr(getattr(cpu_bound, "device", None), "type", None) != "cpu":
        return False
    official_bound = _one_cpu_integer(cpu_bound.numpy())
    if official_bound is None or not 0 < official_bound <= SHORT_CONTEXT_LIMIT:
        return False
    upper_bound = max(upper_bound, official_bound)
    # for_capture is deliberately not a geometry bypass. Upstream builds FULL
    # captures with mode NONE and a dummy batch, also in profile-only captures.
    if for_capture:
        return True
    computed = _one_cpu_integer(getattr(batch, "num_computed_tokens_np", None))
    return computed is not None and 0 <= computed < upper_bound
