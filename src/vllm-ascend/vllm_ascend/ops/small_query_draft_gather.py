# SPDX-License-Identifier: Apache-2.0
"""Official dispatcher entry with an opt-in, preinitialized Tensor queue owner."""
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable
import torch
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled as _original
from vllm_ascend.ops.small_query_queue import get_small_query_queue_bridge


@dataclass(frozen=True)
class _OriginalGather:
    # Instance-owned reference survives the official dispatcher's module identity sweep.
    function: Callable


_ORIGINAL = _OriginalGather(_original)
del _original


class _GatherState:
    def __init__(self):
        self.engine = None


@lru_cache(maxsize=8)
def _gather_state(device: torch.device) -> _GatherState:
    # Set once during runner initialization. No Tensor allocation or NPU call on cache miss.
    return _GatherState()


def initialize_small_query_draft_gather(device: torch.device, enabled: bool):
    state = _gather_state(torch.device(device))
    state.engine = None
    if enabled:
        engine = get_small_query_queue_bridge(torch.device(device))
        engine.warmup()
        if engine.supported:
            state.engine = engine
    return state.engine


def gather_draft_sampled(input_ids: torch.Tensor, positions: torch.Tensor,
                         logits_indices: torch.Tensor, expanded_idx_mapping: torch.Tensor,
                         expanded_local_pos: torch.Tensor, prefill_len: torch.Tensor
                         ) -> tuple[torch.Tensor, torch.Tensor]:
    args = (input_ids, positions, logits_indices, expanded_idx_mapping, expanded_local_pos, prefill_len)
    engine = _gather_state(input_ids.device).engine
    if engine is not None and engine.supports_gather(*args):
        return engine.gather(*args)
    return _ORIGINAL.function(*args)
