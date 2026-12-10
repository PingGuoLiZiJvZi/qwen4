# SPDX-License-Identifier: Apache-2.0
"""Capture the complete preparation of an ordinary one-token decode suffix."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)
_MAX_INPUT_LAYOUTS = 2


def _view_key(tensor: torch.Tensor) -> tuple:
    return (
        tensor.untyped_storage().data_ptr(), tensor.storage_offset(),
        tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype, tensor.device,
    )


def single_decode_inputs(batch, block_tables, slot_mappings):
    """Return exact input-view identity, never host-read dynamic NPU values."""
    if not (
        not batch.is_dummy and not batch.has_prefill and batch.decode_graph_eligible
        and batch.num_reqs == batch.num_reqs_after_padding == 1
        and batch.num_tokens == batch.num_tokens_after_padding == 1
        and batch.num_draft_tokens == 0 and batch.pcp is None
        and batch.dcp_local_seq_lens is None
        and batch.max_query_len in (None, 1)
        and tuple(batch.query_start_loc_np[:2]) == (0, 1)
        and not bool(batch.is_prefilling_np[0])
        and int(batch.num_scheduled_tokens[0]) == 1
        and int(batch.seq_lens_np[0]) > 1
        and (batch.prefill_runs_as_decode_np is None or not bool(batch.prefill_runs_as_decode_np[0]))
    ):
        return None
    # idx_mapping is freshly allocated each token but the admitted ordinary
    # prepare_attn path reads it only for speculative accepted-token gathers.
    # Speculation is excluded by the owner, so it is not an input of this graph.
    inputs = (*block_tables, slot_mappings, batch.seq_lens, batch.query_start_loc,
              batch.positions)
    if not inputs or any(tensor.device.type != "npu" for tensor in inputs):
        return None
    return (tuple(_view_key(tensor) for tensor in inputs), batch.attn_state), inputs


@dataclass
class _PreparedGraph:
    key: tuple
    graph: Any
    metadata: dict[str, Any]
    inputs: tuple[torch.Tensor, ...]
    generation: int


class SingleTokenMetadataGraph:
    """Own up to two graphs; invalidate host classification after other layouts.

    The caller proves no speculative/parallel/connector side effects and
    restores its attn_metadata binding. Dynamic GPU fields are rewritten on
    every replay by the original builders. Input owners stay alive with the
    graph; address, offset, shape or stride changes require a new capture.
    """

    def __init__(self):
        self.entry: _PreparedGraph | None = None
        self.entries: dict[tuple, _PreparedGraph] = {}
        self.valid = False
        self.generation = 0
        self.layouts: set[tuple] = set()
        self.logged = False
        self.layout_limit_logged = False

    def invalidate(self):
        # Do not reset an existing graph during somebody else's capture.
        self.valid = False
        self.generation += 1

    def run(self, key: tuple, inputs: tuple, build: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        existing = self.entries.get(key)
        if existing is not None and existing.generation == self.generation:
            self.entry = existing
            self.valid = True
            existing.graph.replay()
            return existing.metadata
        if key not in self.layouts and len(self.layouts) >= _MAX_INPUT_LAYOUTS:
            self.invalidate()
            if not self.layout_limit_logged:
                logger.info("Single-token metadata input views exceeded capture limit; using normal preparation.")
                self.layout_limit_logged = True
            return build()
        self.layouts.add(key)
        # Warm kernels and populate persistent builder outputs before capture.
        build()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, auto_dispatch_capture=True):
            metadata = build()
        previous = self.entries.get(key)
        self.entry = _PreparedGraph(key, graph, metadata, inputs, self.generation)
        self.entries[key] = self.entry
        self.valid = True
        if previous is not None:
            previous.graph.reset()
        graph.replay()
        if not self.logged:
            logger.info("Captured complete single-token Qwen4 metadata preparation.")
            self.logged = True
        return metadata
