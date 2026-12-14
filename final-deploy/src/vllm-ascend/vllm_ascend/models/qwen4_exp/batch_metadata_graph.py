# SPDX-License-Identifier: Apache-2.0
"""Candidate full metadata replay for unpadded ordinary B2/B4/B8 decode.

Deployment-only prototype. No production module imports this candidate yet.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .decode_metadata_graph import SingleTokenMetadataGraph, _view_key, logger
from .mtp_metadata_graph import _group_owner, _target_builders

_BATCHES = (2, 4, 8)


def _cpu_prefix(value: Any, count: int, kind: str) -> np.ndarray | None:
    if not isinstance(value, np.ndarray) or value.ndim != 1 or value.size < count:
        return None
    if value.dtype.kind not in kind:
        return None
    return value[:count]


def ordinary_batch_rows(batch: Any) -> int | None:
    """Prove fixed host classification without reading any device value."""
    rows = getattr(batch, 'num_reqs', None)
    if not (
        type(rows) is int and rows in _BATCHES
        and not getattr(batch, 'is_dummy', True)
        and not getattr(batch, 'has_prefill', True)
        and getattr(batch, 'decode_graph_eligible', False)
        and getattr(batch, 'num_reqs_after_padding', None) == rows
        and getattr(batch, 'num_tokens', None) == rows
        and getattr(batch, 'num_tokens_after_padding', None) == rows
        and getattr(batch, 'num_draft_tokens', None) == 0
        and getattr(batch, 'pcp', None) is None
        and getattr(batch, 'dcp_local_seq_lens', None) is None
        and getattr(batch, 'max_query_len', None) in (None, 1)
    ):
        return None
    bounds = _cpu_prefix(getattr(batch, 'query_start_loc_np', None), rows + 1, 'iu')
    scheduled = _cpu_prefix(getattr(batch, 'num_scheduled_tokens', None), rows, 'iu')
    prefilling = _cpu_prefix(getattr(batch, 'is_prefilling_np', None), rows, 'b')
    lengths = _cpu_prefix(getattr(batch, 'seq_lens_np', None), rows, 'iu')
    if any(value is None for value in (bounds, scheduled, prefilling, lengths)):
        return None
    if (bounds[0] != 0 or bounds[-1] != rows
            or not np.array_equal(bounds, np.arange(rows + 1, dtype=bounds.dtype))
            or not np.all(scheduled == 1) or np.any(prefilling) or not np.all(lengths > 1)):
        return None
    prefill_decode = getattr(batch, 'prefill_runs_as_decode_np', None)
    if prefill_decode is not None:
        values = _cpu_prefix(prefill_decode, rows, 'b')
        if values is None or np.any(values):
            return None
    return rows


def _builder_owner(groups) -> tuple:
    # Group objects can remain stable while their ubatch builder is replaced.
    return tuple(id(group.get_metadata_builder(0)) for cache_groups in groups for group in cache_groups)


@dataclass
class _OrdinaryBatchInputs:
    rows: int
    key: tuple
    inputs: tuple
    batch: Any


class OrdinaryBatchMetadataGraphs:
    """Keep the original builders and their stable source/auxiliary leases.

    The caller must exclude MTP, connectors, offload and parallel special paths
    exactly as for the original ordinary-M1 full metadata graph. Unknown builder
    inventories never enter this replay path.
    """

    def __init__(self) -> None:
        self.graphs = {rows: SingleTokenMetadataGraph() for rows in _BATCHES}
        for graph in self.graphs.values():
            graph.logged = True
        self.target_owner = None
        self.builders = ()
        self.context_owner = None
        self.source_keys: dict[int, tuple] = {}
        self.auxiliary = None
        self.auxiliary_owners = ()
        self.logged: set[int] = set()
        self.retained_batches: dict[tuple, Any] = {}
        # Raw pointer tables can be replaced by a later bucket's original
        # updater build. Every captured entry must own its own table and the
        # referenced source/destination buffers, not only the last bucket's.
        self.entry_auxiliary_owners: dict[tuple, tuple] = {}

    def invalidate(self) -> None:
        for graph in self.graphs.values():
            graph.invalidate()
        self.auxiliary = None
        self.auxiliary_owners = ()

    def _auxiliary_inputs(self) -> tuple[tuple, tuple]:
        tensors, owners, seen = [], [], set()
        for builder in self.builders:
            updater = getattr(builder, 'graph_state_updater', None)
            if updater is None or id(updater) in seen:
                continue
            seen.add(id(updater))
            pointers = getattr(updater, '_pointers', None)
            if pointers is not None:
                tensors.append(pointers)
            owners.append((updater, getattr(updater, '_buffers', None)))
        return tuple(tensors), tuple(owners)

    def prepare(self, state, batch, block_tables, slot_mappings, groups, kv_cache_config):
        rows = ordinary_batch_rows(batch)
        if rows is None:
            return None
        owner = (_group_owner(groups), _builder_owner(groups))
        if self.target_owner is None:
            builders = _target_builders(groups)
            if builders is None:
                return None
        elif owner != self.target_owner:
            return None
        else:
            builders = self.builders
        context = getattr(state, '_mamba_ctx', None)
        context_inputs = ()
        if state.mamba_prefix_caching:
            if context is None or not context.is_initialized:
                return None
            context_inputs = tuple(value for value in (
                getattr(context, 'aligned_index_block_table_ptrs', None),
                getattr(context, 'block_table_ptrs', None),
                getattr(context, 'aligned_state_indices', None),
            ) if value is not None)
            if len(context_inputs) != 3:
                return None
        if (batch.seq_lens.shape != (rows,) or batch.query_start_loc.shape != (rows + 1,)
                or batch.positions.ndim not in (1, 2) or batch.positions.shape[-1] != rows):
            return None
        inputs = (*block_tables, slot_mappings, batch.seq_lens, batch.query_start_loc,
                  batch.positions, *context_inputs)
        if not inputs or any(t.device.type != 'npu' or t.device != batch.seq_lens.device for t in inputs):
            return None
        context_key = (id(context), getattr(context, 'block_size', None),
                       getattr(context, 'block_table_stride_req', None))
        key = (rows, owner, id(kv_cache_config), batch.attn_state, context_key,
               tuple(_view_key(t) for t in inputs))
        if rows in self.source_keys and self.source_keys[rows] != key:
            return None
        if self.auxiliary is not None:
            auxiliary, _ = self._auxiliary_inputs()
            if tuple(_view_key(t) for t in auxiliary) != self.auxiliary:
                return None
        if self.target_owner is None:
            self.target_owner, self.builders, self.context_owner = owner, builders, context
        self.source_keys.setdefault(rows, key)
        return _OrdinaryBatchInputs(rows, key, inputs, batch)

    def run(self, eligible: _OrdinaryBatchInputs, build):
        graph = self.graphs[eligible.rows]
        previous = graph.entries.get(eligible.key)
        capturing_new = previous is None or previous.generation != graph.generation
        metadata = graph.run(eligible.key, eligible.inputs, build)
        if capturing_new:
            self.retained_batches[eligible.key] = eligible.batch
        auxiliary, owners = self._auxiliary_inputs()
        self.auxiliary = tuple(_view_key(t) for t in auxiliary)
        self.auxiliary_owners = (*auxiliary, *owners)
        if capturing_new:
            self.entry_auxiliary_owners[eligible.key] = self.auxiliary_owners
        if eligible.rows not in self.logged:
            logger.info('Captured complete ordinary Qwen4 B%d metadata preparation.', eligible.rows)
            self.logged.add(eligible.rows)
        return metadata
