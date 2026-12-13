# SPDX-License-Identifier: Apache-2.0
"""Private opt-in full metadata preparation for fixed speculative target suffixes.

No templates or frozen accepted counts. The original parent and adapter run
inside the graph; only the fresh request mapping is staged at each invocation.
"""

from copy import copy
from dataclasses import dataclass
from typing import Any

import torch

from vllm_ascend.worker.v2.kvpp import KVPPRuntime

from .decode_metadata_graph import SingleTokenMetadataGraph, _view_key, logger


def inactive_kvpp_runtime(runtime: Any) -> bool:
    """Admit only an absent runtime or the exact scheduler-free owner."""
    return runtime is None or (type(runtime) is KVPPRuntime and runtime.scheduler is None)


def _group_owner(groups) -> tuple:
    return tuple(tuple(id(group) for group in cache_groups) for cache_groups in groups)


def _target_builders(groups):
    # This inventory is bound once per target owner, not inspected every token.
    from vllm.v1.attention.backends.short_conv_attn import PleShortConvAttentionMetadataBuilder

    from vllm_ascend.attention.gdn_attn_builder import (
        AscendGDNAttentionMetadataBuilder, AscendGDNHostMetadataBuilder,
    )
    from .indexer_metadata import AscendQSAIndexerMetadataBuilder
    from .ple_metadata import AscendPLEMetadataBuilder
    from .qsa import AscendQSAMetadataBuilder

    allowed = {
        AscendGDNAttentionMetadataBuilder, AscendGDNHostMetadataBuilder,
        AscendQSAIndexerMetadataBuilder, AscendPLEMetadataBuilder,
        PleShortConvAttentionMetadataBuilder, AscendQSAMetadataBuilder,
    }
    builders = tuple(group.get_metadata_builder(0) for cache_groups in groups for group in cache_groups)
    if not builders or any(type(builder) not in allowed for builder in builders):
        return None
    # The MTP draft uses QSA without GDN. Do not bind its owner or invalidate
    # the target entry merely because it shares this model-state instance.
    if not any(type(b) in (AscendGDNAttentionMetadataBuilder, AscendGDNHostMetadataBuilder) for b in builders):
        return None
    if not any(type(b) is AscendQSAMetadataBuilder for b in builders):
        return None
    return builders


def _batch_contract(batch, query_width: int = 3) -> bool:
    return (
        not batch.is_dummy and not batch.has_prefill and batch.decode_graph_eligible
        and batch.num_reqs == batch.num_reqs_after_padding == 1
        and batch.num_tokens == batch.num_tokens_after_padding == query_width
        and batch.num_draft_tokens == query_width - 1 and batch.pcp is None
        and batch.dcp_local_seq_lens is None
        and batch.max_query_len in (None, query_width)
        and tuple(batch.query_start_loc_np[:2]) == (0, query_width)
        and not bool(batch.is_prefilling_np[0])
        and int(batch.num_scheduled_tokens[0]) == query_width
        and batch.num_draft_tokens_per_req is not None
        and tuple(batch.num_draft_tokens_per_req[:1]) == (query_width - 1,)
        # Only the non-padding classification is host-derived; the numerical
        # length, state slot and accepted offset stay on device in the graph.
        and int(batch.seq_lens_np[0]) > query_width
        and (batch.prefill_runs_as_decode_np is None or not bool(batch.prefill_runs_as_decode_np[0]))
    )


def joint_m3_capture_batch(batch, *, for_capture: bool) -> bool:
    """Consumer bootstrap accepts the original FULL dummy capture ABI."""
    return bool(
        for_capture and batch.is_dummy and not batch.has_prefill
        and batch.num_reqs == batch.num_reqs_after_padding == 1
        and batch.num_tokens == batch.num_tokens_after_padding == 3
        and batch.num_draft_tokens == 0 and batch.pcp is None
        and batch.dcp_local_seq_lens is None and batch.max_query_len in (None, 3)
        and tuple(batch.query_start_loc_np[:2]) == (0, 3)
        and int(batch.num_scheduled_tokens[0]) == 3
    )


def _template_cache_key(source_key: tuple, mode: bool) -> tuple:
    return (source_key, ("m3-template-producer", bool(mode)))


@dataclass
class _Eligible:
    key: tuple
    inputs: tuple
    batch: Any
    mapping: torch.Tensor
    metadata_adapter: Any = None
    template_mode: bool = False


class _SpeculativeMetadataGraph(SingleTokenMetadataGraph):
    """Reuse the bounded ordinary graph owner without widening its admission.

    One target owner and its initial external source layout are pinned. Other
    source layouts fall back; a target prefill invalidates host classification.
    Draft builders are separate and cannot invalidate this target generation.
    """

    query_width: int
    graph_label: str

    def __init__(self):
        super().__init__()
        # Base machinery is reused, but its ordinary-M1 log label is wrong here.
        self.logged = True
        self.capture_logged = False
        self.target_owner = None
        self.builders = ()
        self.idx_mapping = None
        self.source_key = None
        self.auxiliary = None
        self.auxiliary_owners = ()
        self.context_owner = None
        self._retained_batches = {}

    def owns(self, groups) -> bool:
        return self.target_owner is not None and self.target_owner == _group_owner(groups)

    def invalidate_for(self, groups) -> None:
        if self.owns(groups):
            self.invalidate()
            self.auxiliary = None
            self.auxiliary_owners = ()

    def _auxiliary_inputs(self):
        # These are persistent address tables read by original batched GDN
        # graph-state kernels. Contents are not host-read or cached here.
        sources = []
        owners = []
        seen = set()
        for builder in self.builders:
            updater = getattr(builder, "graph_state_updater", None)
            if updater is None or id(updater) in seen:
                continue
            seen.add(id(updater))
            pointers = getattr(updater, "_pointers", None)
            if pointers is not None:
                sources.append(pointers)
            owners.append((updater, getattr(updater, "_buffers", None)))
        return tuple(sources), tuple(owners)

    def prepare(self, state, batch, block_tables, slot_mappings, groups, kv_cache_config):
        if not _batch_contract(batch, self.query_width):
            return None
        owner = _group_owner(groups)
        if self.target_owner is None:
            builders = _target_builders(groups)
            if builders is None:
                return None
        elif owner != self.target_owner:
            return None
        else:
            builders = self.builders
        accepted = getattr(state, "num_accepted_tokens_gpu", None)
        mapping = batch.idx_mapping
        if (
            accepted is None or accepted.ndim != 1 or accepted.numel() < 1
            or accepted.dtype != torch.int32 or mapping.ndim != 1 or mapping.numel() < 1
            or mapping.dtype not in (torch.int32, torch.int64)
        ):
            return None
        context = getattr(state, "_mamba_ctx", None)
        context_inputs = ()
        if state.mamba_prefix_caching:
            # Ordinary prepare must finish the context's once-only lifecycle
            # first. No state initialization or address rebinding is captured.
            if context is None or not context.is_initialized:
                return None
            context_inputs = tuple(value for value in (
                getattr(context, "aligned_index_block_table_ptrs", None),
                getattr(context, "block_table_ptrs", None),
                getattr(context, "aligned_state_indices", None),
            ) if value is not None)
            if len(context_inputs) != 3:
                return None
        inputs = (*block_tables, slot_mappings, batch.seq_lens, batch.query_start_loc,
                  batch.positions, accepted, *context_inputs)
        if not inputs or any(t.device.type != "npu" or t.device != accepted.device for t in (*inputs, mapping)):
            return None
        if (batch.seq_lens.shape != (1,) or batch.query_start_loc.shape != (2,)
                or batch.positions.shape[-1] != self.query_width):
            return None
        # The mapping's storage is intentionally absent: it is a fresh tensor
        # each batch. Its dtype/device select one persistent staging buffer.
        source_key = (
            owner, id(kv_cache_config), batch.attn_state, id(context),
            mapping.dtype, mapping.device,
            tuple(_view_key(t) for t in inputs),
        )
        if self.source_key is not None and source_key != self.source_key:
            return None
        if self.auxiliary is not None:
            current, _ = self._auxiliary_inputs()
            if tuple(_view_key(t) for t in current) != self.auxiliary:
                return None
        if self.idx_mapping is None:
            self.idx_mapping = torch.empty((1,), dtype=mapping.dtype, device=mapping.device)
        if self.target_owner is None:
            self.target_owner, self.builders = owner, builders
            self.context_owner = context
        if self.source_key is None:
            self.source_key = source_key
        staged = copy(batch)
        staged.idx_mapping = self.idx_mapping
        adapter = state.qsa_prepared_input_adapter
        # Only the target builder inventory above reaches this admission.
        # The original source-view pin remains independent of producer mode.
        if self.query_width == 3 and adapter.m3_gbsa_templates_available:
            mode = adapter.admit_m3_gbsa_templates(batch)
            cache_key = _template_cache_key(source_key, mode)
            return _Eligible(cache_key, (*inputs, self.idx_mapping), staged, mapping, adapter, mode)
        return _Eligible(source_key, (*inputs, self.idx_mapping), staged, mapping)

    def run_full(self, eligible: _Eligible, build):
        # Exactly one current-value copy; accepted gather/alignment/state
        # descriptor updates remain inside the original captured parent.
        self.idx_mapping.copy_(eligible.mapping[:1])
        previous = self.entries.get(eligible.key)
        capturing_new = previous is None or previous.generation != self.generation
        if eligible.metadata_adapter is None:
            metadata = self.run(eligible.key, eligible.inputs, lambda: build(eligible.batch))
        else:
            with eligible.metadata_adapter.m3_gbsa_template_scope(eligible.template_mode):
                metadata = self.run(eligible.key, eligible.inputs, lambda: build(eligible.batch))
        if capturing_new:
            self._retained_batches[eligible.key] = eligible.batch
        auxiliary, owners = self._auxiliary_inputs()
        self.auxiliary = tuple(_view_key(t) for t in auxiliary)
        self.auxiliary_owners = (*auxiliary, *owners)
        if not self.capture_logged:
            logger.info("Captured complete Qwen4 %s metadata preparation.", self.graph_label)
            self.capture_logged = True
        return metadata


class MTPK2MetadataGraph(_SpeculativeMetadataGraph):
    query_width = 3
    graph_label = "MTP K2 target M3"


class DFlashK7MetadataGraph(_SpeculativeMetadataGraph):
    query_width = 8
    graph_label = "DFlash2 K7 target M8"
