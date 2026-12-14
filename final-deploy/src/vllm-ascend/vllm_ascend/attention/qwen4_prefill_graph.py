# SPDX-License-Identifier: Apache-2.0
"""Reuse Qwen4 attention graph segments for exact single-request prefills."""

from copy import copy
from dataclasses import replace

import torch
from vllm.config import CUDAGraphMode
from vllm.distributed import get_pcp_group
from vllm.distributed.kv_transfer import has_kv_transfer_group


class PrefillGraphs:
    def __init__(self):
        self.stream = torch.npu.Stream()
        self.pool = torch.npu.graph_pool_handle()
        self.entries = {}
        self.buffers = {}

    def capture(self, run, *args, **kwargs):
        # Only scratch space is shared. Inputs and the destination belong to
        # the adjacent Piecewise graphs, and replay is serial on the caller.
        graph = torch.npu.NPUGraph()
        caller = torch.npu.current_stream()
        self.stream.wait_stream(caller)
        with torch.npu.stream(self.stream):
            graph.capture_begin(pool=self.pool)
            try:
                run(*args, **kwargs)
            finally:
                graph.capture_end()
        caller.wait_stream(self.stream)
        return graph


def tensor_layout(t):
    return t.data_ptr(), t.shape, t.stride(), t.dtype, t.device


def try_causal_qsa_graph(ctx, layer, hidden, positions, output, qkv, gate):
    """Only the initial, fully causal chunk has a constant selection mask.

    Slot mappings, positions and page tables are filled by the runner. Replay
    requires the identical backing views, including strides. The query offsets
    [0, n] and causal mask are constants owned by this entry.
    """
    n = hidden.shape[0]
    if (
        ctx.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
        or getattr(ctx, "capturing", False) or ctx.additional_kwargs.get("capturing")
        or not isinstance(ctx.attn_metadata, dict) or hidden.dtype != torch.bfloat16
        or hidden.device.type != "npu" or qkv is None or gate is None
        or torch.npu.is_current_stream_capturing() or has_kv_transfer_group()
    ):
        return False
    m = ctx.attn_metadata[layer.layer_name]
    if not getattr(m, "qsa_fresh_prompt", False) or m.num_actual_tokens != n:
        return False
    plan = m.qsa_request_plan
    if not plan.prepared_union_batches:
        return False
    batch = plan.prepared_union_batches[0]
    if batch.causal_inputs is None:
        return False
    raw, compressed = layer.indexer._metadata()
    tensors = (
        hidden, positions, output, qkv, gate, m.slot_mapping,
        raw.block_table, raw.token_to_req, raw.query_start_loc, raw.logical_positions,
        raw.slot_mapping, compressed.slot_mapping, batch.seq_lens, batch.block_table,
        *layer.kv_cache, layer.indexer.raw_key_cache.key_cache,
        layer.indexer.compressed_key_cache.kv_cache, *batch.causal_inputs,
    )
    rope = layer.indexer.raw_key_cache.rope_position_cache
    if rope is not None:
        tensors += (rope,)
    layout = tuple(map(tensor_layout, tensors))
    graphs = ctx.additional_kwargs.get("qwen4_qsa_prefill")
    if graphs is None:
        graphs = getattr(layer, "_causal_prefill_graphs", None)
        if graphs is None:
            graphs = PrefillGraphs()
            layer._causal_prefill_graphs = graphs
        ctx.additional_kwargs["qwen4_qsa_prefill"] = graphs
    key = (layer.layer_name, n)
    entry = graphs.entries.get(key)
    if entry is None:
        graph = graphs.capture(
            layer._run_qsa_impl, hidden, positions, None, None, None, output, qkv=qkv, gate=gate,
        )
        entry = (layout, graph, tensors, batch.cu_q)
        graphs.entries[key] = entry
    elif entry[0] != layout:
        return False
    entry[1].replay()
    return True


def try_packed_prefill_graph(ctx, layer, qkvz, ba, out, run):
    n = qkvz.shape[0]
    if (
        n not in (128, 256, 512, 768, 1024)
        or qkvz.device.type != "npu"
        or ctx.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
        or getattr(ctx, "capturing", False)
        or ctx.additional_kwargs.get("capturing")
        or not isinstance(ctx.attn_metadata, dict)
        or layer.model_config.architecture not in (
            "Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration"
        )
        or qkvz.shape != (n, 6144) or ba.shape != (n, 32) or out.shape != (n, 16, 128)
        or qkvz.dtype != torch.bfloat16
        or getattr(layer, "_ascend_internal_checkpoint_enabled", False)
        or torch.npu.is_current_stream_capturing()
    ):
        return False
    m = ctx.attn_metadata.get(layer.prefix)
    phase = getattr(m, "non_spec_prefill_metadata", None)
    if (
        phase is None or m.num_prefills != 1 or m.num_decodes or m.num_spec_decodes
        or m.num_actual_tokens != n or m.num_prefill_tokens != n or m.checkpoint is not None
        or phase.chunk.cu_seqlens_host != (0, n) or phase.chunk.keep_meta is not None
        or phase.chunk.head_sharded_pcp or phase.causal_conv1d.query_start_loc.numel() != 2
    ):
        return False
    conv = phase.causal_conv1d
    dynamic = (conv.cache_indices, conv.initial_state_mode, m.prefill_state_indices, m.prefill_has_initial_state)
    if any(t is None or t.numel() != 1 or t.device != qkvz.device for t in dynamic):
        return False

    # Share the pool across layers, with lifetime bounded by the model. Only
    # the current forward owns the identity of the last staged metadata.
    step = ctx.additional_kwargs.get("qwen4_gdn_prefill")
    if step is None:
        if has_kv_transfer_group() or get_pcp_group().world_size != 1:
            return False
        graphs = getattr(layer, "_qwen4_prefill_graphs", None)
        if graphs is None:
            graphs = PrefillGraphs()
        step = [graphs, None]
        ctx.additional_kwargs["qwen4_gdn_prefill"] = step
    graphs = step[0]
    layer._qwen4_prefill_graphs = graphs
    key = (n, tuple((t.dtype, t.shape) for t in dynamic))
    tensors = (qkvz, ba, out, *layer.kv_cache[:2])
    layout = tuple(map(tensor_layout, tensors))
    slot = (layer.prefix, key)
    entry = graphs.entries.get(slot)
    if entry is not None and entry[0] != layout:
        return False
    if key not in graphs.buffers:
        graphs.buffers[key] = tuple(t.clone() for t in dynamic)
    elif step[1] is not m:
        for dst, src in zip(graphs.buffers[key], dynamic):
            dst.copy_(src)
    step[1] = m
    if entry is None:
        # The chunk tables are determined by the exact [0, n] segment. Keep
        # them and private boundaries alive without retaining request state.
        indices, mode, states, initial = graphs.buffers[key]
        fixed = copy(m)
        fixed.prefill_query_start_loc = m.prefill_query_start_loc.clone()
        fixed.prefill_state_indices = states
        fixed.prefill_has_initial_state = initial
        fixed_conv = replace(conv, query_start_loc=conv.query_start_loc.clone(), cache_indices=indices,
                             initial_state_mode=mode, output_buffer=None)
        fixed.non_spec_prefill_metadata = replace(phase, causal_conv1d=fixed_conv)
        ctx.attn_metadata[layer.prefix] = fixed
        try:
            graph = graphs.capture(run, layer, qkvz, ba, out)
        finally:
            ctx.attn_metadata[layer.prefix] = m
        entry = (layout, graph, tensors, fixed.prefill_query_start_loc, fixed_conv.query_start_loc, phase.chunk)
        graphs.entries[slot] = entry
    entry[1].replay()
    return True
