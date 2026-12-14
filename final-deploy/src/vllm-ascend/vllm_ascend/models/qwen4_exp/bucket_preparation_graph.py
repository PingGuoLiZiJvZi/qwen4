# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Startup-only graphs around the original QSA schedule and RoPE producers.

These graphs read the existing device preparation buffers. They deliberately do
not capture QSA length preparation, MRoPE axis generation, PLE, or GDN state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .input_adapter import _Qwen4ExpPreparedRotaryEmbedding, _tensor_storage_signature


def _is_npu_tensor(tensor: Any) -> bool:
    return isinstance(tensor, torch.Tensor) and tensor.device.type == "npu"


def _positions_view(positions: torch.Tensor, rows: int) -> torch.Tensor | None:
    if positions.ndim == 1 and positions.shape[0] >= rows:
        return positions[:rows]
    if positions.ndim == 2 and positions.shape[1] >= rows:
        return positions[:, :rows]
    return None


@dataclass
class _MetadataEntry:
    signature: tuple
    inputs: tuple
    bindings: tuple
    output_signature: tuple
    graph: Any = None


@dataclass
class _RopeEntry:
    positions: torch.Tensor
    signature: tuple
    caches: tuple
    bindings: tuple
    output_signature: tuple
    graph: Any = None


class BucketPreparationGraphs:
    """One QSA and one row-gather graph per physical, q=1 decode bucket.

    Admission uses shapes and tensor views, never device values. In particular,
    qsa_num_live_tokens is *not* part of a graph key or captured calculation:
    prepare_qsa_lengths already refreshes the three required device buffers
    with the current live request count before replay.
    """

    def __init__(self, adapter: Any, request_sizes: tuple[int, ...]) -> None:
        self.adapter = adapter
        self.request_sizes = tuple(sorted({int(size) for size in request_sizes if int(size) > 1}))
        self._pending_metadata: dict[int, tuple[dict, _MetadataEntry]] = {}
        self._pending_rope: dict[int, _RopeEntry] = {}
        self._metadata: dict[int, _MetadataEntry] = {}
        self._rope: dict[int, _RopeEntry] = {}
        self._capture_started = False
        self._captured = False

    def _metadata_layout(self, metadata: dict) -> tuple[int, tuple, tuple] | None:
        signatures, inputs = [], []
        shared_layouts = {}
        rows = None
        for layer in self.adapter._layers:
            if layer.layer_name.startswith("mtp."):
                continue
            main = metadata.get(layer.layer_name)
            raw = metadata.get(layer.indexer.raw_key_cache.prefix)
            compressed = metadata.get(layer.indexer.compressed_key_cache.prefix)
            if main is None or raw is None or compressed is None:
                return None
            physical = int(main.num_actual_tokens)
            live = int(getattr(compressed, "qsa_num_live_tokens", physical))
            geometry = (
                int(layer.num_heads), int(layer.num_kv_heads), int(layer.head_dim),
                int(layer.indexer.index_n_heads), int(layer.indexer.index_head_dim),
                int(layer.indexer.token_topk), int(layer.indexer.compress_ratio),
            )
            if geometry != (8, 1, 256, 4, 128, 2048, 4):
                return None
            shared_key = (id(main), id(raw), id(compressed))
            shared = shared_layouts.get(shared_key)
            if shared is not None:
                signatures.append((layer.layer_name, geometry, shared))
                continue
            offsets = getattr(main, "qsa_graph_query_offsets", None)
            precomputed = (
                getattr(compressed, "qsa_compressed_lengths", None),
                getattr(compressed, "qsa_residual_lengths", None),
                getattr(compressed, "qsa_cu_seqlens_q", None),
            )
            if (
                physical not in self.request_sizes or not 1 <= live <= physical
                or (rows is not None and rows != physical)
                or int(main.max_query_len) != 1
                or int(compressed.num_actual_tokens) != physical
                or getattr(main, "qsa_request_plan", None) is not None
                or any(getattr(side, "pcp_context", None) is not None for side in (main, raw, compressed))
                or any(int(getattr(side, "num_prefills", 0)) != 0 for side in (raw, compressed))
                or tuple(raw.seq_lens.shape) != (physical,)
                or tuple(raw.token_to_req.shape) != (physical,)
                or tuple(raw.logical_positions.shape) != (physical,)
                or tuple(compressed.seq_lens.shape) != (physical,)
                or tuple(compressed.query_start_loc.shape) != (physical + 1,)
                or len(main.block_table.shape) != 2 or main.block_table.shape[0] != physical
                or main.block_table.shape[1] <= 0
                or offsets is None or tuple(offsets.shape) != (physical + 1,)
                or any(t is None or t.ndim != 1 or t.dtype != torch.int32 for t in precomputed)
            ):
                return None
            if any(t.numel() < size for t, size in zip(precomputed, (physical, physical, physical + 1))):
                return None
            dynamic = self.adapter._metadata_graph_inputs(main, raw, compressed)
            if any(not _is_npu_tensor(t) or t.device != raw.seq_lens.device for t in dynamic):
                return None
            # Retain the exact inputs read by the unmodified native producers.
            # Numerical values and Python metadata identities may change freely.
            shared = (tuple(main.block_table.shape), tuple(_tensor_storage_signature(t) for t in dynamic))
            shared_layouts[shared_key] = shared
            signatures.append((layer.layer_name, geometry, shared))
            inputs.extend(dynamic)
            rows = physical
        if rows is None:
            return None
        return rows, tuple(signatures), tuple(inputs)

    def _metadata_bindings(self, metadata: dict) -> tuple:
        return tuple(
            (
                layer.layer_name, layer.indexer.compressed_key_cache.prefix,
                getattr(metadata[layer.layer_name], "qsa_request_cu_q", None),
                metadata[layer.layer_name].qsa_gbsa_metadata,
                metadata[layer.indexer.compressed_key_cache.prefix].qsa_lightning_v2_metadata,
                getattr(metadata[layer.layer_name], "qsa_gbsa_metadata_binding", None),
            )
            for layer in self.adapter._layers if not layer.layer_name.startswith("mtp.")
        )

    @staticmethod
    def _metadata_outputs(bindings: tuple) -> tuple:
        return tuple(
            (name, compressed_name, *(_tensor_storage_signature(t) if t is not None else None
                                     for t in (cu_q, gbsa, lightning)), id(owner) if owner is not None else None)
            for name, compressed_name, cu_q, gbsa, lightning, owner in bindings
        )

    @staticmethod
    def _bind_metadata(metadata: dict, bindings: tuple) -> None:
        for name, compressed_name, cu_q, gbsa, lightning, owner in bindings:
            metadata[name].qsa_request_cu_q = cu_q
            metadata[name].qsa_gbsa_metadata = gbsa
            metadata[name].qsa_gbsa_metadata_binding = owner
            metadata[compressed_name].qsa_lightning_v2_metadata = lightning

    def prepare_metadata(self, metadata: dict, *, full_graph: bool, for_capture: bool) -> bool:
        if not (full_graph or for_capture) or torch.npu.is_current_stream_capturing():
            return False
        layout = self._metadata_layout(metadata)
        if layout is None:
            if self._captured and full_graph:
                # An armed q=1 graph must never consume stale schedules after
                # an unexpected metadata layout change. Prefill remains eager.
                for layer in self.adapter._layers:
                    main = metadata.get(layer.layer_name)
                    if (main is not None and int(main.num_actual_tokens) in self._metadata
                            and int(main.max_query_len) == 1
                            and getattr(main, "qsa_request_plan", None) is None):
                        raise RuntimeError("Captured QSA preparation geometry changed; retire its model graphs")
            return False
        rows, signature, inputs = layout
        if for_capture or not self._captured:
            self.adapter._prepare_attention_metadata(metadata, full_graph=True)
            bindings = self._metadata_bindings(metadata)
            entry = _MetadataEntry(signature, inputs, bindings, self._metadata_outputs(bindings))
            self._pending_metadata[rows] = (metadata, entry)
            return True
        entry = self._metadata[rows]
        if signature != entry.signature or self._metadata_outputs(entry.bindings) != entry.output_signature:
            raise RuntimeError("Captured QSA preparation tensor lease changed; retire its model graphs")
        entry.graph.replay()
        self._bind_metadata(metadata, entry.bindings)
        return True

    def _rope_caches(self) -> tuple:
        return tuple(
            (
                layer.layer_name, id(layer.rotary_emb),
                _tensor_storage_signature(layer.rotary_emb.cos_sin_cache),
                layer.q_norm.weight.dtype, layer.q_norm.weight.device,
            )
            for layer in self.adapter._layers if not layer.layer_name.startswith("mtp.")
        )

    def _rope_bindings(self) -> tuple:
        return tuple(
            (layer, layer.rotary_emb._prepared_cos_sin
             if isinstance(layer.rotary_emb, _Qwen4ExpPreparedRotaryEmbedding)
             else getattr(layer, "_qsa_prepared_cos_sin", None))
            for layer in self.adapter._layers if not layer.layer_name.startswith("mtp.")
        )

    @staticmethod
    def _rope_outputs(bindings: tuple) -> tuple:
        return tuple(
            (layer.layer_name, _tensor_storage_signature(t) if t is not None else None)
            for layer, t in bindings
        )

    @staticmethod
    def _bind_rope(bindings: tuple) -> None:
        for layer, tensor in bindings:
            if isinstance(layer.rotary_emb, _Qwen4ExpPreparedRotaryEmbedding):
                layer.rotary_emb.set_prepared_cos_sin(tensor)
            else:
                layer._qsa_prepared_cos_sin = tensor

    def prepare_positions(self, positions: torch.Tensor, rows: int, *, for_capture: bool) -> bool:
        view = _positions_view(positions, rows)
        if (rows not in self.request_sizes or view is None or not _is_npu_tensor(view)
                or positions.dtype not in (torch.int32, torch.int64)
                or torch.npu.is_current_stream_capturing()):
            return False
        if for_capture or not self._captured:
            self.adapter._prepare_positions_native(view, rows)
            bindings = self._rope_bindings()
            self._pending_rope[rows] = _RopeEntry(
                view, _tensor_storage_signature(view), self._rope_caches(),
                bindings, self._rope_outputs(bindings),
            )
            return True
        entry = self._rope[rows]
        if self._rope_caches() != entry.caches or self._rope_outputs(entry.bindings) != entry.output_signature:
            raise RuntimeError("Captured QSA RoPE output/cache lease changed; retire its model graphs")
        if _tensor_storage_signature(view) != entry.signature:
            # The native buffer key depends on cache + output geometry, not on
            # positions storage. Eager gathering into that same output is safe.
            self.adapter._prepare_positions_native(view, rows)
            if self._rope_outputs(self._rope_bindings()) != entry.output_signature:
                raise RuntimeError("QSA RoPE eager fallback changed captured output storage")
            return True
        entry.graph.replay()
        self._bind_rope(entry.bindings)
        return True

    def capture(self, stream: Any = None) -> None:
        if self._captured:
            return
        if self._capture_started:
            raise RuntimeError("QSA preparation capture previously failed; rebuild the model state")
        missing_metadata = set(self.request_sizes) - self._pending_metadata.keys()
        missing_rope = set(self.request_sizes) - self._pending_rope.keys()
        if missing_metadata or missing_rope:
            raise RuntimeError(
                f"QSA preparation startup did not visit every bucket: metadata={sorted(missing_metadata)}, "
                f"RoPE={sorted(missing_rope)}"
            )
        self._capture_started = True
        launch_stream = torch.npu.current_stream()
        capture_stream = stream if stream is not None else launch_stream
        if capture_stream is not launch_stream:
            capture_stream.wait_stream(launch_stream)
        # Run only after all main graph warmups: the rotary module may replace
        # or convert its cache on first forward. Never capture that old cache.
        try:
            with torch.npu.stream(capture_stream):
                for rows in self.request_sizes:
                    metadata, entry = self._pending_metadata[rows]
                    current = self._metadata_layout(metadata)
                    if current is None or current[1] != entry.signature:
                        raise RuntimeError("QSA preparation startup input layout changed")
                    self.adapter._prepare_attention_metadata(metadata, full_graph=True)
                    if self._metadata_outputs(self._metadata_bindings(metadata)) != entry.output_signature:
                        raise RuntimeError("QSA preparation startup output storage changed")
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph, auto_dispatch_capture=True):
                        self.adapter._prepare_attention_metadata(metadata, full_graph=True)
                    if self._metadata_outputs(self._metadata_bindings(metadata)) != entry.output_signature:
                        raise RuntimeError("QSA preparation capture replaced its output storage")
                    entry.graph = graph
                    self._metadata[rows] = entry

                    rope = self._pending_rope[rows]
                    positions = rope.positions
                    self.adapter._prepare_positions_native(positions, rows)
                    if (self._rope_caches() != rope.caches
                            or self._rope_outputs(self._rope_bindings()) != rope.output_signature):
                        raise RuntimeError("QSA RoPE startup changed a main graph's captured output/cache")
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph, auto_dispatch_capture=True):
                        self.adapter._prepare_positions_native(positions, rows)
                    if self._rope_outputs(self._rope_bindings()) != rope.output_signature:
                        raise RuntimeError("QSA RoPE capture replaced its output storage")
                    rope.graph = graph
                    self._rope[rows] = rope
        finally:
            if capture_stream is not launch_stream:
                launch_stream.wait_stream(capture_stream)
        self._captured = True
