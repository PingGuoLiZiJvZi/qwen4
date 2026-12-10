# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen4Exp-only preparation moved out of the captured model forward.

The common MRV2 runner intentionally remains unaware of QSA.  This adapter is
owned by :class:`AscendQwen4ExpModelState` and prepares fixed-address inputs for
the three Qwen-specific operators that otherwise run once per layer/replay:
GBSA tiling metadata, LightningIndexerV2 tiling metadata and the fused QSA
MRoPE cache gather.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch

from vllm_ascend.ops.li_metadata_diagnostic import (
    LI_METADATA_DIAGNOSTIC_ENABLED, run_li_metadata_with_diagnostic,
)

from vllm_ascend.ops.gbsa import _gbsa_metadata_op

from .gbsa import GBSA_COMPRESS_RATIO, GBSA_PAGE_SIZE

_METADATA_GRAPH_CACHE_LIMIT = 8


def _tensor_storage_signature(tensor: torch.Tensor) -> tuple[object, ...]:
    """Identify the exact tensor view that supplies dynamic metadata values."""
    return (
        tensor.untyped_storage().data_ptr(),
        tensor.storage_offset(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        tensor.device,
    )


class _Qwen4ExpPreparedRotaryEmbedding(torch.nn.Module):
    """Consume prepared RoPE rows without replacing upstream QKV projection."""

    def __init__(self, delegate: torch.nn.Module) -> None:
        super().__init__()
        self.delegate = delegate
        self._prepared_cos_sin: torch.Tensor | None = None

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            delegate = super().__getattr__("delegate")
            return getattr(delegate, name)

    def set_prepared_cos_sin(self, cos_sin: torch.Tensor) -> None:
        self._prepared_cos_sin = cos_sin

    def _can_use_prepared(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None,
        offsets: torch.Tensor | None,
    ) -> bool:
        from vllm.triton_utils import HAS_TRITON

        prepared = self._prepared_cos_sin
        if not HAS_TRITON or prepared is None or key is None or offsets is not None:
            return False
        if positions.ndim not in (1, 2):
            return False
        if positions.ndim == 2 and (
            not getattr(self.delegate, "mrope_interleaved", False)
            or getattr(self.delegate, "mrope_section", None) is None
        ):
            return False
        expected_shape = (*positions.shape, self.delegate.cos_sin_cache.shape[-1])
        num_tokens = positions.shape[-1]
        return bool(
            tuple(prepared.shape) == expected_shape
            and prepared.device == query.device
            and prepared.dtype == query.dtype
            and key.device == query.device
            and key.dtype == query.dtype
            and query.shape[0] == num_tokens
            and key.shape[0] == num_tokens
        )

    def _forward_prepared(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prepared = self._prepared_cos_sin
        if prepared is None:
            raise RuntimeError("Qwen4Exp prepared RoPE rows are unavailable")
        cos, sin = prepared.chunk(2, dim=-1)
        query_shape = query.shape
        key_shape = key.shape
        if positions.ndim == 2:
            from vllm.model_executor.layers.rotary_embedding.mrope import triton_mrope

            query, key = triton_mrope(
                query,
                key,
                cos.contiguous(),
                sin.contiguous(),
                self.delegate.mrope_section,
                self.delegate.head_size,
                self.delegate.rotary_dim,
                self.delegate.mrope_interleaved,
                self.delegate.is_neox_style,
            )
        else:
            from vllm_ascend.ops.triton.rope import rope_forward_triton

            num_tokens = positions.shape[0]
            query, key = rope_forward_triton(
                query.view(num_tokens, -1, self.delegate.head_size),
                key.view(num_tokens, -1, self.delegate.head_size),
                cos=cos,
                sin=sin,
                rope_dim=self.delegate.rotary_dim,
                is_neox_style=self.delegate.is_neox_style,
            )
        return query.reshape(query_shape), key.reshape(key_shape)

    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        offsets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self._can_use_prepared(positions, query, key, offsets):
            if key is None:
                raise RuntimeError("Qwen4Exp prepared RoPE requires a key tensor")
            return self._forward_prepared(positions, query, key)
        if offsets is None:
            return self.delegate(positions, query, key)
        return self.delegate(positions, query, key, offsets)


class Qwen4ExpPreparedInputAdapter:
    """Prepare model-specific replay inputs without changing public MRV2."""

    def __init__(self, layers: Iterable[torch.nn.Module]) -> None:
        self._layers = tuple(layers)
        self._rope_buffers: dict[tuple[int, tuple[int, ...], torch.dtype, torch.device], torch.Tensor] = {}
        self._graph_query_offsets: dict[tuple[torch.device, int, int], torch.Tensor] = {}
        self._metadata_buffers: dict[tuple[object, ...], torch.Tensor] = {}
        from vllm_ascend.ascend_config import get_ascend_config
        from vllm_ascend.ops.gbsa_provider_owner import ProviderMetadataOwner

        config = get_ascend_config()
        self._gbsa_provider_owner = (
            ProviderMetadataOwner() if getattr(config, "enable_provider_owned_gbsa_schedule", False) is True
            and config.enable_native_gbsa is True else None
        )
        self._metadata_graphs: dict[tuple[object, ...], tuple[Any, tuple, tuple]] = {}

        for layer in self._layers:
            rotary = layer.rotary_emb
            if (
                not layer.layer_name.startswith("mtp.")
                and isinstance(rotary, torch.nn.Module)
                and not isinstance(rotary, _Qwen4ExpPreparedRotaryEmbedding)
            ):
                layer.rotary_emb = _Qwen4ExpPreparedRotaryEmbedding(rotary)

    def prepare_inputs(self, input_batch: Any) -> None:
        """Gather QSA MRoPE rows into graph-stable buffers before forward."""
        self.prepare_positions(
            input_batch.positions,
            input_batch.num_tokens_after_padding,
        )

    def prepare_positions(self, positions: torch.Tensor, num_tokens: int) -> None:
        """Prepare one- or three-axis MRoPE positions for capture/replay."""
        if positions.ndim == 1:
            positions = positions[:num_tokens]
        elif positions.ndim == 2:
            positions = positions[:, :num_tokens]
        else:
            raise ValueError("QSA positions must be one- or two-dimensional")
        prepared_by_cache: dict[tuple[object, ...], torch.Tensor] = {}
        for layer in self._layers:
            if layer.layer_name.startswith("mtp."):
                continue
            cache = layer.rotary_emb.cos_sin_cache
            cache_key = (
                cache.data_ptr(),
                tuple(positions.shape),
                layer.q_norm.weight.dtype,
                layer.q_norm.weight.device,
            )
            prepared = prepared_by_cache.get(cache_key)
            if prepared is not None:
                if isinstance(layer.rotary_emb, _Qwen4ExpPreparedRotaryEmbedding):
                    layer.rotary_emb.set_prepared_cos_sin(prepared)
                else:
                    layer._qsa_prepared_cos_sin = prepared
                continue
            safe_positions = positions.clamp(0, cache.shape[0] - 1).contiguous()
            gathered = cache[safe_positions]
            target_dtype = layer.q_norm.weight.dtype
            if gathered.device != layer.q_norm.weight.device:
                gathered = gathered.to(layer.q_norm.weight.device)
            if gathered.dtype != target_dtype:
                gathered = gathered.to(target_dtype)
            key = (cache.data_ptr(), tuple(gathered.shape), gathered.dtype, gathered.device)
            buffer = self._rope_buffers.get(key)
            if buffer is None:
                buffer = torch.empty_like(gathered)
                self._rope_buffers[key] = buffer
            buffer.copy_(gathered)
            if isinstance(layer.rotary_emb, _Qwen4ExpPreparedRotaryEmbedding):
                layer.rotary_emb.set_prepared_cos_sin(buffer)
            else:
                layer._qsa_prepared_cos_sin = buffer
            prepared_by_cache[cache_key] = buffer

    def prepare_attention_metadata(
        self,
        metadata: dict[str, Any],
        *,
        full_graph: bool,
    ) -> None:
        """Attach QSA schedules to model metadata before graph replay."""
        signature = self._decode_metadata_graph_signature(metadata) if full_graph else None
        if signature is None or torch.npu.is_current_stream_capturing():
            self._prepare_attention_metadata(metadata, full_graph=full_graph)
            return
        graph_entry = self._metadata_graphs.get(signature)
        if graph_entry is None:
            if len(self._metadata_graphs) >= _METADATA_GRAPH_CACHE_LIMIT:
                self._prepare_attention_metadata(metadata, full_graph=full_graph)
                return
            # Warm the native ops and allocate stable outputs before capture.
            self._prepare_attention_metadata(metadata, full_graph=full_graph)
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, auto_dispatch_capture=True):
                self._prepare_attention_metadata(metadata, full_graph=full_graph)
            bindings = []
            inputs = []
            for layer in self._layers:
                main = metadata.get(layer.layer_name)
                compressed = metadata.get(layer.indexer.compressed_key_cache.prefix)
                raw = metadata.get(layer.indexer.raw_key_cache.prefix)
                if main is None or raw is None or compressed is None:
                    continue
                bindings.append((
                    layer.layer_name, layer.indexer.compressed_key_cache.prefix,
                    getattr(main, "qsa_request_cu_q", None), main.qsa_gbsa_metadata,
                    compressed.qsa_lightning_v2_metadata,
                    getattr(main, "qsa_gbsa_metadata_binding", None),
                ))
                inputs.extend(self._metadata_graph_inputs(main, raw, compressed))
            graph_entry = (graph, tuple(bindings), tuple(t for t in inputs if t is not None))
            self._metadata_graphs[signature] = graph_entry
        graph, bindings, _inputs = graph_entry
        graph.replay()
        # Builders create new metadata objects each step. Rebind them to the
        # same captured outputs; their dynamic contents were refreshed above.
        for layer_name, compressed_name, cu_q, gbsa, lightning, gbsa_owner in bindings:
            metadata[layer_name].qsa_request_cu_q = cu_q
            metadata[layer_name].qsa_gbsa_metadata = gbsa
            metadata[layer_name].qsa_gbsa_metadata_binding = gbsa_owner
            metadata[compressed_name].qsa_lightning_v2_metadata = lightning

    @staticmethod
    def _metadata_graph_inputs(main: Any, raw: Any, compressed: Any) -> tuple:
        return (
            raw.seq_lens, raw.logical_positions, raw.token_to_req,
            compressed.seq_lens, compressed.query_start_loc,
            getattr(compressed, "qsa_compressed_lengths", None),
            getattr(compressed, "qsa_residual_lengths", None),
            getattr(compressed, "qsa_cu_seqlens_q", None),
            getattr(main, "qsa_graph_query_offsets", None),
        )

    def _decode_metadata_graph_signature(self, metadata: dict[str, Any]) -> tuple[object, ...] | None:
        """Only capture a fixed, unpadded single-request decode layout.

        Values remain device-resident and may advance or roll back. Retain
        every input owner and include its exact view in the cache key.
        """
        if not self._layers:
            return None
        signature = []
        shared_signatures = {}
        for layer in self._layers:
            main = metadata.get(layer.layer_name)
            raw = metadata.get(layer.indexer.raw_key_cache.prefix)
            compressed = metadata.get(layer.indexer.compressed_key_cache.prefix)
            if main is None or raw is None or compressed is None:
                continue
            shared_key = (id(main), id(raw), id(compressed))
            shared = shared_signatures.get(shared_key)
            if shared is not None:
                signature.append((layer.layer_name,
                                  getattr(layer.indexer, "_ascend_single_token_indexer", False), *shared))
                continue
            if (
                getattr(main, "qsa_request_plan", None) is not None
                or raw.seq_lens.device.type != "npu"
                or main.num_actual_tokens != 1
                or compressed.num_actual_tokens != 1
                or int(getattr(compressed, "qsa_num_live_tokens", 1)) != 1
                or raw.seq_lens.shape != (1,)
                or raw.token_to_req.shape != (1,)
                or getattr(raw, "pcp_context", None) is not None
            ):
                return None
            shared = (
                int(getattr(main, "max_query_len", 1)), tuple(main.block_table.shape),
                tuple(_tensor_storage_signature(t) if t is not None else None
                      for t in self._metadata_graph_inputs(main, raw, compressed)),
            )
            shared_signatures[shared_key] = shared
            signature.append((layer.layer_name,
                              getattr(layer.indexer, "_ascend_single_token_indexer", False), *shared))
        return tuple(signature) if signature else None

    def _prepare_attention_metadata(
        self,
        metadata: dict[str, Any],
        *,
        full_graph: bool,
    ) -> None:
        prepared_this_step: dict[tuple[object, ...], Any] = {}
        for layer in self._layers:
            main = metadata.get(layer.layer_name)
            raw = metadata.get(layer.indexer.raw_key_cache.prefix)
            compressed = metadata.get(layer.indexer.compressed_key_cache.prefix)
            if main is None or raw is None or compressed is None:
                continue
            self._prepare_lightning(
                layer,
                compressed,
                full_graph=full_graph,
                prepared_this_step=prepared_this_step,
            )
            # Mixed Prefill/Decode dispatch slices GBSA rows dynamically.  Keep
            # its existing per-span fallback; the hot decode-only path has no
            # host request plan and can safely reuse one prepared schedule.
            main.qsa_gbsa_metadata_binding = None
            if getattr(main, "qsa_request_plan", None) is None:
                self._prepare_gbsa(
                    layer,
                    main,
                    raw,
                    full_graph=full_graph,
                    prepared_this_step=prepared_this_step,
                )

    def _persistent_metadata(
        self,
        signature: tuple[object, ...],
        generated: torch.Tensor,
    ) -> torch.Tensor:
        kind = str(signature[0]) if signature else "operator"
        key = (*signature, generated.dtype, generated.device)
        buffer = self._metadata_buffers.get(key)
        if buffer is None:
            buffer = torch.empty_like(generated)
            self._metadata_buffers[key] = buffer
        elif buffer.shape != generated.shape:
            raise RuntimeError(f"QSA {kind} metadata shape changed for a fixed graph signature")
        buffer.copy_(generated)
        return buffer

    def _prepare_lightning(
        self,
        layer: Any,
        metadata: Any,
        *,
        full_graph: bool,
        prepared_this_step: dict[tuple[object, ...], Any],
    ) -> None:
        # QSA forward slices query rows to this existing metadata field.
        # Keep padded request capacity and use the same device boundaries as LI.
        rows = int(getattr(metadata, "qsa_num_live_tokens", metadata.num_actual_tokens))
        requests = metadata.seq_lens.shape[0]
        if (
            full_graph and rows == metadata.num_actual_tokens == requests == 1
            and getattr(layer.indexer, "_ascend_single_token_indexer", False)
            and getattr(metadata, "pcp_context", None) is None
        ):
            # The custom selector has no CANN schedule. Defer scheduling to
            # the native forward branch if its runtime layout check fails.
            metadata.qsa_lightning_v2_metadata = None
            return
        lengths = metadata.seq_lens[:requests]
        query_start_loc = metadata.query_start_loc[: requests + 1]
        compressed_lengths = getattr(metadata, "qsa_compressed_lengths", None)
        residual_lengths = getattr(metadata, "qsa_residual_lengths", None)
        cu_seqlens_q = getattr(metadata, "qsa_cu_seqlens_q", None)
        if compressed_lengths is None or residual_lengths is None or cu_seqlens_q is None:
            compressed_lengths = lengths.floor_divide(GBSA_COMPRESS_RATIO)
            residual_lengths = lengths.remainder(GBSA_COMPRESS_RATIO)
            cu_seqlens_q = query_start_loc.clamp_max(rows)
        else:
            compressed_lengths = compressed_lengths[:requests]
            residual_lengths = residual_lengths[:requests]
            cu_seqlens_q = cu_seqlens_q[: requests + 1]
        common = dict(
            cu_seqlens_q=cu_seqlens_q,
            seqused_k=compressed_lengths,
            cmp_residual_k=residual_lengths,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=GBSA_COMPRESS_RATIO,
        )
        head_dim = int(layer.indexer.index_head_dim)
        block_topk = int(layer.indexer.token_topk // layer.indexer.compress_ratio)
        if int(layer.indexer.compress_ratio) != GBSA_COMPRESS_RATIO:
            raise ValueError("QSA prepared metadata requires compression ratio 4")
        # A replayed full graph must keep the metadata address captured for
        # its physical token capacity.  qsa_num_live_tokens changes between
        # decode steps and only controls the generated values; it must not
        # select a different persistent buffer.
        graph_rows = int(metadata.num_actual_tokens) if full_graph else rows
        signature = (
            "lightning_v2",
            int(layer.indexer.index_n_heads),
            head_dim,
            block_topk,
            requests,
            graph_rows,
            _tensor_storage_signature(lengths),
            _tensor_storage_signature(query_start_loc),
        )
        prepared = prepared_this_step.get(signature)
        if prepared is not None:
            metadata.qsa_lightning_v2_metadata = prepared
            return
        import cann_ops_transformer  # noqa: F401

        if LI_METADATA_DIAGNOSTIC_ENABLED:
            generated = run_li_metadata_with_diagnostic(
                torch.ops.cann_ops_transformer.lightning_indexer_metadata,
                layer.indexer.index_n_heads, 1, head_dim, block_topk,
                diagnostic_site=f"input_adapter:{layer.layer_name}",
                diagnostic_metadata=metadata, diagnostic_rows=rows,
                diagnostic_requests=requests, diagnostic_source_seq=lengths,
                diagnostic_source_cu=query_start_loc,
                batch_size=requests, **common,
            )
        else:
            generated = torch.ops.cann_ops_transformer.lightning_indexer_metadata(
                layer.indexer.index_n_heads,
                1,
                head_dim,
                block_topk,
                batch_size=requests,
                **common,
            )
        metadata.qsa_lightning_v2_metadata = self._persistent_metadata(
            signature,
            generated,
        )
        prepared_this_step[signature] = metadata.qsa_lightning_v2_metadata

    def _prepare_gbsa(
        self,
        layer: Any,
        main: Any,
        raw: Any,
        *,
        full_graph: bool,
        prepared_this_step: dict[tuple[object, ...], Any],
    ) -> None:
        main.qsa_gbsa_metadata_binding = None
        live_rows = int(main.num_actual_tokens)
        rows = int(raw.token_to_req.shape[0]) if full_graph else live_rows
        if rows == 0:
            # Uneven PCP decode partitioning can leave one rank with no local
            # query rows. The GBSA metadata AICPU kernel rejects empty input,
            # while the attention path already treats this shard as a no-op.
            main.qsa_gbsa_metadata = None
            return
        requests = int(raw.seq_lens.shape[0])
        positions = raw.logical_positions[:rows]
        max_groups = int(layer.indexer.token_topk // layer.indexer.compress_ratio)
        num_kv_heads = int(layer.num_kv_heads)
        graph_offsets = getattr(main, "qsa_graph_query_offsets", None)
        graph_cu_q: torch.Tensor | None = None
        fixed_width = 0
        if graph_offsets is not None:
            graph_offsets = graph_offsets[: requests + 1]
        if (
            graph_offsets is not None
            and requests > 0
            and main.block_table.shape[0] == requests
            and graph_offsets.shape == (requests + 1,)
        ):
            # A uniform decode graph pads every request slot to its capture width.
            # Keep its boundaries immutable and separate from explicit offsets.
            width = int(main.max_query_len)
            fixed_width = width if width > 0 and rows == requests * width else 0
            key = (graph_offsets.device, requests, fixed_width)
            graph_cu_q = self._graph_query_offsets.get(key)
            if graph_cu_q is None:
                if fixed_width:
                    graph_cu_q = torch.arange(0, rows + 1, fixed_width, dtype=torch.int64, device=graph_offsets.device)
                else:
                    graph_cu_q = torch.empty(requests + 1, dtype=torch.int64, device=graph_offsets.device)
                self._graph_query_offsets[key] = graph_cu_q
            main.qsa_request_cu_q = graph_cu_q
        elif full_graph or graph_offsets is not None:
            main.qsa_request_cu_q = None
        cu_q: torch.Tensor | None = getattr(main, "qsa_request_cu_q", None)
        request_layout = cu_q is not None
        max_query_len = max(int(main.max_query_len), 1) if request_layout else 1
        signature = (
            "gbsa",
            max_query_len if graph_cu_q is None else None,
            _tensor_storage_signature(cu_q) if cu_q is not None else None,
            int(layer.num_heads),
            num_kv_heads,
            int(layer.head_dim),
            max_groups,
            requests,
            rows,
            int(main.block_table.shape[1]),
            _tensor_storage_signature(raw.token_to_req[:rows]),
            _tensor_storage_signature(positions),
            _tensor_storage_signature(raw.seq_lens),
        )
        prepared = prepared_this_step.get(signature)
        if prepared is not None:
            main.qsa_gbsa_metadata = prepared
            main.qsa_gbsa_metadata_binding = prepared_this_step.get(("gbsa-owner", signature))
            return
        if graph_cu_q is not None and graph_offsets is not None and not fixed_width:
            graph_cu_q.copy_(graph_offsets)
        token_to_req = raw.token_to_req[:rows].to(torch.int64)
        # Match both Python indexing and the Triton preparation kernel: a
        # negative request index addresses from the end, so graph-padding -1
        # rows use the final request rather than request zero.
        visible = torch.minimum(
            positions.add(1).clamp_min(0),
            raw.seq_lens[token_to_req],
        ).to(torch.int32)
        counts = visible.floor_divide(GBSA_COMPRESS_RATIO)
        counts = counts.clamp_max(max_groups)
        sparse_count = counts.unsqueeze(0).expand(num_kv_heads, -1).contiguous()
        # Metadata generation consumes the GBSA geometry and counts.  Selected
        # indices are produced later by LI and passed to the attention operator.
        sparse_idx = torch.zeros(
            (num_kv_heads, rows, max_groups),
            dtype=torch.int32,
            device=positions.device,
        )
        kv_lengths = raw.seq_lens
        if cu_q is None:
            cu_q = torch.arange(rows + 1, dtype=torch.int64, device=positions.device)
            kv_lengths = visible
        common = dict(
            cu_seqlens_q=cu_q,
            seqused_kv=kv_lengths,
            layout_q="TND",
            layout_kv="PA_BBND",
            layout_sparse_pattern=4,
            mask_mode=1,
            quant_mode=0,
            softmax_precision=0,
            residual_block_mode=1,
            is_consistent_topk=False,
        )
        # Resolve exactly the same provider used by the public wrapper. Keep
        # the actual callable as provenance, not a guessed provider name.
        provider = _gbsa_metadata_op()
        generated = provider(
            sparse_idx,
            sparse_count,
            int(layer.num_heads),
            num_kv_heads,
            int(layer.head_dim),
            [1, GBSA_COMPRESS_RATIO],
            max_seqlen_q=max_query_len,
            max_seqlen_kv=int(main.block_table.shape[1] * GBSA_PAGE_SIZE),
            **common,
        )
        main.qsa_gbsa_metadata = (
            generated if request_layout and graph_cu_q is None else self._persistent_metadata(signature, generated)
        )
        prepared_this_step[signature] = main.qsa_gbsa_metadata
        owner = self._gbsa_provider_owner
        if (owner is not None and rows == live_rows == requests == 1
                and request_layout and graph_cu_q is not None and fixed_width == 1
                and max_query_len == 1 and max_groups == 512
                and (int(layer.num_heads), num_kv_heads, int(layer.head_dim)) == (8, 1, 256)
                and tuple(main.block_table.shape) == (1, 260)
                and getattr(raw, "pcp_context", None) is None
                and not getattr(layer.indexer, "skip_topk", False)):
            binding = owner.record_provider_output(
                provider, generated, main.qsa_gbsa_metadata, cu_q, kv_lengths,
            )
            main.qsa_gbsa_metadata_binding = binding
            prepared_this_step[("gbsa-owner", signature)] = binding


__all__ = ["Qwen4ExpPreparedInputAdapter"]
