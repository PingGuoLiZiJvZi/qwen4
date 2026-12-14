# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ascend V2 model-runner state for Qwen4Exp."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.models.qwen4_exp.amd.model_state import Qwen4ExpModelState
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache

from vllm_ascend.models.qwen4_exp.input_adapter import (
    Qwen4ExpPreparedInputAdapter,
)
from vllm_ascend.models.qwen4_exp.short_context_graph import (
    short_context_b1_enabled,
    short_context_dispatch_admitted,
    short_context_prepared_admitted,
)
from vllm_ascend.worker.v2.model_states.mamba_hybrid import (
    AscendMambaHybridModelState,
)


class AscendQwen4ExpModelState(Qwen4ExpModelState, AscendMambaHybridModelState):
    """Qwen4Exp state with Ascend attention metadata construction.

    Method resolution order keeps the upstream PLE n-gram buffers and input
    preparation from :class:`Qwen4ExpModelState`, while ``prepare_attn``
    resolves to :class:`AscendMambaHybridModelState`, which builds Ascend
    attention metadata and stores it on the state for FULL aclgraph replay
    (``update_full_graph_params`` reads ``model_state.attn_metadata``).
    """

    _skip_spec_cpu_length_sync: bool
    ngram_context: torch.Tensor
    ple_query_start_loc: torch.Tensor

    def __init__(
        self, vllm_config: VllmConfig, model: nn.Module, encoder_cache: EncoderCache | None, device: torch.device
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        self._embedding_graph = None
        self._bucket_embedding_graphs = None
        self._small_query_embedding_graphs = {}
        from vllm_ascend.ascend_config import get_ascend_config
        from vllm_ascend.utils import embedding_tp_enable

        if self.uses_ngram_embedding and get_ascend_config().enable_single_token_ngram_prepare:
            from vllm_ascend.ops.single_token_ngram import initialize_single_token_ngram

            initialize_single_token_ngram(device)

        # Piecewise prefill leaves the ordinary FULL decode ABI unchanged.
        mode = vllm_config.compilation_config.cudagraph_mode
        full_decode = mode == CUDAGraphMode.FULL_DECODE_ONLY or (
            mode == CUDAGraphMode.FULL_AND_PIECEWISE and vllm_config.speculative_config is None
        )
        self._decode_metadata_graph = None
        if (
            getattr(get_ascend_config(), "enable_single_token_metadata_graph", False)
            and vllm_config.speculative_config is None
            and vllm_config.lora_config is None
            and vllm_config.kv_transfer_config is None
            and vllm_config.parallel_config.prefill_context_parallel_size == 1
            and vllm_config.parallel_config.decode_context_parallel_size == 1
            and vllm_config.parallel_config.data_parallel_size == 1
            and full_decode
        ):
            from .decode_metadata_graph import SingleTokenMetadataGraph

            self._decode_metadata_graph = SingleTokenMetadataGraph()

        self._ordinary_batch_metadata_graphs = None
        if (
            self._decode_metadata_graph is not None
            and getattr(get_ascend_config(), "enable_small_query_metadata_graph", False) is True
            and vllm_config.parallel_config.pipeline_parallel_size == 1
            and not get_ascend_config().sparse_kv_offload_config.enabled
        ):
            from .batch_metadata_graph import OrdinaryBatchMetadataGraphs

            self._ordinary_batch_metadata_graphs = OrdinaryBatchMetadataGraphs()

        from .qsa import _is_dflash2_k7

        self._mtp_full_prepare_graph = None
        self._dflash_full_prepare_graph = None
        speculative = vllm_config.speculative_config
        self._dflash2_k7 = _is_dflash2_k7(speculative)
        mtp_k2 = speculative is not None and speculative.method == "mtp" and vllm_config.num_speculative_tokens == 2
        if (
            getattr(get_ascend_config(), "enable_speculative_metadata_graph", False) is True
            and (mtp_k2 or (self._dflash2_k7 and not speculative.enable_adaptive_verification))
            and vllm_config.lora_config is None
            and vllm_config.kv_transfer_config is None
            and vllm_config.parallel_config.prefill_context_parallel_size == 1
            and vllm_config.parallel_config.decode_context_parallel_size == 1
            and vllm_config.parallel_config.pipeline_parallel_size == 1
            and vllm_config.parallel_config.data_parallel_size == 1
            and not get_ascend_config().sparse_kv_offload_config.enabled
            and vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
        ):
            from .mtp_metadata_graph import DFlashK7MetadataGraph, MTPK2MetadataGraph

            if mtp_k2:
                self._mtp_full_prepare_graph = MTPK2MetadataGraph()
            else:
                self._dflash_full_prepare_graph = DFlashK7MetadataGraph()

        if (
            (get_ascend_config().enable_embedding_graph
             or get_ascend_config().enable_small_query_embedding_graph)
            and vllm_config.lora_config is None
            and not embedding_tp_enable()
            and vllm_config.parallel_config.prefill_context_parallel_size == 1
            and vllm_config.parallel_config.decode_context_parallel_size == 1
            and full_decode
        ):
            from .embedding_graph import SingleTokenEmbeddingGraph

            language_model = getattr(model, "language_model", model)
            embedding = getattr(getattr(language_model, "model", None), "embed_tokens", None)
            if embedding is not None and hasattr(embedding, "weight"):
                if get_ascend_config().enable_embedding_graph:
                    from .bucket_embedding_graph import make_bucket_embedding_graphs

                    self._embedding_graph = SingleTokenEmbeddingGraph(model.embed_input_ids, embedding)
                    self._bucket_embedding_graphs = make_bucket_embedding_graphs(
                        vllm_config, model.embed_input_ids, embedding,
                    )
                spec = vllm_config.speculative_config
                dflash_k7 = spec is not None and spec.method == "dflash" and vllm_config.num_speculative_tokens == 7
                if (
                    get_ascend_config().enable_small_query_embedding_graph
                    and spec is not None and (spec.method == "mtp" or dflash_k7)
                    and vllm_config.parallel_config.data_parallel_size == 1
                    and vllm_config.parallel_config.pipeline_parallel_size == 1
                ):
                    # One staging/weight owner per fixed query width. Capture is
                    # reached by the same CPU batch predicate on every TP rank.
                    self._small_query_embedding_graphs = {
                        rows: SingleTokenEmbeddingGraph(model.embed_input_ids, embedding)
                        for rows in ((8,) if dflash_k7 else (2, 3, 4))
                    }
        if self.uses_ngram_embedding:
            # MRV2 constructs model state inside the discardable weights pool.
            # Expose immutable PLE offsets to the worker's level-2 buffer backup.
            model.register_buffer("_qwen4_exp_ngram_context_offsets", self.ngram_context_offsets, persistent=False)
        from vllm.config import get_layers_from_vllm_config

        from .qsa import AscendQwen4ExpQSAAttention

        layers = get_layers_from_vllm_config(vllm_config, AscendQwen4ExpQSAAttention)
        self.qsa_prepared_input_adapter = Qwen4ExpPreparedInputAdapter(
            layers.values(), enable_joint_target=self._mtp_full_prepare_graph is not None,
            vllm_config=vllm_config,
        )
        adapter = self.qsa_prepared_input_adapter
        self._short_context_b1_graph_enabled = (
            bool(adapter._layers) and self._short_context_b1_runtime_supported()
            and short_context_b1_enabled(vllm_config, get_ascend_config())
        )
        request_sizes = tuple(vllm_config.compilation_config.decode_cudagraph_capture_request_sizes or ())
        if (
            getattr(get_ascend_config(), "enable_small_query_metadata_graph", False) is True
            and vllm_config.speculative_config is None
            and vllm_config.lora_config is None
            and vllm_config.kv_transfer_config is None
            and vllm_config.parallel_config.prefill_context_parallel_size == 1
            and vllm_config.parallel_config.decode_context_parallel_size == 1
            and vllm_config.parallel_config.pipeline_parallel_size == 1
            and vllm_config.parallel_config.data_parallel_size == 1
            and not get_ascend_config().sparse_kv_offload_config.enabled
            and full_decode
            and request_sizes and all(int(size) > 0 for size in request_sizes)
            and any(int(size) > 1 for size in request_sizes)
            and adapter._layers
        ):
            adapter.configure_bucket_graphs(request_sizes)
        templates, joint = adapter._m3_gbsa_templates, adapter._m3_joint_owner
        if templates is not None and templates.available:
            model.register_buffer("_ascend_m3_gbsa_provider_templates", templates.bank, persistent=False)
        if joint is not None and joint.available:
            for name in ("metadata_pool", "length_pool", "cu_q"):
                model.register_buffer("_ascend_m3_gbsa_consumer_" + name, getattr(joint, name), persistent=False)
        if self.uses_ngram_embedding and vllm_config.parallel_config.prefill_context_parallel_size > 1:
            # DualChunkSwap can put two segments of each request on one rank.
            capacity = 2 * self.max_num_reqs
            self.ngram_context = self.ngram_context.new_full(
                (capacity, self.ngram_context_len), self.ngram_eos_token_id
            )
            self.ple_query_start_loc = self.ple_query_start_loc.new_zeros(capacity + 1)
        self._remote_ple_layers = []
        from .ple_embedding import AscendPLEHostEmbedding, shared_ple_config

        shared = shared_ple_config(vllm_config)
        if shared is not None and shared.backend != "a3":
            for layer in model.modules():
                embedding = getattr(layer, "ngram_embedding", None)
                if isinstance(embedding, AscendPLEHostEmbedding):
                    embedding.bind_preparation()
                    self._remote_ple_layers.append(layer)

    def capture_inner_cudagraphs(
        self, input_buffers, block_tables, attn_groups, kv_cache_config, stream=None,
    ) -> None:
        super().capture_inner_cudagraphs(input_buffers, block_tables, attn_groups, kv_cache_config, stream)
        adapter = getattr(self, "qsa_prepared_input_adapter", None)
        if adapter is not None:
            adapter.capture_bucket_graphs(stream)
        bank = getattr(self, "_bucket_embedding_graphs", None)
        if bank is not None:
            output = self.encoder_runner.inputs_embeds if self.supports_mm_inputs else self.inputs_embeds
            bank.capture(input_buffers.input_ids, output, stream)

    def warmup_prefill_graphs(self, runner) -> None:
        """Populate the single-request attention segments before serving traffic."""
        from vllm.forward_context import BatchDescriptor, set_forward_context
        from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
        from vllm_ascend.compilation.passes.qwen4_prefill_hc import supports_prefill_hc
        from vllm_ascend.worker.v2.input_batch import AscendInputBatch

        config = self.vllm_config
        if (not supports_prefill_hc(config) or config.kv_transfer_config is not None
                or runner.cudagraph_manager is None or runner.cudagraph_manager.use_breakable_cg):
            return
        sizes = config.compilation_config.prefill_cudagraph_capture_token_sizes or ()
        mode = CUDAGraphMode.PIECEWISE
        for n in sorted(set(sizes) & {128, 256, 512, 768, 1024, 1536, 2048}, reverse=True):
            if n > self.max_model_len:
                continue
            batch = AscendInputBatch.make_dummy(1, n, runner.input_buffers)
            batch.is_prefilling_np[:] = True
            batch.prefill_len_np[:] = n
            batch.has_prefill = True
            batch.decode_graph_eligible = False
            # Use the reserved null block and invalid write slots, as in the
            # outer capture. No live request owns any state at this point.
            tables = runner.block_tables.get_dummy_block_tables(1)
            slots = runner.block_tables.get_dummy_slot_mappings(n)
            inputs = dict(input_ids=batch.input_ids, positions=batch.positions, intermediate_tensors=None)
            inputs.update(self.prepare_dummy_inputs(1, n))
            metadata = self.prepare_attn(
                batch, mode, tables, slots, runner.attn_groups, runner.kv_cache_config, for_capture=False,
            )
            with set_forward_context(
                metadata, config, num_tokens=n, cudagraph_runtime_mode=mode,
                slot_mapping=build_slot_mappings_by_layer(slots, runner.kv_cache_config),
                batch_descriptor=BatchDescriptor(num_tokens=n, num_active_loras=0), is_padding=batch.is_padding,
            ):
                runner.cudagraph_manager.run_pw_graph(runner.model, inputs)

    def prepare_inputs_embeds(
        self, scheduled_encoder_inputs: dict[str, list[int]], input_batch: Any, req_states: Any
    ) -> torch.Tensor:
        bank = getattr(self, "_bucket_embedding_graphs", None)
        if (
            bank is not None and not scheduled_encoder_inputs and self.prompt_embeds_state is None
            and not torch.npu.is_current_stream_capturing()
        ):
            output = self.encoder_runner.inputs_embeds if self.supports_mm_inputs else self.inputs_embeds
            prepared = bank.run(input_batch, output)
            if prepared is not None:
                return prepared
        graph = getattr(self, "_embedding_graph", None)
        if (
            graph is not None
            and not scheduled_encoder_inputs
            and not input_batch.has_prefill
            and input_batch.decode_graph_eligible
            and input_batch.num_reqs == 1
            and input_batch.num_tokens == input_batch.num_tokens_after_padding == 1
            and input_batch.num_draft_tokens == 0
            and self.prompt_embeds_state is None
            and not torch.npu.is_current_stream_capturing()
        ):
            # Decode has no encoder-input rows to merge. Use the same fixed
            # destination as the ordinary MM/text preparation path.
            output = self.encoder_runner.inputs_embeds if self.supports_mm_inputs else self.inputs_embeds
            return graph.run(input_batch.input_ids[:1], output[:1])
        if self._can_prepare_small_query_embedding(scheduled_encoder_inputs, input_batch):
            rows = input_batch.num_tokens
            graph = self._small_query_embedding_graphs[rows]
            output = self.encoder_runner.inputs_embeds if self.supports_mm_inputs else self.inputs_embeds
            return graph.run(input_batch.input_ids[:rows], output[:rows])
        return super().prepare_inputs_embeds(scheduled_encoder_inputs, input_batch, req_states)

    def _can_prepare_small_query_embedding(self, scheduled_encoder_inputs: Any, batch: Any) -> bool:
        """Admit only a fixed, unpadded verification batch using CPU geometry.

        Input IDs are staged afresh on device after accepted/rejected tokens
        have been combined. The drafter's embedding remains in its own model
        graph; this preparation belongs to the target model state only.
        """
        rows = batch.num_tokens
        return (
            rows in self._small_query_embedding_graphs
            and not scheduled_encoder_inputs
            and not batch.is_dummy and not batch.has_prefill
            and batch.decode_graph_eligible
            and batch.num_reqs == batch.num_reqs_after_padding == 1
            and batch.num_tokens_after_padding == rows
            and batch.num_draft_tokens == rows - 1
            and batch.pcp is None and batch.dcp_local_seq_lens is None
            and batch.max_query_len in (None, rows)
            and tuple(batch.query_start_loc_np[:2]) == (0, rows)
            and int(batch.num_scheduled_tokens[0]) == rows
            and not bool(batch.is_prefilling_np[0])
            and (batch.prefill_runs_as_decode_np is None or not bool(batch.prefill_runs_as_decode_np[0]))
            and self.prompt_embeds_state is None
            and batch.input_ids.device.type == "npu"
            and batch.input_ids.dtype in (torch.int32, torch.int64)
            and batch.input_ids.ndim == 1 and batch.input_ids.numel() >= rows
            and not torch.npu.is_current_stream_capturing()
        )

    def prepare_inputs(self, input_batch: Any, req_states: Any) -> dict[str, Any]:
        model_inputs = super().prepare_inputs(input_batch, req_states)
        # Qwen4Exp expands text positions to three MRoPE axes. Prepare the
        # same positions passed to forward to avoid a replay-unsafe QSA gather.
        positions = model_inputs.get("positions", input_batch.positions)
        self.qsa_prepared_input_adapter.prepare_positions(positions, input_batch.num_tokens_after_padding)
        if getattr(self, "_remote_ple_layers", ()):
            from .ple import _ple_ngram_ids_ascend as ple_ngram_ids

            for layer in self._remote_ple_layers:
                if input_batch.num_reqs == 0:
                    layer.ngram_embedding.clear_prepared_rows()
                    continue
                ids = ple_ngram_ids(
                    input_ids=input_batch.input_ids,
                    query_start_loc=model_inputs["query_start_loc"],
                    ngram_context=model_inputs["ngram_context"],
                    layer_multipliers=layer.layer_multipliers,
                    ngram_heads_vocab_sizes=layer.ngram_heads_vocab_sizes,
                    ngram_heads_offsets=layer.ngram_heads_offsets,
                    eos_token_id=layer.eos_token_id,
                    heads_per_ngram=layer.heads_per_ngram,
                )
                layer.ngram_embedding.prepare_rows(ids)
        return model_inputs

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        positions = model_inputs.get("positions")
        if positions is not None:
            self.qsa_prepared_input_adapter.prepare_positions(positions, num_tokens, for_capture=True)
        for layer in self._remote_ple_layers:
            layer.ngram_embedding.clear_prepared_rows()
        return model_inputs

    def requires_eager_decode_graph(
        self, batch_state, req_states, *, num_reqs, num_tokens,
        uniform_token_count, max_query_len, dummy_run=False, context_len=0,
    ) -> bool:
        """Keep long/unsupported B1 requests out of the restricted 32K graph."""
        if not getattr(self, "_short_context_b1_graph_enabled", False) or (num_reqs, num_tokens) != (1, 1):
            return False
        if not self._short_context_b1_runtime_supported():
            return True
        # The bounded graph is used only for admitted <=32K requests.  A
        # long-context B1 request has a separate generic_1m descriptor and
        # must reach dispatch rather than being forced into eager execution.
        return False

    def decode_graph_context_domain(
        self, batch_req_state, req_states, *, num_reqs, num_tokens,
        uniform_token_count, max_query_len, dummy_run, context_len,
    ) -> str | None:
        """Return the metadata ABI domain used by a decode graph.

        The bounded B1 graph owns only the <=32K native QSA/GBSA contract;
        all other shapes use the generic domain.  This value is part of the
        graph descriptor so equal batch shapes cannot cross-replay metadata.
        """
        # Decode descriptors (including varlen token-keyed descriptors) have an
        # explicit generic_1m domain.  Varlen decode deliberately has no
        # uniform_token_count, so do not drop its domain and miss the graph
        # table.  A prefill may also have a single query length, but it is not
        # decode-graph eligible and must remain on the prefill dispatch path.
        if uniform_token_count is None:
            if (
                batch_req_state is None
                or getattr(batch_req_state, "has_prefill", True)
                or not getattr(batch_req_state, "decode_graph_eligible", False)
                or num_tokens <= 0
            ):
                return None
            return "generic_1m"
        if (
            getattr(self, "_short_context_b1_graph_enabled", False)
            and (num_reqs, num_tokens) == (1, 1)
            and short_context_dispatch_admitted(
                batch_req_state,
                req_states,
                num_reqs=num_reqs,
                num_tokens=num_tokens,
                uniform_token_count=uniform_token_count,
                max_query_len=max_query_len,
                context_len=context_len,
                dummy_run=dummy_run,
            )
        ):
            return "short_32k"
        return "generic_1m"

    def _short_context_b1_runtime_supported(self) -> bool:
        return (
            all(getattr(self, name, None) is None for name in (
                "recoverssm", "device_metadata", "decoder_replay", "pcp_manager",
                "_offload_request_states", "_offload_req_ids",
            ))
            and not getattr(self, "_xlite_graph_enabled", False)
        )

    def prepare_attn(
        self, input_batch, cudagraph_mode, block_tables, slot_mappings,
        attn_groups, kv_cache_config, for_capture=False, ubatch_idx=0,
        model_specific_attn_metadata=None,
    ) -> dict[str, Any]:
        from .short_context_decode import (
            short_context_decode_domain,
            short_context_decode_scope,
        )

        if getattr(self, "_dflash2_k7", False):
            from .cpu_length_sync import target_attn_groups_without_dflash

            attn_groups = target_attn_groups_without_dflash(attn_groups, kv_cache_config)

        domain = None
        short_context_b1 = (
            getattr(self, "_short_context_b1_graph_enabled", False)
            and (cudagraph_mode == CUDAGraphMode.FULL or for_capture)
            and getattr(input_batch, "decode_context_domain", None) == "short_32k"
            and (getattr(input_batch, "num_reqs_after_padding", None),
                 getattr(input_batch, "num_tokens_after_padding", None)) == (1, 1)
        )
        if short_context_b1:
            if (
                ubatch_idx != 0 or model_specific_attn_metadata is not None
                or not self._short_context_b1_runtime_supported()
                or (not for_capture and not short_context_prepared_admitted(input_batch, for_capture=False))
            ):
                raise RuntimeError("B1 short-context graph requires a proved CPU sequence bound <=32768 before metadata build")
            domain = short_context_decode_domain(input_batch, self.vllm_config, for_capture=for_capture)
            if domain is None:
                raise RuntimeError("B1 short-context graph rejected unsupported CPU/config metadata before build")
        with short_context_decode_scope(domain):
            return self._prepare_attn_scoped(
                input_batch, cudagraph_mode, block_tables, slot_mappings, attn_groups,
                kv_cache_config, for_capture, ubatch_idx, model_specific_attn_metadata,
                short_context_cache_key=domain.cache_key if domain is not None else None,
            )

    def _prepare_attn_scoped(
        self, input_batch, cudagraph_mode, block_tables, slot_mappings,
        attn_groups, kv_cache_config, for_capture=False, ubatch_idx=0,
        model_specific_attn_metadata=None, short_context_cache_key=None,
    ) -> dict[str, Any]:
        from .qsa import qsa_metadata_build_scope

        full_graph = cudagraph_mode == CUDAGraphMode.FULL
        parent = super().prepare_attn

        def build(batch=input_batch):
            with qsa_metadata_build_scope(full_graph=full_graph):
                metadata = parent(
                    batch, cudagraph_mode, block_tables, slot_mappings,
                    attn_groups, kv_cache_config, for_capture, ubatch_idx,
                    model_specific_attn_metadata,
                )
            adapter = self.qsa_prepared_input_adapter
            bootstrap = False
            if for_capture and self._mtp_full_prepare_graph is not None and adapter._m3_joint_owner is not None:
                from .mtp_metadata_graph import _target_builders, joint_m3_capture_batch

                bootstrap = (joint_m3_capture_batch(batch, for_capture=for_capture)
                             and _target_builders(attn_groups) is not None)
            with adapter.m3_consumer_bootstrap_scope(bootstrap):
                adapter.prepare_attention_metadata(metadata, full_graph=full_graph, for_capture=for_capture)
            return metadata

        spec_cache = getattr(self, "_mtp_full_prepare_graph", None) or getattr(self, "_dflash_full_prepare_graph", None)
        if spec_cache is not None:
            from .mtp_metadata_graph import inactive_kvpp_runtime

            spec_inputs = None
            if (
                full_graph and not for_capture and ubatch_idx == 0
                and model_specific_attn_metadata is None
                and getattr(self, "recoverssm", None) is None
                and getattr(self, "device_metadata", None) is None
                and getattr(self, "decoder_replay", None) is None
                and getattr(self, "pcp_manager", None) is None
                and inactive_kvpp_runtime(getattr(self, "kvpp_runtime", None))
                and getattr(self, "_offload_request_states", None) is None
                and getattr(self, "_offload_req_ids", None) is None
                and not getattr(self, "_xlite_graph_enabled", False)
                and not torch.npu.is_current_stream_capturing()
            ):
                spec_inputs = spec_cache.prepare(
                    self, input_batch, block_tables, slot_mappings, attn_groups, kv_cache_config
                )
            if spec_inputs is not None:
                metadata = spec_cache.run_full(spec_inputs, build)
                self.attn_metadata = metadata
                self._decoder_replay_common_metadata = {}
                return metadata
            spec_cache.invalidate_for(attn_groups)

        ordinary = getattr(self, "_ordinary_batch_metadata_graphs", None)
        if ordinary is not None:
            ordinary_inputs = None
            if (
                full_graph and not for_capture and ubatch_idx == 0
                and model_specific_attn_metadata is None
                and self._short_context_b1_runtime_supported()
                and not torch.npu.is_current_stream_capturing()
            ):
                from .mtp_metadata_graph import inactive_kvpp_runtime

                if inactive_kvpp_runtime(getattr(self, "kvpp_runtime", None)):
                    ordinary_inputs = ordinary.prepare(
                        self, input_batch, block_tables, slot_mappings,
                        attn_groups, kv_cache_config,
                    )
            if ordinary_inputs is not None:
                m1_cache = getattr(self, "_decode_metadata_graph", None)
                if m1_cache is not None:
                    m1_cache.invalidate()
                metadata = ordinary.run(ordinary_inputs, build)
                self.attn_metadata = metadata
                self._decoder_replay_common_metadata = {}
                return metadata
            ordinary.invalidate()

        cache = getattr(self, "_decode_metadata_graph", None)
        eligible = None
        if (
            cache is not None and full_graph and not for_capture and ubatch_idx == 0
            and model_specific_attn_metadata is None
            and getattr(self, "recoverssm", None) is None
            and getattr(self, "device_metadata", None) is None
            and getattr(self, "decoder_replay", None) is None
            and not getattr(self, "_xlite_graph_enabled", False)
            and not torch.npu.is_current_stream_capturing()
        ):
            from .decode_metadata_graph import single_decode_inputs

            eligible = single_decode_inputs(input_batch, block_tables, slot_mappings)
        if eligible is None:
            if cache is not None:
                cache.invalidate()
            metadata = build()
        else:
            key, inputs = eligible
            key = (key, short_context_cache_key, id(kv_cache_config),
                   tuple(tuple(id(group) for group in groups) for groups in attn_groups))
            metadata = cache.run(key, inputs, build)
            # Replay reuses host classification and persistent GPU buffers;
            # these are the only parent side effects on the admitted path.
            self.attn_metadata = metadata
            self._decoder_replay_common_metadata = {}
        return metadata

    def _uses_global_mamba_pcp(self) -> bool:
        return True

    def _prepare_ngram_context(self, input_batch, req_states):
        if getattr(input_batch, "is_dummy", False):
            return super()._prepare_ngram_context(input_batch, req_states)
        if input_batch.pcp is None:
            from vllm_ascend.ops.triton.qwen4_exp.ngram_context import prepare_ngram_context

            return prepare_ngram_context(
                self.ngram_context, input_batch.idx_mapping, req_states.num_computed_tokens.gpu,
                req_states.all_token_ids.gpu, input_batch.num_reqs, self.ngram_eos_token_id,
            )
        num_reqs = input_batch.num_reqs
        context = self.ngram_context[: input_batch.num_reqs_after_padding]
        context.fill_(self.ngram_eos_token_id)
        if num_reqs:
            # Each local segment starts at its own position in the request.
            starts = input_batch.seq_lens[:num_reqs] - input_batch.query_start_loc[: num_reqs + 1].diff()
            indices = starts.long().unsqueeze(1) + self.ngram_context_offsets
            requests = input_batch.idx_mapping[:num_reqs].long().unsqueeze(1)
            history = req_states.all_token_ids.gpu[requests, indices.clamp_min(0)]
            context[:num_reqs].copy_(torch.where(indices >= 0, history, self.ngram_eos_token_id))
        return context

    def initialize_spec_cpu_length_sync(self, runner: Any) -> None:
        """Bind length consumers once, after target and draft KV initialization."""
        from vllm_ascend.models.qwen4_exp.cpu_length_sync import can_skip_qwen_cpu_length_sync

        self._skip_spec_cpu_length_sync = False
        if not can_skip_qwen_cpu_length_sync(runner):
            return
        stream = getattr(runner, "num_computed_tokens_stream", None)
        if stream is None or not callable(getattr(stream, "synchronize", None)):
            return
        # Retire any profiling/previous-initialization copy before dropping
        # both its producer and consumer. This runs once, never per token.
        stream.synchronize()
        self._skip_spec_cpu_length_sync = True

    def can_skip_spec_cpu_length_sync(self) -> bool:
        """Keep the D2H producer and consumer on the same stable decision."""
        return getattr(self, "_skip_spec_cpu_length_sync", False) is True


__all__ = ["AscendQwen4ExpModelState"]
