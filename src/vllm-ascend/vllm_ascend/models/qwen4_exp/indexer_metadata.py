# SPDX-License-Identifier: Apache-2.0
"""Avoid CPU tensor classification for an unpadded one-token QSA suffix."""

from vllm.models.qwen4_exp.common.qsa_indexer import (
    QSAIndexerMetadata,
    QSAIndexerMetadataBuilder,
    build_qsa_metadata,
)


from .short_context_decode import bounded_qsa_common_metadata, mark_short_context_metadata


class AscendQSAIndexerMetadataBuilder(QSAIndexerMetadataBuilder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from vllm_ascend.ascend_config import get_ascend_config

        self._native_single_qsa_metadata = None
        if get_ascend_config().enable_native_single_token_qsa_metadata:
            from vllm_ascend.ops.native_single_qsa_metadata import get_native_single_qsa_metadata

            self._native_single_qsa_metadata = get_native_single_qsa_metadata(self.token_to_req_buffer.device)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        role = "compressed" if not self.is_circular_buffer and self.compress_ratio == 4 else "raw"
        m = bounded_qsa_common_metadata(common_attn_metadata, role=role)
        if not (
            self.reorder_batch_threshold is not None and self.reorder_batch_threshold >= 1
            and m.num_reqs == m.num_actual_tokens == m.max_query_len == 1
            and m.query_start_loc_cpu.device.type == "cpu"
            and m.query_start_loc_cpu.shape == (2,)
            and m.query_start_loc_cpu.tolist() == [0, 1]
            and m.query_start_loc.shape == (2,)
            and m.seq_lens.shape == (1,)
            and m.block_table_tensor.shape[0] == 1
            and getattr(m, "pcp_context", None) is None
        ):
            return super().build(common_prefix_len, m, fast_build)
        # Upstream split_decodes_and_prefills classifies this exact geometry
        # as one decode, including short extends. No CPU diff/nonzero/all
        # tensors are needed to establish a uniform query length of one.
        build_k_work = not self.is_circular_buffer and self.compress_ratio != 1
        k_work = self.k_work_metadata_buffer[:1] if build_k_work else self.k_work_metadata_buffer
        engine = getattr(self, "_native_single_qsa_metadata", None)
        prepared = engine.try_build(m, self, k_work) if engine is not None else None
        if prepared is None:
            prepared = build_qsa_metadata(
                m, self.token_to_req_buffer, self.logical_positions_buffer,
                self.visible_blocks_buffer, self.slot_mapping_buffer,
                storage_block_size=self.storage_block_size,
                compress_ratio=self.compress_ratio,
                circular_buffer_size=self.kv_cache_spec.block_size if self.is_circular_buffer else 0,
                k_work_metadata_buffer=k_work if build_k_work else None,
                request_capacity=self.request_capacity if build_k_work else None,
            )
        token_to_req, positions, visible_blocks, slots = prepared
        metadata = QSAIndexerMetadata(
            block_table=m.block_table_tensor, slot_mapping=slots, seq_lens=m.seq_lens,
            query_start_loc=m.query_start_loc, token_to_req=token_to_req,
            logical_positions=positions, visible_blocks=visible_blocks, k_work_metadata=k_work,
            num_actual_tokens=1, num_decodes=1, num_decode_tokens=1,
            num_prefills=0, num_prefill_tokens=0, max_query_len=1,
            decode_query_len=1, max_seq_len=m.max_seq_len,
            storage_block_size=self.storage_block_size, compress_ratio=self.compress_ratio,
        )
        return mark_short_context_metadata(metadata) if m is not common_attn_metadata else metadata
