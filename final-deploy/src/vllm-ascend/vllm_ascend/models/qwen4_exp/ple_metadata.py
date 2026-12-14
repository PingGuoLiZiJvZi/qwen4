# SPDX-License-Identifier: Apache-2.0
"""Ascend PLE metadata with a bounded, graph-stable decode preparation path."""

from typing import Any

import torch
from vllm.v1.attention.backends.short_conv_attn import (
    PleShortConvAttentionBackend,
    PleShortConvAttentionMetadata,
    PleShortConvAttentionMetadataBuilder,
)

from vllm_ascend.ops.triton.ple_decode_metadata import prepare_ple_decode_metadata


class AscendPLEMetadataBuilder(PleShortConvAttentionMetadataBuilder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Both the native capture path and this preparation write the same
        # buffers. Never replace their storage when requests or pages change.
        self._single_decode_states = self.state_indices_tensor_d[:1]
        self._single_decode_state_vector = self._single_decode_states[:, 0]
        self._empty_prefill_states = self._single_decode_state_vector[:0]
        self._single_decode_initial = self.has_initial_states_d[:1]

    def _can_prepare_single_decode(self, m, num_decode_draft_tokens_cpu) -> bool:
        return (
            not self.use_spec_decode
            and not self.use_replayssm
            and self.use_full_cuda_graph
            and self.decode_cudagraph_max_bs >= 1
            and m.num_reqs == m.num_actual_tokens == m.max_query_len == 1
            and getattr(m, "pcp_context", None) is None
            and num_decode_draft_tokens_cpu is None
            and m.is_prefilling is not None
            and m.is_prefilling.device.type == "cpu"
            and m.is_prefilling.numel() == 1
            and not bool(m.is_prefilling[0])
            and m.query_start_loc_cpu.device.type == "cpu"
            and m.query_start_loc_cpu.tolist() == [0, 1]
            and m.block_table_tensor.device.type == "npu"
            and m.block_table_tensor.ndim == 2
            and m.block_table_tensor.shape[0] == 1
            and m.block_table_tensor.dtype == torch.int32
            and m.seq_lens.device == m.query_start_loc.device == m.block_table_tensor.device
            and m.seq_lens.dtype == m.query_start_loc.dtype == torch.int32
            and m.seq_lens.shape == (1,)
            and m.query_start_loc.shape == (2,)
            and m.seq_lens.is_contiguous()
            and m.query_start_loc.is_contiguous()
        )

    def _build_non_spec_metadata(
        self,
        common_prefix_len,
        common_attn_metadata,
        fast_build,
        num_decode_draft_tokens_cpu,
        **kwargs: Any,
    ) -> PleShortConvAttentionMetadata:
        m = common_attn_metadata
        if not self._can_prepare_single_decode(m, num_decode_draft_tokens_cpu):
            return super()._build_non_spec_metadata(
                common_prefix_len, m, fast_build, num_decode_draft_tokens_cpu, **kwargs
            )
        prepare_ple_decode_metadata(
            m.block_table_tensor, m.seq_lens, m.query_start_loc,
            self._single_decode_states, self._single_decode_initial,
            self.kv_cache_spec.block_size,
            self.vllm_config.cache_config.enable_prefix_caching,
        )
        return self.metadata_cls(
            num_prefills=0, num_prefill_tokens=0, num_decodes=1, num_decode_tokens=1,
            num_reqs=1, has_initial_states_p=None, query_start_loc_p=None,
            state_indices_tensor_p=self._empty_prefill_states, state_indices_tensor_d=self._single_decode_states,
            query_start_loc_d=None, num_accepted_tokens=None, seq_lens=m.seq_lens,
            num_actual_tokens=1, query_start_loc=m.query_start_loc,
            non_spec_query_start_loc=m.query_start_loc,
            state_indices_tensor=self._single_decode_state_vector,
            has_initial_states_d=self._single_decode_initial,
        )


class AscendPLEBackend(PleShortConvAttentionBackend):
    @staticmethod
    def get_builder_cls() -> type[AscendPLEMetadataBuilder]:
        return AscendPLEMetadataBuilder
