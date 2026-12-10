# SPDX-License-Identifier: Apache-2.0
"""Exact native metadata equivalence across state pages and graph replays."""
from dataclasses import fields
from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.v1.attention.backends.short_conv_attn import PleShortConvAttentionMetadataBuilder
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_ascend.models.qwen4_exp.ple_metadata import AscendPLEMetadataBuilder


def make_builder(prefix_caching=True):
    builder = object.__new__(AscendPLEMetadataBuilder)
    builder.use_spec_decode = builder.use_replayssm = builder.use_replayssm_trackers = False
    builder.use_flashinfer_replayssm = False
    builder.use_full_cuda_graph = True
    builder.decode_cudagraph_max_bs = 1
    builder.num_spec = builder.num_spec_tokens = builder.num_speculative_blocks = 0
    builder.reorder_batch_threshold = 1
    builder.decode_bc_pre_scratch = None
    builder.kv_cache_spec = MambaSpec(block_size=256, shapes=((4, 8),), dtypes=(torch.bfloat16,))
    builder.vllm_config = SimpleNamespace(cache_config=SimpleNamespace(enable_prefix_caching=prefix_caching))
    builder.compilation_config = SimpleNamespace(cudagraph_mode=SimpleNamespace(has_full_cudagraphs=lambda: True))
    builder.state_indices_tensor_d = torch.empty((1, 1), dtype=torch.int32, device="npu")
    builder.has_initial_states_d = torch.empty(1, dtype=torch.bool, device="npu")
    builder._single_decode_states = builder.state_indices_tensor_d[:1]
    builder._single_decode_state_vector = builder._single_decode_states[:, 0]
    builder._empty_prefill_states = builder._single_decode_state_vector[:0]
    builder._single_decode_initial = builder.has_initial_states_d[:1]
    return builder


def make_common():
    # Exercise a strided column table as well as non-monotonic physical IDs.
    table = torch.arange(128, dtype=torch.int32, device="npu").flip(0).reshape(1, 128)[:, ::2]
    m = SimpleNamespace(
        num_reqs=1, num_actual_tokens=1, max_query_len=1, pcp_context=None,
        block_table_tensor=table, seq_lens=torch.tensor([4096], dtype=torch.int32, device="npu"),
        seq_lens_cpu_upper_bound=torch.tensor([4096], dtype=torch.int32),
        is_prefilling=torch.tensor([False]),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device="npu"),
        query_start_loc_cpu=torch.tensor([0, 1], dtype=torch.int32),
    )
    m.compute_num_computed_tokens = lambda: m.seq_lens - torch.diff(m.query_start_loc)
    return m


def build_native(builder, m):
    return PleShortConvAttentionMetadataBuilder._build_non_spec_metadata(builder, 0, m, False, None)


@pytest.mark.parametrize("prefix_caching", [False, True])
def test_native_equivalence_and_dynamic_graph(prefix_caching):
    torch.npu.set_device(0)
    builder, reference_builder = make_builder(prefix_caching), make_builder(prefix_caching)
    m = make_common()
    actual = builder._build_non_spec_metadata(0, m, False, None)
    expected = build_native(reference_builder, m)
    for field in fields(actual):
        a, b = getattr(actual, field.name), getattr(expected, field.name)
        if isinstance(a, torch.Tensor):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        else:
            assert a == b, field.name
    state_ptr = actual.state_indices_tensor.data_ptr()
    initial_ptr = actual.has_initial_states_d.data_ptr()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, auto_dispatch_capture=True):
        output_states = actual.state_indices_tensor.clone()
        output_initial = actual.has_initial_states_d.clone()
    for request, length in enumerate([0, 1, 4095, 4096, 4097, 4352, 4353, 8192, 8193]):
        m.seq_lens.fill_(length)
        m.seq_lens_cpu_upper_bound.fill_(length)
        # New requests can reuse the same tensor addresses with entirely new slots.
        m.block_table_tensor.add_(3)
        actual = builder._build_non_spec_metadata(0, m, False, None)
        expected = build_native(reference_builder, m)
        graph.replay()
        torch.npu.synchronize()
        assert actual.state_indices_tensor.data_ptr() == state_ptr
        assert actual.has_initial_states_d.data_ptr() == initial_ptr
        torch.testing.assert_close(output_states, expected.state_indices_tensor, rtol=0, atol=0)
        torch.testing.assert_close(output_initial, expected.has_initial_states_d, rtol=0, atol=0)
    graph.reset()
