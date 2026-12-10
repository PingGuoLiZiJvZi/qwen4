# SPDX-License-Identifier: Apache-2.0
"""Compare all QSA metadata fields and dynamic replay with the upstream builder."""
from dataclasses import fields
from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.models.qwen4_exp.common.qsa_indexer import QSAIndexerMetadataBuilder

from vllm_ascend.models.qwen4_exp.indexer_metadata import AscendQSAIndexerMetadataBuilder


def make_common():
    return SimpleNamespace(
        num_reqs=1, num_actual_tokens=1, max_query_len=1, max_seq_len=32768,
        query_start_loc_cpu=torch.tensor([0, 1], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device='npu', dtype=torch.int32),
        seq_lens=torch.tensor([4095], device='npu', dtype=torch.int32),
        slot_mapping=torch.tensor([3], device='npu', dtype=torch.int64),
        block_table_tensor=(torch.arange(256, device='npu', dtype=torch.int32) % 32).reshape(1, 256),
        pcp_context=None,
    )


def make_builder(circular):
    builder = object.__new__(AscendQSAIndexerMetadataBuilder)
    builder.reorder_batch_threshold = 1
    builder.is_circular_buffer = circular
    builder.compress_ratio = 1 if circular else 4
    builder.storage_block_size = 4 if circular else 32
    builder.kv_cache_spec = SimpleNamespace(block_size=4)
    builder.request_capacity = 4
    for name, dtype in (
        ('token_to_req_buffer', torch.int32), ('logical_positions_buffer', torch.int64),
        ('visible_blocks_buffer', torch.int32), ('slot_mapping_buffer', torch.int64),
    ):
        setattr(builder, name, torch.empty(16, dtype=dtype, device='npu'))
    builder.k_work_metadata_buffer = torch.empty((0 if circular else 16, 2), dtype=torch.int32, device='npu')
    return builder


def assert_metadata_equal(actual, expected):
    for field in fields(expected):
        left, right = getattr(actual, field.name), getattr(expected, field.name)
        if isinstance(right, torch.Tensor):
            assert torch.equal(left, right), field.name
        else:
            assert left == right, field.name


@pytest.mark.parametrize('circular', [False, True])
def test_one_token_metadata_and_graph_page_changes(circular):
    torch.npu.set_device(0)
    m = make_common()
    native, candidate = make_builder(circular), make_builder(circular)
    expected = QSAIndexerMetadataBuilder.build(native, 0, m)
    actual = candidate.build(0, m)
    assert_metadata_equal(actual, expected)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, auto_dispatch_capture=True):
        actual = candidate.build(0, m)
    for length in (4096, 4097, 8193):
        m.seq_lens.fill_(length)
        m.block_table_tensor.add_(1).remainder_(32)
        m.slot_mapping.add_(3)
        graph.replay()
        expected = QSAIndexerMetadataBuilder.build(native, 0, m)
        assert_metadata_equal(actual, expected)
    graph.reset()
