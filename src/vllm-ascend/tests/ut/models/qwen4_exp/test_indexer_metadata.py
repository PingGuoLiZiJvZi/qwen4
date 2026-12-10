# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.qwen4_exp import indexer_metadata as module


def common():
    return SimpleNamespace(
        num_reqs=1, num_actual_tokens=1, max_query_len=1,
        query_start_loc_cpu=torch.tensor([0, 1], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        seq_lens=torch.tensor([4096], dtype=torch.int32),
        block_table_tensor=torch.tensor([[3, 1]], dtype=torch.int32),
        max_seq_len=32768, pcp_context=None,
    )


@pytest.mark.parametrize('circular', [False, True])
def test_one_token_builder_preserves_dynamic_inputs_and_fields(monkeypatch, circular):
    builder = object.__new__(module.AscendQSAIndexerMetadataBuilder)
    builder.reorder_batch_threshold = 1
    builder.is_circular_buffer = circular
    builder.compress_ratio = 1 if circular else 4
    builder.storage_block_size = 4 if circular else 32
    builder.kv_cache_spec = SimpleNamespace(block_size=4)
    builder.request_capacity = 4
    builder.k_work_metadata_buffer = torch.empty((0 if circular else 16, 2), dtype=torch.int32)
    for name in ('token_to_req_buffer', 'logical_positions_buffer', 'visible_blocks_buffer', 'slot_mapping_buffer'):
        setattr(builder, name, torch.empty(16, dtype=torch.int64))
    kernel = Mock(return_value=tuple(torch.empty(1, dtype=torch.int64) for _ in range(4)))
    monkeypatch.setattr(module, 'build_qsa_metadata', kernel)
    m = common()
    result = builder.build(0, m)
    assert (result.num_decodes, result.num_prefills, result.decode_query_len) == (1, 0, 1)
    assert result.seq_lens is m.seq_lens and result.block_table is m.block_table_tensor
    assert result.slot_mapping is kernel.return_value[3]
    assert result.k_work_metadata.shape == (0 if circular else 1, 2)
    assert kernel.call_args.kwargs['circular_buffer_size'] == (4 if circular else 0)
    assert kernel.call_args.kwargs['request_capacity'] == (None if circular else 4)
    m.seq_lens.add_(1)
    m.block_table_tensor.fill_(7)
    builder.build(0, m)
    assert kernel.call_args.args[0] is m
    assert kernel.call_count == 2


@pytest.mark.parametrize('unsupported', ['batch', 'tokens', 'query', 'offset', 'pcp'])
def test_other_layouts_keep_upstream_builder(monkeypatch, unsupported):
    builder = object.__new__(module.AscendQSAIndexerMetadataBuilder)
    builder.reorder_batch_threshold = 1
    fallback = Mock(return_value=object())
    monkeypatch.setattr(module.QSAIndexerMetadataBuilder, 'build', fallback)
    m = common()
    if unsupported == 'batch':
        m.num_reqs = 2
    elif unsupported == 'tokens':
        m.num_actual_tokens = 2
    elif unsupported == 'query':
        m.max_query_len = 2
    elif unsupported == 'offset':
        m.query_start_loc_cpu = torch.tensor([1, 2], dtype=torch.int32)
    else:
        m.pcp_context = object()
    assert builder.build(0, m, True) is fallback.return_value
    fallback.assert_called_once_with(0, m, True)
