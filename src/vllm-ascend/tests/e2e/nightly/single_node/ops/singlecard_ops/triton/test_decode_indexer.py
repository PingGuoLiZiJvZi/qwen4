# SPDX-License-Identifier: Apache-2.0
"""Paged BF16 selection, dynamic graph metadata and unsupported layouts."""
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch_npu  # noqa: F401
import cann_ops_transformer  # noqa: F401

from vllm_ascend.models.qwen4_exp.lightning_indexer import qsa_select_paged_tokens_lightning_v2
from vllm_ascend.models.qwen4_exp import lightning_indexer as selector_module
from vllm_ascend.ops.triton.qwen4_exp.decode_indexer import supports_single_token_indexer


def make_inputs():
    torch.npu.set_device(0)
    torch.manual_seed(101)
    query = torch.randn((1, 4, 128), device="npu", dtype=torch.bfloat16)
    # 8192 compressed keys, with physical holes between pages.
    cache = torch.randn((512, 32, 1, 128), device="npu", dtype=torch.bfloat16)[::2]
    table = torch.randperm(256, device="npu", dtype=torch.int32).reshape(1, -1)
    lengths = torch.tensor([4099], device="npu", dtype=torch.int32)
    metadata = SimpleNamespace(
        seq_lens=lengths, block_table=table,
        query_start_loc=torch.tensor([0, 1], device="npu", dtype=torch.int32),
        logical_positions=lengths.long() - 1,
        token_to_req=torch.zeros(1, device="npu", dtype=torch.int32),
        num_actual_tokens=1, max_seq_len=32768,
    )
    return query, cache, metadata


def select(query, cache, metadata, enabled, out=None):
    return qsa_select_paged_tokens_lightning_v2(
        query, cache, metadata, 2048, 4, out,
        single_token_indexer=enabled,
    )


def assert_same_selection(actual, expected, length):
    valid = min(length // 4, 512)
    # Equal-score ordering can differ between top-k implementations. Compare
    # selected groups as a set; non-tied thresholds must select the same set.
    torch.testing.assert_close(actual[0, :valid].sort().values, expected[0, :valid].sort().values, rtol=0, atol=0)
    torch.testing.assert_close(actual[0, valid:], expected[0, valid:], rtol=0, atol=0)


def test_paged_selection_dynamic_graph():
    query, cache, metadata = make_inputs()
    with patch.object(selector_module, "select_single_token_groups", wraps=selector_module.select_single_token_groups) as selected:
        actual = select(query, cache, metadata, True)
        selected.assert_called_once()
    # First call prepares a LI metadata workspace. Keep it outside capture;
    # both paths share this existing ABI, including fallback.
    from vllm_ascend.ops.triton.qwen4_exp.lightning_v2_prepare import prepare_qsa_lightning_v2_inputs
    w, cu, compressed, residual = prepare_qsa_lightning_v2_inputs(query, metadata.seq_lens, metadata.query_start_loc, 4)
    schedule = torch.ops.cann_ops_transformer.lightning_indexer_metadata(
        4, 1, 128, 512, batch_size=1, cu_seqlens_q=cu, seqused_k=compressed,
        cmp_residual_k=residual, layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=4,
    )
    metadata.qsa_num_live_tokens = 1
    metadata.qsa_score_weights = w
    metadata.qsa_cu_seqlens_q = cu
    metadata.qsa_compressed_lengths = compressed
    metadata.qsa_residual_lengths = residual
    metadata.qsa_lightning_v2_metadata = schedule
    assert supports_single_token_indexer(query, cache, w, metadata.block_table, metadata.seq_lens, 32768)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, auto_dispatch_capture=True):
        actual = select(query, cache, metadata, True)
    for length in (1, 2047, 2048, 4095, 4096, 4099, 8192, 8193, 32768):
        metadata.seq_lens.fill_(length)
        metadata.logical_positions.fill_(length - 1)
        compressed.fill_(length // 4)
        residual.fill_(length % 4)
        # Same allocations, new query/weights/cache table contents.
        query.mul_(0.95)
        metadata.block_table.copy_(metadata.block_table.roll(1, 1))
        schedule.copy_(torch.ops.cann_ops_transformer.lightning_indexer_metadata(
            4, 1, 128, 512, batch_size=1, cu_seqlens_q=cu, seqused_k=compressed,
            cmp_residual_k=residual, layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=4,
        ))
        graph.replay()
        expected = select(query, cache, metadata, False)
        torch.npu.synchronize()
        assert_same_selection(actual, expected, length)
    query.zero_()
    graph.replay()
    torch.npu.synchronize()
    ids = actual[0, :512].cpu()
    # Every group has the same score; the API does not promise which tied
    # group is selected. Still require 512 distinct, valid compressed groups.
    assert ids.unique().numel() == 512
    assert ids.min() >= 0 and ids.max() < 8192
    graph.reset()


def test_indexer_unsupported_metadata():
    query, cache, metadata = make_inputs()
    w = torch.ones((1, 4), device="npu", dtype=torch.float32)
    args = (query, cache, w, metadata.block_table, metadata.seq_lens, 32768)
    assert supports_single_token_indexer(*args)
    assert not supports_single_token_indexer(query.expand(2, -1, -1), *args[1:])
    assert not supports_single_token_indexer(query.float(), *args[1:])
    assert not supports_single_token_indexer(query, cache, w, metadata.block_table[:, ::2], metadata.seq_lens, 32768)
    assert not supports_single_token_indexer(*args[:-1], 65536)
