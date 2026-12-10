# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.qwen4_exp.ple_metadata import AscendPLEMetadataBuilder


@pytest.mark.parametrize("unsupported", [None, "prefill", "spec", "replay", "pcp", "padded", "offset", "cpu"])
def test_single_decode_guard(unsupported):
    builder = object.__new__(AscendPLEMetadataBuilder)
    builder.use_spec_decode = builder.use_replayssm = False
    builder.use_full_cuda_graph = True
    builder.decode_cudagraph_max_bs = 1
    device = torch.device("privateuseone:0")

    def tensor(shape):
        value = Mock()
        value.device = SimpleNamespace(type="npu")
        value.dtype = torch.int32
        value.shape, value.ndim = shape, len(shape)
        value.is_contiguous.return_value = True
        return value

    table, lengths, query = tensor((1, 64)), tensor((1,)), tensor((2,))
    lengths.device = query.device = table.device
    m = SimpleNamespace(
        num_reqs=1, num_actual_tokens=1, max_query_len=1,
        is_prefilling=torch.tensor([False]), query_start_loc_cpu=torch.tensor([0, 1]),
        block_table_tensor=table, seq_lens=lengths, query_start_loc=query, pcp_context=None,
    )
    if unsupported == "prefill":
        m.is_prefilling[0] = True
    elif unsupported == "spec":
        builder.use_spec_decode = True
    elif unsupported == "replay":
        builder.use_replayssm = True
    elif unsupported == "pcp":
        m.pcp_context = object()
    elif unsupported == "padded":
        m.num_reqs = 2
    elif unsupported == "offset":
        m.query_start_loc_cpu = torch.tensor([1, 2])
    elif unsupported == "cpu":
        table.device = device
    assert builder._can_prepare_single_decode(m, None) is (unsupported is None)
