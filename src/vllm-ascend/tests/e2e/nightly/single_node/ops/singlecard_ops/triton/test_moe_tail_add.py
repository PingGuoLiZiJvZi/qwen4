# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.moe_tail_add import moe_tail_add


@pytest.mark.parametrize("rows,width,strided", [(1, 2048, False), (1, 2051, False), (1, 2048, True), (32, 2048, False)])
@torch.inference_mode()
def test_moe_tail_add_matches_native(rows, width, strided):
    torch.manual_seed(17)
    step = 2 if strided else 1
    shared = torch.randn(rows, width * step, device="npu", dtype=torch.bfloat16)[:, ::step]
    routed = torch.randn_like(shared)
    expected = torch._foreach_add([shared], [routed])[0]
    actual = moe_tail_add(shared, routed)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.data_ptr() not in (shared.data_ptr(), routed.data_ptr())


@torch.inference_mode()
def test_runtime_tail_add_graph_replay_reads_new_inputs():
    shared = torch.randn((1, 2048), device="npu", dtype=torch.bfloat16)
    routed = torch.randn_like(shared)
    op = torch.ops.vllm.ascend_moe_tail_add
    op(shared, routed)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = op(shared, routed)
    shared.mul_(2)
    routed.sub_(1)
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(actual, shared + routed, rtol=0, atol=0)
