# SPDX-License-Identifier: Apache-2.0
"""Small grouped GEMV: sparse groups, graph updates and native fallback gates."""

import pytest
import torch
import torch_npu

from vllm_ascend.ops.triton.small_batch_gmm import try_small_batch_gmm


def reference(source, weights, groups, group_type):
    return torch_npu.npu_grouped_matmul(
        x=[source], weight=[weights], split_item=2, group_type=0,
        group_list_type=group_type, group_list=groups,
    )[0]


@pytest.mark.parametrize("rows", [1, 8])
@pytest.mark.parametrize("group_type", [0, 1])
def test_sparse_groups_and_graph_updates(rows, group_type):
    torch.npu.set_device(0)
    torch.manual_seed(31)
    source = torch.randn((rows, 256), device="npu", dtype=torch.bfloat16)
    weights = torch.randn((5, 256, 2048), device="npu", dtype=torch.bfloat16) * .02
    counts = torch.tensor([0, 2, 0, 1, 5] if rows == 8 else [0, 0, 1, 0, 0], device="npu", dtype=torch.int64)
    groups = counts if group_type == 1 else counts.cumsum(0)
    expected = reference(source, weights, groups, group_type)
    output = try_small_batch_gmm(source, weights, groups, group_type)
    assert output is not None
    torch.testing.assert_close(output, expected, rtol=.008, atol=.008)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, auto_dispatch_capture=True):
        output = try_small_batch_gmm(source, weights, groups, group_type)
    # No host-derived expert list can be baked into graph replay.
    counts.copy_(torch.tensor([1, 0, 2, 5, 0] if rows == 8 else [0, 0, 0, 0, 1], device="npu"))
    groups.copy_(counts if group_type == 1 else counts.cumsum(0))
    source.mul_(.3)
    graph.replay()
    torch.npu.synchronize()
    expected = reference(source, weights, groups, group_type)
    torch.testing.assert_close(output, expected, rtol=.008, atol=.008)
    graph.reset()


def test_unsupported_shapes_layouts_formats_and_dtypes():
    torch.npu.set_device(0)
    # A disabled internal-format policy silently returns ND from format_cast.
    torch.npu.set_option({"ALLOW_INTERNAL_FORMAT": "enable"})
    source = torch.empty((8, 256), device="npu", dtype=torch.bfloat16)
    weights = torch.empty((5, 256, 2048), device="npu", dtype=torch.bfloat16)
    groups = torch.tensor([0, 2, 0, 1, 5], device="npu", dtype=torch.int64)
    assert try_small_batch_gmm(source.float(), weights, groups, 1) is None
    assert try_small_batch_gmm(torch.empty((9, 256), device="npu", dtype=torch.bfloat16), weights, groups, 1) is None
    assert try_small_batch_gmm(source, weights.transpose(1, 2), groups, 1) is None
    assert try_small_batch_gmm(source, torch_npu.npu_format_cast(weights, 29), groups, 1) is None
    assert try_small_batch_gmm(source, weights, groups, 2) is None


def test_topk_expert_order_changes_on_replay():
    torch.npu.set_device(0)
    source = torch.randn((8, 256), device="npu", dtype=torch.bfloat16)
    weights = torch.randn((16, 256, 2048), device="npu", dtype=torch.bfloat16) * .02
    ids = torch.tensor([[15, 1, 13, 3, 11, 5, 9, 7]], device="npu", dtype=torch.int64)
    groups = torch.zeros(16, device="npu", dtype=torch.int64)
    groups[1::2] = 1
    actual = try_small_batch_gmm(source, weights, groups, 1, ids)
    torch.testing.assert_close(actual, reference(source, weights, groups, 1), rtol=.008, atol=.008)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, auto_dispatch_capture=True):
        actual = try_small_batch_gmm(source, weights, groups, 1, ids)
    ids.sub_(1)
    groups[1::2] = 0
    groups[0::2] = 1
    source.mul_(.3)
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(actual, reference(source, weights, groups, 1), rtol=.008, atol=.008)
    graph.reset()
