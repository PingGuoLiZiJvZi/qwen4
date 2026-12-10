# SPDX-License-Identifier: Apache-2.0
"""BF16 rounding, TP partial ordering, graph updates and unsupported metadata."""

import torch
import torch.nn.functional as F
import torch_npu

from vllm_ascend.ops.triton.shared_expert_gate_tail import (
    shared_expert_gate_tail,
    supports_shared_expert_gate_tail,
)


def reference(source, weight, shared, routed):
    return (torch.sigmoid(F.linear(source, weight)) * shared) + routed


def test_partial_outputs_and_graph_updates():
    torch.npu.set_device(0)
    torch.manual_seed(89)
    source = torch.randn((1, 2048), device='npu', dtype=torch.bfloat16)
    weight = torch.randn_like(source) * .02
    shared = [torch.randn_like(source) for _ in range(2)]
    routed = [torch.randn_like(source) for _ in range(2)]
    actual = [shared_expert_gate_tail(source, weight, s, r) for s, r in zip(shared, routed)]
    expected = [reference(source, weight, s, r) for s, r in zip(shared, routed)]
    # Round each rank's gated multiply and local add before the TP sum.
    # Use the repository BF16 tolerance: FP32 dot reduction order can differ
    # from the native Cube path before the BF16 gate materialization.
    torch.testing.assert_close(actual[0] + actual[1], expected[0] + expected[1], rtol=2**-6, atol=2**-6)
    assert supports_shared_expert_gate_tail(source, weight, shared[0], routed[0])
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, auto_dispatch_capture=True):
        output = shared_expert_gate_tail(source, weight, shared[0], routed[0])
    source.mul_(.7)
    weight.mul_(.9)
    shared[0].mul_(.8)
    routed[0].mul_(.3)
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(output, reference(source, weight, shared[0], routed[0]), rtol=2**-6, atol=2**-6)
    graph.reset()


def test_fallback_metadata():
    torch.npu.set_device(0)
    torch.npu.set_option({'ALLOW_INTERNAL_FORMAT': 'enable'})
    x = torch.zeros((1, 2048), device='npu', dtype=torch.bfloat16)
    assert supports_shared_expert_gate_tail(x, x, x, x)
    assert not supports_shared_expert_gate_tail(x.float(), x, x, x)
    assert not supports_shared_expert_gate_tail(x.expand(2, -1), x, x, x)
    assert not supports_shared_expert_gate_tail(x[:, ::2], x[:, ::2], x[:, ::2], x[:, ::2])
    assert not supports_shared_expert_gate_tail(x, torch_npu.npu_format_cast(x, 29), x, x)
