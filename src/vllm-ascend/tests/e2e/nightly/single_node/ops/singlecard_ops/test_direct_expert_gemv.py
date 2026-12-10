# SPDX-License-Identifier: Apache-2.0
"""Native Cube expert projection and dynamic graph inputs, BF16 only."""
import pytest
import torch
import torch_npu

from vllm_ascend.ops.direct_expert_gemv import get_direct_expert_gemv
from vllm_ascend.ops.triton.single_token_moe import single_token_moe_combine


def reference(x, w1, w2, ids, probabilities):
    rows = ids.reshape(-1).long()
    gate_up = torch.bmm(x.expand(8, -1).unsqueeze(1), w1[rows]).squeeze(1)
    activation = torch_npu.npu_swiglu(gate_up)
    projected = torch.bmm(activation.unsqueeze(1), w2[rows]).squeeze(1)
    return (projected.float() * probabilities.bfloat16().float().reshape(8, 1)).sum(0).bfloat16().reshape(1, -1)


@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
def test_graph_reads_current_ids_inputs_weights_and_probabilities(id_dtype):
    torch.npu.set_device(0)
    torch.npu.set_option({"ALLOW_INTERNAL_FORMAT": "enable"})
    torch.manual_seed(131)
    x = torch.randn((1, 2048), device="npu", dtype=torch.bfloat16)
    w1 = (torch.randn((16, 512, 2048), device="npu", dtype=torch.bfloat16)*.03).transpose(1, 2)
    w2 = (torch.randn((16, 2048, 256), device="npu", dtype=torch.bfloat16)*.03).transpose(1, 2)
    ids = torch.tensor([[15, 1, 13, 3, 11, 5, 9, 7]], device="npu", dtype=id_dtype)
    probabilities = torch.softmax(torch.randn((1, 8), device="npu"), -1)
    engine = get_direct_expert_gemv(x.device)

    def call():
        activation = engine.gate_up(x, w1, ids)
        return single_token_moe_combine(engine.down(activation, w2, ids), probabilities)

    torch.testing.assert_close(call(), reference(x, w1, w2, ids, probabilities), rtol=2**-6, atol=2**-6)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, auto_dispatch_capture=True):
        actual = call()
    ids.copy_(torch.tensor([[0, 14, 2, 12, 4, 10, 6, 8]], device="npu", dtype=id_dtype))
    x.mul_(.7)
    w1.mul_(.9)
    w2.mul_(.8)
    probabilities.copy_(torch.softmax(torch.arange(8, device="npu", dtype=torch.float32).reshape(1, 8), -1))
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(actual, reference(x, w1, w2, ids, probabilities), rtol=2**-6, atol=2**-6)
    graph.reset()


def test_reject_wrong_weight_layout():
    x = torch.empty((1, 2048), device="npu", dtype=torch.bfloat16)
    weight = torch.empty((8, 2048, 512), device="npu", dtype=torch.bfloat16)
    ids = torch.arange(8, device="npu", dtype=torch.int32).reshape(1, 8)
    with pytest.raises(ValueError, match="Unsupported"):
        get_direct_expert_gemv(x.device).project(x, weight, ids, shared_input=True)
