# SPDX-License-Identifier: Apache-2.0
"""Local expert order, BF16 boundaries, dynamic graph inputs and fallbacks."""

import pytest
import torch
import torch_npu
from types import SimpleNamespace
from unittest.mock import patch

from vllm_ascend.ops.fused_moe import routed_experts as routed_module

from vllm_ascend.ops.triton.single_token_moe import (
    single_token_moe_combine,
    single_token_moe_down,
    single_token_moe_gate_up,
    supports_single_token_moe,
)


def reference(source, gate_weight, down_weight, ids, probabilities):
    expanded, indices, counts, _ = torch_npu.npu_moe_init_routing_v2(
        source, ids.to(torch.int32), active_num=8, expert_num=gate_weight.shape[0],
        expert_tokens_num_type=1, expert_tokens_num_flag=True,
        active_expert_range=[0, gate_weight.shape[0]], quant_mode=-1,
    )
    def matmul(values, weights):
        return torch_npu.npu_grouped_matmul(
            x=[values], weight=[weights], group_list=counts.to(torch.int64),
            group_list_type=1, group_type=0, split_item=2,
        )[0]
    activation = torch_npu.npu_swiglu(matmul(expanded, gate_weight))
    projected = matmul(activation, down_weight)
    return torch_npu.npu_moe_token_unpermute(projected, indices, probs=probabilities.to(torch.bfloat16))


def direct(source, gate_weight, down_weight, ids, probabilities):
    assert supports_single_token_moe(source, gate_weight, down_weight, ids, probabilities)
    activation = single_token_moe_gate_up(source, gate_weight, ids)
    projected = single_token_moe_down(activation, down_weight, ids)
    return single_token_moe_combine(projected, probabilities)


@pytest.mark.parametrize('id_dtype', [torch.int32, torch.int64])
def test_native_reference_and_graph_updates(id_dtype):
    torch.npu.set_device(0)
    torch.manual_seed(67)
    source = torch.randn((1, 2048), device='npu', dtype=torch.bfloat16)
    gate_weight = torch.randn((16, 2048, 512), device='npu', dtype=torch.bfloat16) * .05
    down_weight = torch.randn((16, 256, 2048), device='npu', dtype=torch.bfloat16) * .05
    ids = torch.tensor([[15, 1, 13, 3, 11, 5, 9, 7]], device='npu', dtype=id_dtype)
    probabilities = torch.softmax(torch.randn((1, 8), device='npu'), -1)
    actual = direct(source, gate_weight, down_weight, ids, probabilities)
    expected = reference(source, gate_weight, down_weight, ids, probabilities)
    torch.testing.assert_close(actual, expected, rtol=.008, atol=.001)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, auto_dispatch_capture=True):
        actual = direct(source, gate_weight, down_weight, ids, probabilities)
    # Both expert membership/order and router probabilities change in place.
    ids.copy_(torch.tensor([[0, 14, 2, 12, 4, 10, 6, 8]], device='npu', dtype=id_dtype))
    probabilities.copy_(torch.softmax(torch.arange(8, device='npu', dtype=torch.float32).reshape(1, 8), -1))
    source.mul_(.7)
    graph.replay()
    torch.npu.synchronize()
    expected = reference(source, gate_weight, down_weight, ids, probabilities)
    torch.testing.assert_close(actual, expected, rtol=.008, atol=.001)
    graph.reset()


def test_metadata_fallbacks():
    torch.npu.set_device(0)
    torch.npu.set_option({'ALLOW_INTERNAL_FORMAT': 'enable'})
    source = torch.empty((1, 2048), device='npu', dtype=torch.bfloat16)
    w1 = torch.empty((8, 2048, 512), device='npu', dtype=torch.bfloat16)
    w2 = torch.empty((8, 256, 2048), device='npu', dtype=torch.bfloat16)
    ids = torch.arange(8, device='npu', dtype=torch.int32).reshape(1, 8)
    probs = torch.full((1, 8), .125, device='npu', dtype=torch.bfloat16)
    assert supports_single_token_moe(source, w1, w2, ids, probs)
    assert not supports_single_token_moe(source.float(), w1, w2, ids, probs)
    assert not supports_single_token_moe(source.expand(2, -1), w1, w2, ids, probs)
    assert not supports_single_token_moe(source, w1.transpose(1, 2), w2, ids, probs)
    assert not supports_single_token_moe(source, torch_npu.npu_format_cast(w1, 29), w2, ids, probs)
    assert not supports_single_token_moe(source, w1, w2, ids[:, ::2], probs[:, ::2])


def test_contiguous_k_storage_reload_and_graph_updates():
    torch.npu.set_device(0)
    torch.manual_seed(113)
    raw_gate = torch.randn((8, 512, 2048), device='npu', dtype=torch.bfloat16) * .03
    raw_down = torch.randn((8, 2048, 256), device='npu', dtype=torch.bfloat16) * .03
    layer = torch.nn.Module()
    layer.w13_weight = torch.nn.Parameter(raw_gate.clone(), requires_grad=False)
    layer.w2_weight = torch.nn.Parameter(raw_down.clone(), requires_grad=False)
    loaders = (object(), object())
    parameters = (layer.w13_weight, layer.w2_weight)
    pointers = tuple(w.data_ptr() for w in parameters)
    for weight, loader in zip(parameters, loaders):
        weight.weight_loader = loader
    method = object.__new__(routed_module.AscendUnquantizedFusedMoEMethod)
    method._single_token_moe_enabled = True
    method.moe = SimpleNamespace(ep_size=1, has_bias=False)
    config = SimpleNamespace(enable_contiguous_k_moe=True, enable_fused_mc2=False)
    vllm_config = SimpleNamespace(lora_config=None, parallel_config=SimpleNamespace(enable_eplb=False))

    def prepare():
        with patch.object(routed_module, 'get_current_vllm_config', return_value=vllm_config), \
             patch.object(routed_module, '_should_trans_nz', return_value=False):
            assert method._try_prepare_contiguous_k_weights(layer, config)
        for current, original, pointer, loader in zip((layer.w13_weight, layer.w2_weight), parameters, pointers, loaders):
            assert current is original and current.data_ptr() == pointer
            assert current.weight_loader is loader and current.stride(1) == 1

    prepare()
    prepare()  # Already-installed views must not be transposed again.
    source = torch.randn((1, 2048), device='npu', dtype=torch.bfloat16)
    ids = torch.tensor([[7, 0, 6, 1, 5, 2, 4, 3]], device='npu', dtype=torch.int64)
    probabilities = torch.softmax(torch.randn((1, 8), device='npu'), -1)
    actual = direct(source, layer.w13_weight, layer.w2_weight, ids, probabilities)
    expected = reference(source, raw_gate.transpose(1, 2).contiguous(), raw_down.transpose(1, 2).contiguous(), ids, probabilities)
    torch.testing.assert_close(actual, expected, rtol=2**-6, atol=2**-6)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, auto_dispatch_capture=True):
        actual = direct(source, layer.w13_weight, layer.w2_weight, ids, probabilities)
    # Simulate a checkpoint reload into the original physical storage/shape.
    raw_gate.mul_(.9)
    raw_down.mul_(.8)
    layer.w13_weight.data = layer.w13_weight.data.transpose(1, 2)
    layer.w2_weight.data = layer.w2_weight.data.transpose(1, 2)
    layer.w13_weight.data.copy_(raw_gate)
    layer.w2_weight.data.copy_(raw_down)
    prepare()
    ids.copy_(ids.flip(1))
    source.mul_(.7)
    probabilities.copy_(torch.softmax(torch.arange(8, device='npu', dtype=torch.float32).reshape(1, 8), -1))
    graph.replay()
    torch.npu.synchronize()
    expected = reference(source, raw_gate.transpose(1, 2).contiguous(), raw_down.transpose(1, 2).contiguous(), ids, probabilities)
    torch.testing.assert_close(actual, expected, rtol=2**-6, atol=2**-6)
    graph.reset()
