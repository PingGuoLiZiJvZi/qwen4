# SPDX-License-Identifier: Apache-2.0
"""Bounded dense NZ preparation, parameter ownership and graph reload."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch_npu

from vllm_ascend.ops import linear as module


@pytest.mark.parametrize("rows", [1, 64])
def test_prepare_parameter_and_graph_reload(rows):
    torch.npu.set_device(0)
    torch.npu.set_option({"ALLOW_INTERNAL_FORMAT": "enable"})
    torch.manual_seed(137)
    raw = torch.randn((2048, 2048), device="npu", dtype=torch.bfloat16)*.02
    layer = torch.nn.Module()
    layer.prefix = "model.layers.0.self_attn.out_proj"
    layer.weight = torch.nn.Parameter(raw.clone(), requires_grad=False)
    loader = object()
    layer.weight.weight_loader = loader
    original_parameter = layer.weight
    method = module.AscendUnquantizedLinearMethod()
    config = SimpleNamespace(bf16_dense_nz_shapes=[(2048,2048),(256,2048),(2048,640)])
    with patch.object(module, "get_ascend_config", return_value=config), patch.object(module, "maybe_trans_nz", side_effect=lambda x:x):
        method.process_weights_after_loading(layer)
        assert torch_npu.get_npu_format(layer.weight) == 29
        assert layer.weight is original_parameter and layer.weight.weight_loader is loader
        pointer = layer.weight.data_ptr()
        method.process_weights_after_loading(layer)
        assert layer.weight.data_ptr() == pointer
    x = torch.randn((rows,2048), device="npu", dtype=torch.bfloat16)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, auto_dispatch_capture=True):
        output = method.apply(layer,x)
    replacement = raw*.75
    layer.weight.copy_(replacement)
    x.mul_(.8)
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(output,torch.nn.functional.linear(x,replacement),rtol=2**-6,atol=2**-6)
    assert layer.weight.data_ptr() == pointer
    graph.reset()


def test_metadata_scope():
    torch.npu.set_device(0)
    make = lambda shape: torch.empty(shape,device="npu",dtype=torch.bfloat16)
    selected = [(2048,2048),(256,2048),(2048,640)]
    for shape in ((2048,2048),(2048,256),(640,2048)):
        assert module._eligible_bf16_dense_nz(make(shape),selected)
    for shape in ((1,2048),(256,1),(6144,2048),(8,2048,512),(260,8192),(32,2048),(512,2048)):
        assert not module._eligible_bf16_dense_nz(make(shape),selected)
    assert not module._eligible_bf16_dense_nz(make((2048,2048)),[])
