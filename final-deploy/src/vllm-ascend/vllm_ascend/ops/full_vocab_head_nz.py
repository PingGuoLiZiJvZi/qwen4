# SPDX-License-Identifier: Apache-2.0
"""Prepare explicitly selected BF16 vocabulary heads before graph capture."""
import torch
import torch_npu
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ops.vocab_parallel_embedding import AscendParallelLMHead, AscendVocabParallelEmbedding


def prepare_full_vocab_head_weights(model: torch.nn.Module) -> None:
    shapes = get_ascend_config().bf16_dense_nz_shapes
    if not shapes:
        return
    modules = tuple(model.modules())
    embedding_weights = {
        id(module.weight)
        for module in modules
        if isinstance(module, AscendVocabParallelEmbedding)
        and not isinstance(module, AscendParallelLMHead)
    }
    for module in modules:
        if not isinstance(module, AscendParallelLMHead):
            continue
        weight = module.weight
        if (
            type(module.quant_method) is not UnquantizedEmbeddingMethod
            or weight.dtype != torch.bfloat16
            or weight.device.type != "npu"
            or weight.ndim != 2
            or (weight.shape[1], weight.shape[0]) not in shapes
            or any(size % 16 for size in weight.shape)
        ):
            continue
        if id(weight) in embedding_weights:
            raise ValueError("Selected BF16 head NZ preparation cannot change tied embedding storage")
        if get_ascend_config().enable_dynamic_draft_vocab_shortlist:
            raise ValueError("Selected BF16 head NZ preparation requires the full vocabulary draft path")
        if not torch.npu.get_device_name(weight.device).startswith("Ascend910B"):
            continue
        if torch_npu.get_npu_format(weight) == 29:
            continue
        # Keep the Parameter and its loader attributes; install one storage before
        # target graph capture and before the MTP loader shares this head.
        weight.data = torch_npu.npu_format_cast(weight.data, 29)
