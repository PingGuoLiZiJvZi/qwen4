# SPDX-License-Identifier: Apache-2.0
"""Combine a TP reduction with the following Qwen4 HC row operation."""

import torch
from torch import fx
from vllm.config.compilation import CUDAGraphMode


def supports_prefill_hc(config) -> bool:
    if config is None or getattr(config, "model_config", None) is None:
        return False
    parallel = config.parallel_config
    text = getattr(config.model_config, "hf_text_config", None)
    return (
        getattr(text, "model_type", None) in ("qwen4_exp_text", "qwen4_moe_text")
        and config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_AND_PIECEWISE
        and config.speculative_config is None
        and config.lora_config is None
        and parallel.tensor_parallel_size == 2
        and parallel.pipeline_parallel_size == parallel.data_parallel_size == 1
        and parallel.prefill_context_parallel_size == parallel.decode_context_parallel_size == 1
        and not parallel.use_sequence_parallel_moe
        and not parallel.enable_hc_sp
        and not parallel.use_ubatching
        and getattr(text, "hc_count", None) == 4
        and getattr(text, "hidden_size", None) == 2048
        and list(getattr(text, "ple_layer_ids", ()) or ()) == [2]
    )


def fuse_prefill_hc(module: fx.GraphModule) -> None:
    """Match complete attention → HC → MoE → HC pieces after the PLE layer.

    Both residual and injection stay local. Only the mixed inputs to MoE,
    attention and the final output are gathered. Keep the PLE boundary intact
    because its convolution consumes the entire sequence.
    """
    ops = torch.ops.vllm
    graph = module.graph
    mixes = [node for node in graph.nodes if node.target == ops.qwen4_exp_textgr_combine_mix_runtime]
    if len(mixes) != 2:
        return
    before, after = mixes
    attn, view = before.args[1], after.args[1]
    if not isinstance(view, fx.Node) or view.target != "view" or len(view.users) != 1:
        return
    moe = view.args[0]
    if (moe.target != ops.maybe_all_reduce_tensor_model_parallel or len(moe.users) != 1
            or not isinstance(moe.args[1], str) or len(attn.users) != 1):
        return
    if attn.target == ops.qwen4_exp_peer_block_all_reduce:
        kind = "gdn"
    elif attn.target == ops.all_reduce and str(attn.kwargs.get("group_name", "")).startswith("tp:"):
        kind = "qsa"
    else:
        return
    for mix, reduction, producer in ((before, attn, kind), (after, moe, moe.args[1])):
        mix.target = ops.qwen4_exp_reduce_combine_mix
        mix.args = (mix.args[0], reduction.args[0], *mix.args[2:], producer)
    graph.erase_node(view)
    graph.erase_node(moe)
    graph.erase_node(attn)
    module.recompile()
