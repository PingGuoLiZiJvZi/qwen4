# SPDX-License-Identifier: Apache-2.0
"""Composed metadata replay versus freshly built PLE/QSA/GDN/GBSA metadata."""
from copy import copy
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401
from vllm.config.compilation import CUDAGraphMode

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton import test_ple_decode_metadata as ple
from tests.e2e.nightly.single_node.ops.singlecard_ops.triton import test_qsa_indexer_metadata as indexer
from tests.ut.ops.test_gdn_attn_builder import BatchSpec, _make_builder, create_common_attn_metadata
from vllm_ascend.attention.gdn_attn_builder import AscendGDNHostMetadataBuilder
from vllm_ascend.models.qwen4_exp.decode_metadata_graph import SingleTokenMetadataGraph
from vllm_ascend.models.qwen4_exp.input_adapter import Qwen4ExpPreparedInputAdapter


def compare(actual, expected, name='metadata'):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=name)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys(), name
        for field, value in expected.items():
            compare(actual[field], value, f'{name}.{field}')
    elif hasattr(expected, '__dict__'):
        compare(vars(actual), vars(expected), name)
    else:
        assert actual == expected, name


def make_inputs():
    q = indexer.make_common()
    p = ple.make_common()
    g = create_common_attn_metadata(BatchSpec([8193], [1]), 16, torch.device('npu:0'))
    g.max_seq_len = 32768
    q.seq_lens.fill_(4095)
    p.seq_lens = g.seq_lens = q.seq_lens
    p.query_start_loc = g.query_start_loc = q.query_start_loc
    g.is_prefilling = torch.tensor([False])
    g.slot_mapping = q.slot_mapping
    p.seq_lens_cpu_upper_bound.fill_(4095)
    g.seq_lens_cpu_upper_bound.fill_(4095)
    return q, p, g


def make_path(inputs):
    q_base, p_base, g_base = inputs
    raw_builder, compressed_builder = indexer.make_builder(True), indexer.make_builder(False)
    ple_builder = ple.make_builder()
    gdn = _make_builder(
        device=torch.device('npu:0'), num_heads=16, num_speculative_tokens=0,
        builder_cls=AscendGDNHostMetadataBuilder, mamba_cache_mode='align',
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
    )
    gdn.vllm_config.model_config.dtype = torch.bfloat16
    gdn.compilation_config.static_forward_context = {
        'layer0': SimpleNamespace(use_contiguous_conv_indices=True),
    }
    layer = SimpleNamespace(
        layer_name='main', rotary_emb=SimpleNamespace(), num_heads=4, num_kv_heads=1, head_dim=128,
        indexer=SimpleNamespace(
            index_n_heads=4, index_head_dim=128, token_topk=2048, compress_ratio=4,
            _ascend_single_token_indexer=True, raw_key_cache=SimpleNamespace(prefix='raw'),
            compressed_key_cache=SimpleNamespace(prefix='compressed'),
        ),
    )
    adapter = Qwen4ExpPreparedInputAdapter([layer])
    retained = (raw_builder, compressed_builder, ple_builder, gdn, adapter)

    def build():
        q, p, g = copy(q_base), copy(p_base), copy(g_base)
        # Real build_attn_metadata constructs a fresh CommonAttentionMetadata
        # object every step, so no derived GPU result from the warm call leaks.
        for common in (q, p, g):
            for field in tuple(vars(common)):
                if field.endswith('_cache'):
                    setattr(common, field, None)
        raw = raw_builder.build(0, q)
        compressed = compressed_builder.build(0, q)
        main = SimpleNamespace(
            num_actual_tokens=1, max_query_len=1, block_table=q.block_table_tensor,
            qsa_request_plan=None,
        )
        metadata = {
            'main': main, 'raw': raw, 'compressed': compressed,
            'ple': ple_builder._build_non_spec_metadata(0, p, False, None),
            'gdn': gdn.build(0, g, num_actual_reqs=1),
        }
        adapter.prepare_attention_metadata(metadata, full_graph=True)
        return metadata

    return build, retained


def test_composed_metadata_page_changes_and_request_switch():
    torch.npu.set_device(0)
    inputs = make_inputs()
    candidate, owners = make_path(inputs)
    reference, reference_owners = make_path(inputs)
    q, p, g = inputs
    tensors = (q.seq_lens, q.query_start_loc, q.slot_mapping,
               q.block_table_tensor, p.block_table_tensor, g.block_table_tensor)
    cache = SingleTokenMetadataGraph()
    actual = cache.run(('single',), tensors, candidate)
    compare(actual, reference())
    first = actual
    for step, length in enumerate((4096, 4097, 8193, 4095)):
        q.seq_lens.fill_(length)
        p.seq_lens_cpu_upper_bound.fill_(length)
        g.seq_lens_cpu_upper_bound.fill_(length)
        q.block_table_tensor.add_(1).remainder_(32)
        p.block_table_tensor.add_(3)
        g.block_table_tensor.add_(2)
        q.slot_mapping.add_(7)
        if step == 3:
            cache.invalidate()  # Prefill/other layout before a new request.
        key = ('single',) if step % 2 == 0 else ('alternate',)
        actual = cache.run(key, tensors, candidate)
        assert (actual is first) is (step in (0, 2))
        compare(actual, reference())
    for entry in cache.entries.values():
        entry.graph.reset()
