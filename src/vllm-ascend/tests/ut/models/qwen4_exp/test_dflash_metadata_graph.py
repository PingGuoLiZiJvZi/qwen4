# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.attention.gdn_attn_builder import AscendGDNAttentionMetadataBuilder
from vllm_ascend.models.qwen4_exp.cpu_length_sync import target_attn_groups_without_dflash
from vllm_ascend.models.qwen4_exp.mtp_metadata_graph import DFlashK7MetadataGraph, MTPK2MetadataGraph
from vllm_ascend.models.qwen4_exp.qsa import AscendQSABackend, AscendQSAMetadataBuilder


# Exercise the optional backend identity without importing the FA3 extension.
_FA3 = type("AscendFlashAttentionBackend", (AttentionBackend,), {"__module__": "vllm_ascend.attention.flash_attention_v3"})


@pytest.mark.parametrize("backend", (AscendAttentionBackend, _FA3))
def test_filter_keeps_group_ids_and_draft_only_inventory(backend):
    target = [SimpleNamespace(backend=AscendQSABackend)]
    draft = [SimpleNamespace(backend=backend)]
    config = SimpleNamespace(kv_cache_groups=[
        SimpleNamespace(manager_cls=DFlashSlidingWindowManager),
        SimpleNamespace(manager_cls=object),
        SimpleNamespace(manager_cls=object),
    ])
    groups = [draft, target, draft]
    assert target_attn_groups_without_dflash(groups, config) == [[], target, draft]
    assert groups[0] is draft
    draft_only = [draft, [], []]
    assert target_attn_groups_without_dflash(draft_only, config) is draft_only


class _Input(torch.Tensor):
    # CPU backing storage, with only the capture admission device mocked.
    device = Mock(type="npu")


def test_dflash_k7_metadata_replay_stages_fresh_request_mapping(monkeypatch):
    def tensor(values):
        return torch.tensor(values, dtype=torch.int32).as_subclass(_Input)

    graph = Mock()
    monkeypatch.setattr(torch.npu, "NPUGraph", lambda: graph)
    monkeypatch.setattr(torch.npu, "graph", lambda *args, **kwargs: nullcontext())
    groups = [[SimpleNamespace(get_metadata_builder=Mock(return_value=object.__new__(builder)))]
              for builder in (AscendQSAMetadataBuilder, AscendGDNAttentionMetadataBuilder)]
    state = SimpleNamespace(
        mamba_prefix_caching=False, num_accepted_tokens_gpu=tensor([1, 2]),
        qsa_prepared_input_adapter=SimpleNamespace(),  # No MTP M3 template owner.
    )
    batch = SimpleNamespace(
        is_dummy=False, has_prefill=False, decode_graph_eligible=True,
        num_reqs=1, num_reqs_after_padding=1, num_tokens=8, num_tokens_after_padding=8,
        num_draft_tokens=7, num_draft_tokens_per_req=[7], pcp=None, dcp_local_seq_lens=None,
        max_query_len=8, query_start_loc_np=[0, 8], is_prefilling_np=[False],
        num_scheduled_tokens=[8], seq_lens_np=[4096], prefill_runs_as_decode_np=None,
        idx_mapping=tensor([0]), seq_lens=tensor([4096]), query_start_loc=tensor([0, 8]),
        positions=tensor(range(4088, 4096)), attn_state=1,
    )
    cache = DFlashK7MetadataGraph()
    cache.idx_mapping = tensor([-1])
    args = (state, batch, (tensor([[1]]),), tensor([range(8)]), groups, object())
    assert MTPK2MetadataGraph().prepare(*args) is None
    build = Mock(return_value={"target": object()})
    cache.run_full(cache.prepare(*args), build)
    assert build.call_count == 2  # warmup and capture
    batch.idx_mapping = tensor([1])
    batch.seq_lens.add_(1)
    cache.run_full(cache.prepare(*args), build)
    assert build.call_count == 2 and graph.replay.call_count == 2
    assert build.call_args.args[0].idx_mapping.item() == 1
    batch.num_draft_tokens_per_req = [6]
    assert cache.prepare(*args) is None
