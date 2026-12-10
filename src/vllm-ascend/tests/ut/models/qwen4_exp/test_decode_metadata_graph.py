# SPDX-License-Identifier: Apache-2.0
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_ascend.models.qwen4_exp import decode_metadata_graph as module


@dataclass(frozen=True)
class Device:
    type: str = 'npu'
    index: int = 0


class TensorView:
    device = Device()
    dtype = torch.int32
    shape = (1,)

    def __init__(self, pointer=100, offset=0):
        self.pointer, self.offset = pointer, offset

    def untyped_storage(self):
        return SimpleNamespace(data_ptr=lambda: self.pointer)

    def storage_offset(self):
        return self.offset

    def stride(self):
        return (1,)


def batch():
    return SimpleNamespace(
        is_dummy=False, has_prefill=False, decode_graph_eligible=True,
        num_reqs=1, num_reqs_after_padding=1, num_tokens=1, num_tokens_after_padding=1,
        num_draft_tokens=0, pcp=None, dcp_local_seq_lens=None, max_query_len=1,
        query_start_loc_np=np.array([0, 1]), is_prefilling_np=np.array([False]),
        num_scheduled_tokens=np.array([1]), seq_lens_np=np.array([4096]),
        prefill_runs_as_decode_np=None, attn_state=None,
        seq_lens=TensorView(101), query_start_loc=TensorView(102),
        positions=TensorView(103), idx_mapping=TensorView(104),
    )


@pytest.mark.parametrize('field,value', [
    ('is_dummy', True), ('has_prefill', True), ('decode_graph_eligible', False),
    ('num_reqs_after_padding', 2), ('num_tokens_after_padding', 2), ('num_draft_tokens', 1),
    ('pcp', object()), ('dcp_local_seq_lens', object()), ('max_query_len', 2),
    ('query_start_loc_np', np.array([1, 2])), ('is_prefilling_np', np.array([True])),
    ('seq_lens_np', np.array([1])), ('prefill_runs_as_decode_np', np.array([True])),
])
def test_other_layouts_do_not_freeze_host_metadata(field, value):
    m = batch()
    setattr(m, field, value)
    assert module.single_decode_inputs(m, (TensorView(),), TensorView()) is None


def test_gpu_values_are_dynamic_but_input_views_are_part_of_key():
    m, table, slots = batch(), TensorView(200), TensorView(201)
    first, owners = module.single_decode_inputs(m, (table,), slots)
    m.seq_lens_np[0] = 8193
    m.max_query_len = None  # Older runner computes this from scheduled tokens.
    assert module.single_decode_inputs(m, (table,), slots)[0] == first
    m.idx_mapping = TensorView(888)  # Unused by ordinary metadata, unlike spec.
    assert module.single_decode_inputs(m, (table,), slots)[0] == first
    assert owners[0] is table and owners[1] is slots
    table.offset += 1
    assert module.single_decode_inputs(m, (table,), slots)[0] != first
    table.offset -= 1
    m.seq_lens = TensorView(999)
    assert module.single_decode_inputs(m, (table,), slots)[0] != first


def fake_runtime(monkeypatch):
    graphs = []

    class Graph:
        def __init__(self):
            self.replays = self.resets = 0
            graphs.append(self)

        def replay(self):
            self.replays += 1

        def reset(self):
            self.resets += 1

    @contextmanager
    def capture(graph, **kwargs):
        yield

    monkeypatch.setattr(torch, 'npu', SimpleNamespace(NPUGraph=Graph, graph=capture))
    return graphs


def test_replay_skips_builder_and_invalidation_recaptures(monkeypatch):
    graphs = fake_runtime(monkeypatch)
    cache = module.SingleTokenMetadataGraph()
    calls = []

    def build():
        calls.append(True)
        return {'step': len(calls)}

    owners = (object(),)
    first = cache.run(('layout',), owners, build)
    assert cache.run(('layout',), owners, build) is first
    assert len(calls) == 2 and graphs[0].replays == 2
    assert cache.entry.inputs is owners
    cache.invalidate()
    assert cache.run(('layout',), owners, build) is not first
    assert len(calls) == 4 and graphs[0].resets == 1


def test_changing_layouts_has_bounded_capture_cost(monkeypatch):
    graphs = fake_runtime(monkeypatch)
    cache = module.SingleTokenMetadataGraph()
    first = cache.run((1,), (), lambda: {})
    cache.run((2,), (), lambda: {})
    assert cache.run((1,), (), lambda: pytest.fail('alternating views must reuse their graph')) is first
    assert cache.run((3,), (), lambda: {'fallback': True}) == {'fallback': True}
    assert len(graphs) == 2 and not cache.valid
