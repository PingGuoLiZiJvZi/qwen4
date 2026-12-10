# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.qwen4_exp.ngram_context import prepare_ngram_context


@pytest.mark.parametrize("live", [0, 1, 4])
@pytest.mark.parametrize("width", [1, 2, 4])
@pytest.mark.parametrize("strided", [False, True])
@torch.inference_mode()
def test_history_boundaries_mapping_and_padding(live, width, strided):
    eos = 248044
    history = torch.arange(4 * 8192, dtype=torch.int32, device="npu").reshape(4, 8192)
    if strided:
        history = history[:, :8191]
    lengths = torch.tensor([0, 1, 4096, 8191], dtype=torch.int32, device="npu")
    indices = torch.tensor([3, 0, 2, 1], dtype=torch.int64, device="npu")
    context = torch.empty((4, width + int(strided)), dtype=torch.int32, device="npu")[:, :width]
    actual = prepare_ngram_context(context, indices, lengths, history, live, eos)
    expected = torch.full_like(context, eos)
    # CPU reference uses only logical history, independent of the fused kernel.
    host_history, host_lengths, host_indices = history.cpu(), lengths.cpu(), indices.cpu()
    for row in range(live):
        request = int(host_indices[row])
        end = int(host_lengths[request])
        for col in range(width):
            position = end + col - width
            if position >= 0:
                expected[row, col] = int(host_history[request, position])
    assert actual is context
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_graph_replay_reads_current_computed_lengths():
    eos = 248044
    history = torch.arange(4 * 8192, dtype=torch.int32, device="npu").reshape(4, 8192)
    lengths = torch.tensor([1, 2, 4096, 8191], dtype=torch.int32, device="npu")
    indices = torch.tensor([2, 0, 3, 1], dtype=torch.int32, device="npu")
    context = torch.empty((4, 2), dtype=torch.int32, device="npu")
    prepare_ngram_context(context, indices, lengths, history, 1, eos)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        prepare_ngram_context(context, indices, lengths, history, 1, eos)
    for end in [4096, 4100, 4097, 0, 1]:
        lengths[2] = end
        graph.replay()
        torch.npu.synchronize()
        expected = torch.full_like(context, eos)
        for col in range(2):
            if end + col - 2 >= 0:
                expected[0, col] = history[2, end + col - 2]
        torch.testing.assert_close(context, expected, rtol=0, atol=0)
