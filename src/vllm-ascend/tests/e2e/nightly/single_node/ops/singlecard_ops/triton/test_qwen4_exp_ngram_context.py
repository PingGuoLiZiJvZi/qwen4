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


@pytest.mark.parametrize("capacity", [1, 4, 8])
@pytest.mark.parametrize("width", [1, 2, 4])
@torch.inference_mode()
def test_first_prefill_and_padding_never_address_before_history(capacity, width):
    """Run with PYTORCH_NPU_ALLOC_CONF=expandable_segments:True.

    A large history starts a separately mapped allocator segment. Masked
    history[-width:] from padded rows used to fault with 507035, although
    the same gather appeared correct with the ordinary caching allocator.
    """
    eos = 248044
    history = torch.zeros((8, 1048576), dtype=torch.int32, device="npu")
    lengths = torch.zeros(8, dtype=torch.int32, device="npu")
    # The first RequestState allocation pops the final free slot.
    indices = torch.tensor([7], dtype=torch.int64, device="npu")
    context = torch.empty((capacity, width), dtype=torch.int32, device="npu")
    prepare_ngram_context(context, indices, lengths, history, 1, eos)
    torch.npu.synchronize()
    assert torch.equal(context.cpu(), torch.full((capacity, width), eos, dtype=torch.int32))

    # The same fixed buffers must read real history after prefill / rollback.
    history[7, :4] = torch.tensor([101, 102, 103, 104], dtype=torch.int32, device="npu")
    for end in (1, 4, 0):
        lengths[7] = end
        prepare_ngram_context(context, indices, lengths, history, 1, eos)
        expected = torch.full((capacity, width), eos, dtype=torch.int32)
        for column in range(width):
            position = end + column - width
            if position >= 0:
                expected[0, column] = 101 + position
        torch.testing.assert_close(context.cpu(), expected, rtol=0, atol=0)


@torch.inference_mode()
def test_empty_history_without_live_requests_only_fills_padding():
    context = torch.empty((8, 2), dtype=torch.int32, device="npu")
    prepare_ngram_context(
        context,
        torch.empty(0, dtype=torch.int64, device="npu"),
        torch.empty(0, dtype=torch.int32, device="npu"),
        torch.empty((0, 0), dtype=torch.int32, device="npu"),
        0,
        248044,
    )
    assert torch.equal(context.cpu(), torch.full((8, 2), 248044, dtype=torch.int32))
