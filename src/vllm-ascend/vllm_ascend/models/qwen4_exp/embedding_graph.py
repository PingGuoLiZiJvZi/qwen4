# SPDX-License-Identifier: Apache-2.0
"""One persistent embedding preparation graph for single-token decode."""

from collections.abc import Callable

import torch

from .input_adapter import _tensor_storage_signature


class SingleTokenEmbeddingGraph:
    """Stage changing input views without changing collective call counts.

    Initial warmup/capture must be reached together by all TP ranks, using the
    shared decode-batch predicate. Thereafter each call executes exactly one
    embedding collective. Weight replacement uses eager fallback, never a
    rank-local recapture. Captured tensors stay alive for the graph lifetime.
    """

    def __init__(self, embed: Callable[[torch.Tensor], torch.Tensor], embedding: torch.nn.Module) -> None:
        self.embed = embed
        self.embedding = embedding
        self.graph = None
        self._input = None
        self._output = None
        self._weight = None
        self._weight_signature = None

    @torch.inference_mode()
    def run(self, input_ids: torch.Tensor, destination: torch.Tensor) -> torch.Tensor:
        weight = self.embedding.weight
        signature = _tensor_storage_signature(weight)
        if self.graph is not None and signature != self._weight_signature:
            # Do not introduce extra collectives on only the rank whose
            # storage changed. In-place updates keep the same graph valid.
            destination.copy_(self.embed(input_ids))
            return destination
        if self.graph is None:
            self._input = torch.empty_like(input_ids)
            self._input.copy_(input_ids)
            self._output = destination
            # A detached view owns the original storage even if the module
            # later reassigns Parameter.data or replaces the Parameter.
            self._weight = weight.detach()
            self._weight_signature = signature
            self.embed(self._input)
            graph = torch.npu.NPUGraph()
            from vllm_ascend.distributed.device_communicators.peer_all_reduce import note_graph_capture

            note_graph_capture()
            with torch.npu.graph(graph, auto_dispatch_capture=True):
                destination.copy_(self.embed(self._input))
            self.graph = graph
        else:
            self._input.copy_(input_ids)
        self.graph.replay()
        if _tensor_storage_signature(destination) != _tensor_storage_signature(self._output):
            destination.copy_(self._output)
        return destination
