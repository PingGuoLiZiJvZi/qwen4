# SPDX-License-Identifier: Apache-2.0
"""Startup-owned native embedding preparation graphs for ordinary decode."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from typing import Any

import torch

from .embedding_graph import SingleTokenEmbeddingGraph
from .input_adapter import _tensor_storage_signature


def _validate_tp_capture_plan(plan: tuple) -> None:
    """Reach a common decision before the first embedding collective.

    Pointer addresses and device indices intentionally do not enter the plan:
    the TP ranks own different vocabulary shards on different devices.
    """
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_tp_group

    group = get_tp_group()
    plans = [plan]
    if group.world_size > 1:
        plans = [None] * group.world_size
        dist.all_gather_object(plans, plan, group=group.cpu_group)
    if any(item[0] for item in plans) or any(item != plans[0] for item in plans[1:]):
        raise RuntimeError(
            f"Embedding graph TP capture plans disagree or are invalid: {plans}"
        )


def make_bucket_embedding_graphs(
    config: Any, embed: Callable, embedding: torch.nn.Module
):
    """Reuse the existing embedding switch and the authoritative request grid."""
    if (
        config.speculative_config is not None
        or config.parallel_config.data_parallel_size != 1
        or config.parallel_config.pipeline_parallel_size != 1
    ):
        return None
    sizes = config.compilation_config.decode_cudagraph_capture_request_sizes
    if not sizes or not any(size > 1 for size in sizes):
        return None
    return BucketEmbeddingGraphs(embed, embedding, sizes)


class BucketEmbeddingGraphs:
    """One immutable native graph owner per physical decode bucket.

    Live request counts never enter capture. Every replay embeds all physical
    rows, including the runner's padding IDs, into the main graph's existing
    inputs_embeds storage. Capture errors abort startup; runtime storage drift
    aborts the step before choosing a different TP communication protocol.
    """

    def __init__(
        self, embed: Callable, embedding: torch.nn.Module, request_sizes: Sequence[int]
    ) -> None:
        if any(
            not isinstance(size, int) or isinstance(size, bool) or size <= 0
            for size in request_sizes
        ):
            raise ValueError("Embedding graph request sizes must be positive integers")
        self.buckets = tuple(sorted({size for size in request_sizes if size > 1}))
        if not self.buckets:
            raise ValueError("A bucket embedding owner needs a request size above one")
        self.embedding = embedding
        self.owners = {
            size: SingleTokenEmbeddingGraph(embed, embedding) for size in self.buckets
        }
        self.ready = False
        self._capture_started = False
        self._input_dtype = None
        self._input_device = None
        self._weight_lease = None
        self._output_leases = {}

    def capture(
        self, input_ids: torch.Tensor, destination: torch.Tensor, stream: Any = None
    ) -> None:
        """Warm and capture every bucket once in the common TP startup order."""
        if self.ready:
            self._check_storage(input_ids, destination, self.buckets[-1])
            return
        if self._capture_started:
            raise RuntimeError(
                "Partial embedding capture cannot be retried; recreate the model state on all TP ranks"
            )
        largest = self.buckets[-1]
        errors = []
        if input_ids.ndim != 1 or input_ids.numel() < largest:
            errors.append("input ID capacity")
        if destination.ndim != 2 or destination.shape[0] < largest:
            errors.append("embedding destination capacity")
        if input_ids.dtype not in (torch.int32, torch.int64):
            errors.append("input ID dtype")
        if input_ids.device.type != "npu" or destination.device != input_ids.device:
            errors.append("input/output device")
        weight = self.embedding.weight
        if weight.device != destination.device:
            errors.append("weight device")
        if (
            destination.ndim == 2
            and weight.ndim == 2
            and destination.shape[1] != weight.shape[1]
        ):
            errors.append("embedding width")
        plan = (
            tuple(errors),
            self.buckets,
            str(input_ids.dtype),
            str(destination.dtype),
            tuple(destination.shape[1:]),
            str(weight.dtype),
            tuple(weight.shape),
            tuple(weight.stride()),
        )
        _validate_tp_capture_plan(plan)
        self._capture_started = True
        self._input_dtype, self._input_device = input_ids.dtype, input_ids.device
        self._weight_lease = _tensor_storage_signature(weight)
        launch_stream = torch.npu.current_stream()
        if stream is not None:
            stream.wait_stream(launch_stream)
        context = torch.npu.stream(stream) if stream is not None else nullcontext()
        with context:
            for size, owner in self.owners.items():
                # Do not overwrite the runner's capture-time IDs or metadata.
                seed_ids = input_ids.new_zeros((size,))
                target = destination[:size]
                owner.run(seed_ids, target)
                self._output_leases[size] = _tensor_storage_signature(target)
        if stream is not None:
            launch_stream.wait_stream(stream)
        self.ready = True

    def _bucket_for(self, batch: Any) -> int | None:
        live, physical = batch.num_reqs, batch.num_tokens_after_padding
        if not (
            not batch.is_dummy
            and not batch.has_prefill
            and batch.decode_graph_eligible
            and live > 0
            and batch.num_tokens == live
            and batch.num_reqs_after_padding == physical
            and physical in self.owners
            and batch.num_draft_tokens == 0
            and batch.pcp is None
            and batch.dcp_local_seq_lens is None
            and batch.max_query_len in (None, 1)
        ):
            return None
        index = bisect_left(self.buckets, live)
        return (
            physical
            if index < len(self.buckets) and self.buckets[index] == physical
            else None
        )

    def _check_storage(
        self, input_ids: torch.Tensor, destination: torch.Tensor, size: int
    ) -> None:
        # A rank-local eager fallback is unsafe: peer SUM uses different graph
        # and eager slots for B2/B4. Never enter SingleTokenEmbeddingGraph's
        # weight-replacement fallback on this bucket owner.
        if (
            input_ids.ndim != 1
            or input_ids.numel() < size
            or input_ids.dtype != self._input_dtype
            or input_ids.device != self._input_device
            or _tensor_storage_signature(self.embedding.weight) != self._weight_lease
            or _tensor_storage_signature(destination[:size])
            != self._output_leases.get(size)
            or self.owners[size].graph is None
        ):
            raise RuntimeError(
                "Embedding graph storage lease changed; reload the model state on all TP ranks"
            )

    def run(self, batch: Any, destination: torch.Tensor) -> torch.Tensor | None:
        size = self._bucket_for(batch)
        if size is None:
            # Only common CPU batch geometry chooses the original path. No
            # collective or graph has been submitted by this owner yet.
            return None
        if not self.ready:
            raise RuntimeError(
                "Bucket embedding graphs were not captured during startup"
            )
        self._check_storage(batch.input_ids, destination, size)
        return self.owners[size].run(batch.input_ids[:size], destination[:size])
