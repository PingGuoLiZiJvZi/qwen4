# SPDX-License-Identifier: Apache-2.0
"""Original-owner M1/M3 integer positions, submitted through the TorchNPU queue."""
import torch
from vllm_ascend.ops.small_query_queue import get_small_query_queue_bridge


class SingleTokenRope:
    def __init__(self, device: torch.device):
        self.bridge = get_small_query_queue_bridge(torch.device(device))
        self.bridge.warmup()

    def prepare(self, rope, batch, requests) -> bool:
        return self.bridge.prepare_rope(rope, batch, requests)
