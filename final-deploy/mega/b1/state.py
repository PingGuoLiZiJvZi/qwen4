"""Committed state views for text decode, with bounded speculative slack."""
import torch

from ..api import allocate_round


class State:
    def __init__(self, rank, capacity, shared):
        if not 8 <= capacity <= 1 << 20:
            raise ValueError("capacity must include verification and draft slack")
        self.capacity = capacity
        self.device = torch.device(f"npu:{rank}")

        def buf(*shape, dtype=torch.bfloat16):
            return torch.empty(shape, dtype=dtype, device=self.device)

        self.kv = [buf(4, 2, 256) for _ in range(10)]
        self.index = [shared.qsa[i, 0] for i in range(10)]
        self.raw = buf(10, 8, 128)
        self.checkpoints = buf(30, 4, 16, 128, 128)
        self.conv = buf(30, 7, 4096)
        self.ple = buf(13, 8192)
        self.draft = buf(5, 2048, 2, 128)
        self.ngram = buf(2, dtype=torch.int32)
        self.step = allocate_round(1, self.device, self)
