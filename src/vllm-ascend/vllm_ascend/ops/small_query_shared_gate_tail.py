# SPDX-License-Identifier: Apache-2.0
"""Native three-row BF16 shared expert gate and local routed-output tail."""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

import torch
import torch_npu

_ROWS = 3
_HIDDEN = 2048


def supports_small_query_shared_gate_tail(source, weight, shared, routed) -> bool:
    tensors = (source, weight, shared, routed)
    return bool(
        source.device.type == "npu"
        and source.shape == shared.shape == routed.shape == (_ROWS, _HIDDEN)
        and weight.shape == (1, _HIDDEN)
        and all(t.device == source.device and t.dtype == torch.bfloat16
                and t.is_contiguous() and t.data_ptr() % 32 == 0
                and torch_npu.get_npu_format(t) in (0, 2) for t in tensors)
    )


class SmallQuerySharedGateTail:
    def __init__(self, device: torch.device):
        self.device = torch.device(device)
        self.supported = torch.npu.get_device_name(self.device).startswith("Ascend910B4")
        self.initialized = False
        if not self.supported:
            return
        path = Path(__file__).resolve().parents[1] / "libm3_shared_gate_tail.so"
        if not path.is_file():
            raise RuntimeError(f"Missing {path}; rebuild operators before enabling small-query shared gate tail")
        self.library = ctypes.CDLL(str(path))
        self.launch = self.library.m3_shared_gate_tail_launch
        self.launch.argtypes = [ctypes.c_void_p] * 7
        self.launch.restype = ctypes.c_int
        self.overflow = torch.empty(8, dtype=torch.uint8, device=self.device)

    def __call__(self, source, weight, shared, routed):
        if not self.supported or not supports_small_query_shared_gate_tail(source, weight, shared, routed):
            raise ValueError("Unsupported small-query shared gate tensors")
        output = torch.empty_like(shared)
        code = self.launch(torch.npu.current_stream(self.device).npu_stream,
                           *(t.data_ptr() for t in (source, weight, shared, routed, output, self.overflow)))
        if code:
            raise RuntimeError(f"Small-query shared gate launch failed: {code}")
        return output


@lru_cache(maxsize=8)
def get_small_query_shared_gate_tail(device: torch.device) -> SmallQuerySharedGateTail:
    return SmallQuerySharedGateTail(device)


def initialize_small_query_shared_gate_tail(device: torch.device) -> None:
    engine = get_small_query_shared_gate_tail(device)
    if engine.initialized or not engine.supported:
        return
    if torch.npu.is_current_stream_capturing():
        raise RuntimeError("Initialize small-query shared gate before capture")
    source = torch.zeros((_ROWS, _HIDDEN), dtype=torch.bfloat16, device=device)
    weight = torch.zeros((1, _HIDDEN), dtype=torch.bfloat16, device=device)
    engine(source, weight, source, source)
    engine.initialized = True


def small_query_shared_gate_tail(source, weight, shared, routed):
    engine = get_small_query_shared_gate_tail(source.device)
    if not engine.initialized:
        raise RuntimeError("Small-query shared gate was not initialized before capture")
    return engine(source, weight, shared, routed)
