# SPDX-License-Identifier: Apache-2.0
"""Three-AIV SUM after the original peer publication/Notify handshake."""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

import torch


class SmallQueryPeerSum:
    def __init__(self, device: torch.device):
        self.device = torch.device(device)
        self.supported = torch.npu.get_device_name(self.device).startswith("Ascend910B4")
        self.initialized = False
        if not self.supported:
            return
        path = Path(__file__).resolve().parents[1] / "libm3_peer_sum.so"
        if not path.is_file():
            raise RuntimeError(f"Missing {path}; rebuild before enabling small-query native peer SUM")
        self.library = ctypes.CDLL(str(path))
        self.launch = self.library.m3_peer_sum_launch
        self.launch.argtypes = [ctypes.c_void_p] * 5
        self.launch.restype = ctypes.c_int
        self.overflow = torch.empty(8, dtype=torch.uint8, device=self.device)

    def sum_into(self, local: int, remote: int, output: torch.Tensor) -> None:
        if not (output.device == self.device and output.shape == (3, 2048)
                and output.dtype == torch.bfloat16 and output.is_contiguous()):
            raise ValueError("Native peer SUM requires the original three-row BF16 output")
        code = self.launch(torch.npu.current_stream(self.device).npu_stream,
                           local, remote, output.data_ptr(), self.overflow.data_ptr())
        if code:
            raise RuntimeError(f"Small-query native peer SUM launch failed: {code}")


@lru_cache(maxsize=8)
def _get_small_query_peer_sum(device: torch.device) -> SmallQueryPeerSum:
    return SmallQueryPeerSum(device)


def initialize_small_query_peer_sum(device: torch.device) -> SmallQueryPeerSum | None:
    engine = _get_small_query_peer_sum(device)
    if not engine.supported:
        return None
    if not engine.initialized:
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("Initialize native peer SUM before capture")
        source = torch.zeros((3, 2048), dtype=torch.bfloat16, device=device)
        engine.sum_into(source.data_ptr(), source.data_ptr(), torch.empty_like(source))
        engine.initialized = True
    return engine
