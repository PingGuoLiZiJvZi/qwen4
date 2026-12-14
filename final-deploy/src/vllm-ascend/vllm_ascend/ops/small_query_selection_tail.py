# SPDX-License-Identifier: Apache-2.0
"""Opt-in integer tail for the three-row request-layout QSA transaction.

Resolve the DSO and immutable labels before capture. The caller's opaque QSA
transaction owns scoring, cache updates and the lifetime of returned outputs.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

import torch
import torch_npu

_ROWS = 3
_GROUPS = 512
_OUTPUT_WIDTH = 2051
_SIGNED_DTYPES = (torch.int32, torch.int64)


class SmallQuerySelectionTail:
    def __init__(self, device: torch.device, library: str | None = None):
        self.device = torch.device(device)
        if self.device.index is None:
            self.device = torch.device("npu", torch.npu.current_device())
        self.supported_device = torch.npu.get_device_name(self.device).startswith("Ascend910B4")
        self.library = None
        self.indices = None
        self.overflow = None
        if not self.supported_device:
            return
        path = Path(library) if library is not None else Path(__file__).resolve().parents[1] / "libsmall_query_selection_tail.so"
        if not path.is_file():
            raise RuntimeError(
                f"Missing {path}; build native operators before enabling enable_small_query_selection_tail"
            )
        self.library = ctypes.CDLL(str(path))
        self.launch = self.library.small_query_selection_tail_launch
        self.launch.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_uint32] * 7
        self.launch.restype = ctypes.c_int
        # One immutable 2 KiB label table per device, never a sequence/template bank.
        self.indices = torch.arange(_GROUPS, device=self.device, dtype=torch.int32).to(torch.uint32)
        # Stable overflow address for the CANN-generated entry, including graph replays.
        self.overflow = torch.zeros((2,), device=self.device, dtype=torch.int32)

    def supports(self, groups, positions, lengths, requests, out) -> bool:
        tensors = (groups, positions, lengths, requests, out)
        return bool(
            self.supported_device
            and all(t.device == self.device and t.is_contiguous() for t in tensors)
            and all(torch_npu.get_npu_format(t) in (0, 2) for t in tensors)
            and groups.shape == (_ROWS, _GROUPS)
            and groups.stride() == (_GROUPS, 1)
            and groups.dtype == torch.int32
            and groups.data_ptr() % 32 == 0
            and positions.shape == requests.shape == (_ROWS,)
            and lengths.shape == (1,)
            and lengths.dtype == torch.int32
            and all(t.dtype in _SIGNED_DTYPES for t in (positions, requests))
            and out.shape == (_ROWS, _OUTPUT_WIDTH)
            and out.stride() == (_OUTPUT_WIDTH, 1)
            and out.dtype == torch.int32
        )

    def finish(self, groups, positions, lengths, requests, out):
        if not self.supports(groups, positions, lengths, requests, out):
            raise ValueError("Unsupported small-query selection tail metadata")
        sparse = torch.empty((1, _ROWS, _GROUPS), device=self.device, dtype=torch.int32)
        count = torch.empty((1, _ROWS), device=self.device, dtype=torch.int32)
        code = self.launch(
            torch.npu.current_stream(self.device).npu_stream,
            groups.data_ptr(), self.indices.data_ptr(), positions.data_ptr(), lengths.data_ptr(),
            requests.data_ptr(), out.data_ptr(), sparse.data_ptr(), count.data_ptr(), self.overflow.data_ptr(),
            _ROWS, groups.element_size(), positions.element_size(), lengths.element_size(),
            requests.element_size(), groups.stride(0), out.stride(0),
        )
        if code:
            raise RuntimeError(f"Small-query selection tail launch failed: {code}")
        return sparse, count


@lru_cache(maxsize=8)
def get_small_query_selection_tail(device: torch.device) -> SmallQuerySelectionTail:
    """The worker owns one immutable-label/DSO object per device."""
    return SmallQuerySelectionTail(device)


def initialize_small_query_selection_tail(device: torch.device) -> None:
    engine = get_small_query_selection_tail(device)
    if not engine.supported_device:
        return
    # Register the single non-templated entry before capture; dtype widths are
    # runtime arguments, so this does not create shape/dtype kernel variants.
    groups = torch.zeros((_ROWS, _GROUPS), device=engine.device, dtype=torch.int32)
    positions = torch.full((_ROWS,), -1, device=engine.device, dtype=torch.int64)
    lengths = torch.zeros((1,), device=engine.device, dtype=torch.int32)
    requests = torch.zeros((_ROWS,), device=engine.device, dtype=torch.int32)
    out = torch.empty((_ROWS, _OUTPUT_WIDTH), device=engine.device, dtype=torch.int32)
    engine.finish(groups, positions, lengths, requests, out)


def maybe_small_query_selection_tail(query, groups, positions, lengths, requests, max_seq_len, out):
    from vllm_ascend.ascend_config import get_ascend_config

    if (
        not get_ascend_config().enable_small_query_selection_tail
        or query.device.type != "npu"
        or query.shape != (_ROWS, 4, 128)
        or query.dtype != torch.bfloat16
        or max_seq_len != 32768
    ):
        return None
    engine = get_small_query_selection_tail(query.device)
    if not engine.supports(groups, positions, lengths, requests, out):
        return None
    return engine.finish(groups, positions, lengths, requests, out)
