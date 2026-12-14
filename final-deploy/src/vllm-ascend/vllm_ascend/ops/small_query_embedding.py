# SPDX-License-Identifier: Apache-2.0
"""Optional original-owner small-row masked embedding, before the original TP SUM."""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

import torch
import torch_npu
from vllm.utils.torch_utils import direct_register_custom_op

_HIDDEN = 2048


def supports_small_query_embedding(ids, weight, start, end) -> bool:
    return bool(
        ids.device.type == "npu" and ids.device == weight.device
        and ids.ndim == 1 and ids.numel() in (1, 3)
        and ids.dtype in (torch.int32, torch.int64)
        and weight.dtype == torch.bfloat16 and weight.shape == (end - start, _HIDDEN)
        and ids.is_contiguous() and weight.is_contiguous()
        and torch_npu.get_npu_format(weight) in (0, 2)
    )


class SmallQueryEmbedding:
    def __init__(self, device: torch.device):
        self.device = torch.device(device)
        self.supported = torch.npu.get_device_name(self.device).startswith("Ascend910B4")
        self.initialized = False
        if not self.supported:
            return
        path = Path(__file__).resolve().parents[1] / "libsmall_query_embedding.so"
        if not path.is_file():
            raise RuntimeError(f"Missing {path}; rebuild before enabling small-query embedding")
        self.library = ctypes.CDLL(str(path))
        self.launch = self.library.small_query_embedding_launch
        self.launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int64] * 2 + [ctypes.c_uint32] * 2 + [ctypes.c_void_p]
        self.launch.restype = ctypes.c_int
        self.overflow = torch.empty(8, dtype=torch.uint8, device=self.device)

    def lookup(self, ids, weight, start, end):
        output = torch.empty((ids.numel(), _HIDDEN), dtype=weight.dtype, device=ids.device)
        code = self.launch(torch.npu.current_stream(ids.device).npu_stream,
                           ids.data_ptr(), weight.data_ptr(), output.data_ptr(),
                           start, end, ids.numel(), ids.element_size(), self.overflow.data_ptr())
        if code:
            raise RuntimeError(f"Small-query embedding launch failed: {code}")
        return output


@lru_cache(maxsize=8)
def get_small_query_embedding(device: torch.device) -> SmallQueryEmbedding:
    return SmallQueryEmbedding(device)


def initialize_small_query_embedding(device: torch.device) -> None:
    engine = get_small_query_embedding(device)
    if engine.initialized or not engine.supported:
        return
    if torch.npu.is_current_stream_capturing():
        raise RuntimeError("Initialize small-query embedding before capture")
    # Invalid IDs exercise the single registered ABI without reading any weight.
    ids = torch.full((3,), -1, dtype=torch.int64, device=device)
    weight = torch.empty((1, _HIDDEN), dtype=torch.bfloat16, device=device)
    engine.lookup(ids, weight, 0, 1)
    engine.initialized = True


def small_query_embedding(ids: torch.Tensor, weight: torch.Tensor, start: int, end: int) -> torch.Tensor:
    engine = get_small_query_embedding(ids.device)
    if engine.supported and supports_small_query_embedding(ids, weight, start, end):
        if not engine.initialized:
            raise RuntimeError("Small-query embedding was not initialized before capture")
        return engine.lookup(ids, weight, start, end)
    # Same unquantized, no-added-vocabulary local contract for unsupported layouts.
    valid = (ids >= start) & (ids < end)
    local = valid * (ids - start * valid)
    output = torch.nn.functional.embedding(local.long(), weight)
    output.masked_fill_(~valid.unsqueeze(-1), 0)
    return output


def small_query_embedding_fake(ids: torch.Tensor, weight: torch.Tensor, start: int, end: int) -> torch.Tensor:
    return weight.new_empty((ids.numel(), weight.shape[1]))


direct_register_custom_op(
    op_name="small_query_embedding", op_func=small_query_embedding,
    fake_impl=small_query_embedding_fake, mutates_args=[], dispatch_key="PrivateUse1",
)
