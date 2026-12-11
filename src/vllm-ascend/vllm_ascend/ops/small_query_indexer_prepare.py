# SPDX-License-Identifier: Apache-2.0
"""Exact small-query indexer preparation inside the existing opaque QSA call.

One immutable-label/DSO owner is retained per worker device. The original builder
owns live suffix metadata and cache storage; no template bank or weight copy is
created. Construction and warmup happen before graph capture.
"""
import ctypes
import math
from pathlib import Path
from functools import lru_cache

import torch
import torch_npu


class SmallQueryIndexerPrepare:
    def __init__(self, device, library_path=None):
        self.device = torch.device(device)
        if self.device.index is None:
            self.device = torch.device('npu', torch.npu.current_device())
        self.supported_device = torch.npu.get_device_name(self.device).startswith('Ascend910B4')
        self.library = None
        self.indices = None
        self.overflow = None
        if not self.supported_device:
            return
        path = Path(library_path) if library_path is not None else Path(__file__).resolve().parents[1] / "libm3_li_prepare.so"
        if not path.is_file():
            raise RuntimeError(f"Missing {path}; build native operators before enabling enable_small_query_indexer_prepare")
        self.library = ctypes.CDLL(str(path.resolve()))
        self.library.m3_li_prepare_launch.argtypes = (
            [ctypes.c_void_p] * 17 + [ctypes.c_uint32] * 6 + [ctypes.c_float] * 2
        )
        self.library.m3_li_prepare_launch.restype = ctypes.c_int
        # Same immutable byte offsets as the existing native M1 norm; uploaded once.
        offsets = []
        for lane in range(64):
            half_lane = lane % 32
            axis = 1 if half_lane % 3 == 1 else (2 if half_lane % 3 == 2 and half_lane < 30 else 0)
            offsets.append(4 * (axis * 64 + lane))
        self.indices = torch.tensor(offsets, dtype=torch.uint32, device=self.device)
        self.overflow = torch.empty(8, dtype=torch.uint8, device=self.device)

    def supports(self, projected, query_gamma, key_gamma, rotary, positions, logical,
                 requests, starts, table, raw_slots, compressed_slots, raw_storage,
                 compressed, output):
        tensors = (projected, query_gamma, key_gamma, rotary, positions, logical,
                   requests, starts, table, raw_slots, compressed_slots, raw_storage,
                   compressed, output)
        if not self.supported_device:
            return False
        if any(t.device != self.device or t.device.type != 'npu' for t in tensors):
            return False
        if any(torch_npu.get_npu_format(t) not in (0, 2) for t in tensors):
            return False
        bf16 = (projected, query_gamma, key_gamma, rotary, raw_storage, compressed, output)
        if any(t.dtype != torch.bfloat16 for t in bf16):
            return False
        if any(t.data_ptr() % 32 for t in bf16 if t is not raw_storage) or raw_storage.data_ptr() % 8:
            return False
        if not all(t.is_contiguous() for t in tensors if t is not positions):
            return False
        if not (projected.shape == (3, 640) and query_gamma.shape == key_gamma.shape == (128,)
                and rotary.ndim == 2 and rotary.shape[0] > 0 and rotary.shape[1] == 64
                and positions.shape == (3, 3) and positions.dtype == torch.int64
                and 0 < positions.stride(0) < 2**32 and 0 < positions.stride(1) < 2**32
                and logical.shape == raw_slots.shape == compressed_slots.shape == (3,)
                and logical.dtype == raw_slots.dtype == compressed_slots.dtype == torch.int64
                and requests.shape == (3,) and starts.shape == (2,)
                and requests.dtype == starts.dtype == table.dtype == torch.int32
                and table.ndim == 2 and table.shape[0] == 1 and table.shape[1] > 0
                and raw_storage.ndim == 4 and raw_storage.shape[0] > 0
                and raw_storage.shape[1:] == (8, 1, 140)
                and compressed.ndim == 4 and compressed.shape[0] > 0
                and compressed.shape[1:] == (32, 1, 128) and output.shape == (3, 4, 128)):
            return False
        # Exact byte intervals allow disjoint provider views of the same storage.
        outputs = (raw_storage, compressed, output)
        readonly = tensors[:11]
        for i, writable in enumerate(outputs):
            lo, hi = writable.data_ptr(), writable.data_ptr() + writable.numel() * writable.element_size()
            for other in readonly + outputs[i + 1:]:
                other_lo = other.data_ptr()
                other_hi = other_lo + (1 + sum((size - 1) * stride for size, stride in zip(other.shape, other.stride()))) * other.element_size()
                if lo < other_hi and other_lo < hi:
                    return False
        return True

    def __call__(self, projected, query_gamma, key_gamma, rotary, positions, logical,
                 requests, starts, table, raw_slots, compressed_slots, raw_storage,
                 compressed, output, query_eps, key_eps):
        tensors = (projected, query_gamma, key_gamma, rotary, positions, logical,
                   requests, starts, table, raw_slots, compressed_slots, raw_storage,
                   compressed, output)
        if not self.supports(*tensors):
            raise ValueError('Unsupported small-query indexer prepare ABI')
        if not (math.isfinite(query_eps) and math.isfinite(key_eps) and query_eps > 0 and key_eps > 0):
            raise ValueError('Positive provider RMSNorm eps values are required')
        args = tensors + (self.indices, self.overflow)
        status = self.library.m3_li_prepare_launch(
            torch.npu.current_stream(self.device).npu_stream,
            *(t.data_ptr() for t in args), raw_storage.shape[0], compressed.shape[0],
            table.stride(0), rotary.shape[0], positions.stride(0), positions.stride(1),
            query_eps, key_eps,
        )
        if status:
            raise RuntimeError(f'm3_li_prepare_launch returned {status}')
        return output


@lru_cache(maxsize=8)
def get_small_query_indexer_prepare(device: torch.device) -> SmallQueryIndexerPrepare:
    """One device-local DSO and immutable MRoPE gather table per worker."""
    return SmallQueryIndexerPrepare(device)


@lru_cache(maxsize=8)
def initialize_small_query_indexer_prepare(device: torch.device) -> None:
    engine = get_small_query_indexer_prepare(device)
    if not engine.supported_device:
        return
    projected = torch.zeros((3, 640), dtype=torch.bfloat16, device=engine.device)
    gamma = torch.zeros((128,), dtype=torch.bfloat16, device=engine.device)
    rotary = torch.zeros((1, 64), dtype=torch.bfloat16, device=engine.device)
    positions = torch.zeros((3, 3), dtype=torch.int64, device=engine.device)
    logical = torch.zeros((3,), dtype=torch.int64, device=engine.device)
    requests = torch.zeros((3,), dtype=torch.int32, device=engine.device)
    starts = torch.tensor([0, 3], dtype=torch.int32, device=engine.device)
    table = torch.zeros((1, 1), dtype=torch.int32, device=engine.device)
    slots = torch.full((3,), -1, dtype=torch.int64, device=engine.device)
    raw = torch.empty((1, 8, 1, 140), dtype=torch.bfloat16, device=engine.device)
    compressed = torch.empty((1, 32, 1, 128), dtype=torch.bfloat16, device=engine.device)
    output = torch.empty((3, 4, 128), dtype=torch.bfloat16, device=engine.device)
    engine(projected, gamma, gamma, rotary, positions, logical, requests, starts,
           table, slots, slots, raw, compressed, output, 1e-6, 1e-6)


def maybe_small_query_indexer_prepare(projected, query_gamma, key_gamma, rotary,
                                     positions, logical, requests, starts, table,
                                     raw_slots, compressed_slots, raw_storage,
                                     compressed, query_eps, key_eps):
    # Called only inside the original opaque attention transaction. Runtime
    # descriptor rejection returns before any cache mutation or candidate launch.
    engine = get_small_query_indexer_prepare(projected.device)
    if not engine.supported_device:
        return None
    output = projected.new_empty((3, 4, 128))
    tensors = (projected, query_gamma, key_gamma, rotary, positions, logical,
               requests, starts, table, raw_slots, compressed_slots, raw_storage,
               compressed, output)
    if not engine.supports(*tensors):
        return None
    if not (math.isfinite(query_eps) and math.isfinite(key_eps) and query_eps > 0 and key_eps > 0):
        return None
    return engine(*tensors, query_eps, key_eps)
