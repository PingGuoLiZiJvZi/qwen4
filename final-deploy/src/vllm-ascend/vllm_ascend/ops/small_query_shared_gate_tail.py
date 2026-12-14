# SPDX-License-Identifier: Apache-2.0
"""Native small-batch BF16 shared expert gate and local routed-output tail."""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

import torch
import torch_npu

_ROWS = 3  # Retain the original warmup and original M3 launch ABI.
_SUPPORTED_ROWS = (2, 3, 4, 8)
_HIDDEN = 2048


def _b8_32tasks_enabled() -> bool:
    # Resolve once before graph capture; unset/unavailable configuration keeps
    # the original provider. Only a real typed bool enables the fixed B8 DSO.
    from vllm_ascend.ascend_config import get_ascend_config

    try:
        return getattr(get_ascend_config(), "enable_b8_shared_gate_tail_32tasks", False) is True
    except (AssertionError, RuntimeError):
        return False


def supports_small_query_shared_gate_tail(source, weight, shared, routed) -> bool:
    tensors = (source, weight, shared, routed)
    return bool(
        source.device.type == "npu"
        and source.ndim == 2
        and source.shape[0] in _SUPPORTED_ROWS
        and source.shape[1] == _HIDDEN
        and source.shape == shared.shape == routed.shape
        and weight.shape == (1, _HIDDEN)
        and all(t.device == source.device and t.dtype == torch.bfloat16
                and t.is_contiguous() and t.data_ptr() % 32 == 0
                and torch_npu.get_npu_format(t) in (0, 2) for t in tensors)
    )


class SmallQuerySharedGateTail:
    def __init__(self, device: torch.device, *, library_path: Path | None = None,
                 host_library_path: Path | None = None,
                 b8_library_path: Path | None = None):
        self.device = torch.device(device)
        self.supported = torch.npu.get_device_name(self.device).startswith("Ascend910B4")
        self.initialized = False
        self.b8_launch = None
        if not self.supported:
            return
        path = library_path or Path(__file__).resolve().parents[1] / "libm3_shared_gate_tail.so"
        if not path.is_file():
            raise RuntimeError(f"Missing {path}; rebuild operators before enabling small-query shared gate tail")
        self.library = ctypes.CDLL(str(path))
        self.launch = self.library.m3_shared_gate_tail_launch
        self.launch.argtypes = [ctypes.c_void_p] * 7
        self.launch.restype = ctypes.c_int
        host_path = host_library_path or path.with_name("libbatch_shared_gate_tail_host.so")
        if not host_path.is_file():
            raise RuntimeError(f"Missing {host_path}; build the CPU shared-gate host wrapper before capture")
        self.host_library = ctypes.CDLL(str(host_path))
        version = self.host_library.batch_shared_gate_tail_host_version
        version.argtypes = []
        version.restype = ctypes.c_uint32
        if version() != 1:
            raise RuntimeError("Unsupported shared-gate host wrapper ABI")
        bind_provider = self.host_library.m3_shared_gate_tail_bind_provider
        bind_provider.argtypes = [ctypes.c_void_p]
        bind_provider.restype = ctypes.c_int32
        code = bind_provider(self.library._handle)
        if code:
            raise RuntimeError(f"Shared-gate provider binding failed before capture: {code}")
        self.batch_launch = self.host_library.m3_shared_gate_tail_launch_rows
        self.batch_launch.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_uint32]
        self.batch_launch.restype = ctypes.c_int32
        if _b8_32tasks_enabled():
            b8_path = b8_library_path or path.with_name("libqwen4_b8_shared_gate_tail_32.so")
            if not b8_path.is_file():
                raise RuntimeError(f"Missing {b8_path}; build the fixed B8 shared gate tail before capture")
            self.b8_library = ctypes.CDLL(str(b8_path))
            self.b8_launch = self.b8_library.b8_shared_gate_tail_32_launch
            self.b8_launch.argtypes = [ctypes.c_void_p] * 7
            self.b8_launch.restype = ctypes.c_int32
        self.overflow = torch.empty(8, dtype=torch.uint8, device=self.device)

    def __call__(self, source, weight, shared, routed):
        if not self.supported or not supports_small_query_shared_gate_tail(source, weight, shared, routed):
            raise ValueError("Unsupported small-query shared gate tensors")
        output = torch.empty_like(shared)
        stream = torch.npu.current_stream(self.device).npu_stream
        pointers = (t.data_ptr() for t in (source, weight, shared, routed, output, self.overflow))
        if source.shape[0] == 8 and self.b8_launch is not None:
            # Same BF16 tree/boundaries, four 512-column tasks per request.
            code = self.b8_launch(stream, *pointers)
        elif source.shape[0] == _ROWS:
            # Keep the proven M3 host entry and its block count unchanged.
            code = self.launch(stream, *pointers)
        else:
            code = self.batch_launch(stream, *pointers, source.shape[0])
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
    if engine.b8_launch is not None:
        # Register and warm the independent B8 DSO outside graph capture too.
        b8_source = torch.zeros((8, _HIDDEN), dtype=torch.bfloat16, device=device)
        engine(b8_source, weight, b8_source, b8_source)
    engine.initialized = True


def small_query_shared_gate_tail(source, weight, shared, routed):
    engine = get_small_query_shared_gate_tail(source.device)
    if not engine.initialized:
        raise RuntimeError("Small-query shared gate was not initialized before capture")
    return engine(source, weight, shared, routed)
