# SPDX-License-Identifier: Apache-2.0
"""Measured one-token BF16 2048 -> 6144 projection with NZ weights.

The caller opts in during loading and prepares the sole weight storage as NZ.
The launch is reached inside the existing opaque unquantized_gemm custom op.
All dynamic inputs remain pointers in the captured graph.
"""

import ctypes
from functools import lru_cache
from pathlib import Path

import torch
import torch_npu

_INPUT_WIDTH = 2048
_OUTPUT_WIDTH = 6144
_FRACTAL_NZ = 29


def supports_direct_dense_gemv(
    source: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> bool:
    """Inspect metadata only; other shapes and layouts retain native linear."""
    return (
        bias is None
        and source.device.type == "npu"
        and source.device == weight.device
        and source.dtype == weight.dtype == torch.bfloat16
        and source.ndim >= 2
        and source.shape[-1] == _INPUT_WIDTH
        and source.numel() == _INPUT_WIDTH
        and source.is_contiguous()
        and source.data_ptr() % 32 == 0
        and weight.shape == (_OUTPUT_WIDTH, _INPUT_WIDTH)
        and weight.stride() == (_INPUT_WIDTH, 1)
        and weight.storage_offset() == 0
        and torch_npu.get_npu_format(source) in (0, 2)
        and torch_npu.get_npu_format(weight) == _FRACTAL_NZ
    )


class DirectDenseGemv:
    def __init__(self, device: torch.device):
        self.device = device
        self.supported_device = torch.npu.get_device_name(device).startswith("Ascend910B4")
        path = Path(__file__).resolve().parents[1] / "libdirect_dense_gemv.so"
        if not path.is_file():
            raise RuntimeError(f"Missing {path}; rebuild native operators before enabling enable_single_token_dense_gemv")
        self.library = ctypes.CDLL(str(path))
        self.library.direct_dense_gemv_launch.argtypes = [ctypes.c_void_p] * 4
        self.library.direct_dense_gemv_launch.restype = ctypes.c_int

    def project(self, source: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if not self.supported_device or source.device != self.device or not supports_direct_dense_gemv(source, weight, None):
            raise ValueError("Unsupported direct dense GEMV inputs or device")
        output = source.new_empty((*source.shape[:-1], _OUTPUT_WIDTH))
        code = self.library.direct_dense_gemv_launch(
            torch.npu.current_stream(self.device).npu_stream,
            source.data_ptr(), weight.data_ptr(), output.data_ptr(),
        )
        if code:
            raise RuntimeError(f"Direct dense GEMV launch failed: {code}")
        return output


@lru_cache(maxsize=8)
def get_direct_dense_gemv(device: torch.device) -> DirectDenseGemv:
    """Prepare the native handle during weight loading, before capture."""
    return DirectDenseGemv(device)
