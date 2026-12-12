# SPDX-License-Identifier: Apache-2.0
"""Opt-in BF16 two-to-four-row 2048->6144 projection with the existing sole NZ weight."""
import ctypes
from functools import lru_cache
from pathlib import Path

import torch
import torch_npu

_INPUT_WIDTH = 2048
_OUTPUT_WIDTH = 6144
_FRACTAL_NZ = 29


def supports_small_query_dense_gemm(source, weight, bias) -> bool:
    """Metadata-only guard; other row counts/shapes/dtypes/layouts use native linear."""
    return (
        bias is None
        and source.device.type == "npu"
        and source.device == weight.device
        and source.dtype == weight.dtype == torch.bfloat16
        and source.ndim == 2
        and 2 <= source.shape[0] <= 4
        and source.shape[1] == _INPUT_WIDTH
        and source.is_contiguous()
        and source.data_ptr() % 32 == 0
        and weight.shape == (_OUTPUT_WIDTH, _INPUT_WIDTH)
        and weight.stride() == (_INPUT_WIDTH, 1)
        and weight.storage_offset() == 0
        and weight.data_ptr() % 32 == 0
        and torch_npu.get_npu_format(source) in (0, 2)
        and torch_npu.get_npu_format(weight) == _FRACTAL_NZ
    )


class SmallQueryDenseGemm:
    def __init__(self, device: torch.device):
        self.device = device
        self.supported_device = torch.npu.get_device_name(device).startswith("Ascend910B4")
        self.library = None
        if not self.supported_device:
            return
        path = Path(__file__).resolve().parents[1] / "libdense_small_query.so"
        if not path.is_file():
            raise RuntimeError(
                f"Missing {path}; rebuild native operators before enabling "
                "enable_small_query_dense_gemm"
            )
        self.library = ctypes.CDLL(str(path))
        self.library.small_query_dense_launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint32]
        self.library.small_query_dense_launch.restype = ctypes.c_int

    def project(self, source: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if (
            not self.supported_device
            or source.device != self.device
            or not supports_small_query_dense_gemm(source, weight, None)
        ):
            raise ValueError("Unsupported small-query dense GEMM shape/layout/device")
        output = source.new_empty((source.shape[0], _OUTPUT_WIDTH))
        code = self.library.small_query_dense_launch(
            torch.npu.current_stream(self.device).npu_stream,
            source.data_ptr(), weight.data_ptr(), output.data_ptr(), source.shape[0],
        )
        if code:
            raise RuntimeError(f"Small-query dense GEMM launch failed: {code}")
        return output


@lru_cache(maxsize=8)
def get_small_query_dense_gemm(device: torch.device) -> SmallQueryDenseGemm:
    """Resolve hardware/DSO during weight loading, before graph capture."""
    return SmallQueryDenseGemm(device)
