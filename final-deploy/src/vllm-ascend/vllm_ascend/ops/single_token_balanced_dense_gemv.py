# SPDX-License-Identifier: Apache-2.0
"""Opt-in BF16 one-row 2048->6144 projection with the existing sole NZ weight."""
import ctypes
from functools import lru_cache
from pathlib import Path

import torch
import torch_npu

_INPUT_WIDTH = 2048
_OUTPUT_WIDTH = 6144
_FRACTAL_NZ = 29


def supports_single_token_balanced_dense_gemv(source, weight, bias) -> bool:
    """Metadata-only guard; prefill, other shapes/dtypes/layouts use native linear."""
    return (
        bias is None
        and source.device.type == "npu"
        and source.device == weight.device
        and source.dtype == weight.dtype == torch.bfloat16
        and source.shape == (1, _INPUT_WIDTH)
        and source.is_contiguous()
        and source.data_ptr() % 32 == 0
        and weight.shape == (_OUTPUT_WIDTH, _INPUT_WIDTH)
        and weight.stride() == (_INPUT_WIDTH, 1)
        and weight.storage_offset() == 0
        and weight.data_ptr() % 32 == 0
        and torch_npu.get_npu_format(source) in (0, 2)
        and torch_npu.get_npu_format(weight) == _FRACTAL_NZ
    )


class SingleTokenBalancedDenseGemv:
    def __init__(self, device: torch.device):
        self.device = device
        self.supported_device = torch.npu.get_device_name(device).startswith("Ascend910B4")
        self.library = None
        if not self.supported_device:
            return
        path = Path(__file__).resolve().parents[1] / "libsingle_token_balanced_dense_gemv.so"
        if not path.is_file():
            raise RuntimeError(
                f"Missing {path}; rebuild native operators before enabling "
                "enable_single_token_balanced_dense_gemv"
            )
        self.library = ctypes.CDLL(str(path))
        self.library.single_token_balanced_dense_gemv_launch.argtypes = [ctypes.c_void_p] * 4
        self.library.single_token_balanced_dense_gemv_launch.restype = ctypes.c_int

    def project(self, source: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if (
            not self.supported_device
            or source.device != self.device
            or not supports_single_token_balanced_dense_gemv(source, weight, None)
        ):
            raise ValueError("Unsupported balanced dense GEMV shape/layout/device")
        output = source.new_empty((1, _OUTPUT_WIDTH))
        code = self.library.single_token_balanced_dense_gemv_launch(
            torch.npu.current_stream(self.device).npu_stream,
            source.data_ptr(), weight.data_ptr(), output.data_ptr(),
        )
        if code:
            raise RuntimeError(f"Balanced dense GEMV launch failed: {code}")
        return output


@lru_cache(maxsize=8)
def get_single_token_balanced_dense_gemv(device: torch.device) -> SingleTokenBalancedDenseGemv:
    """Resolve hardware/DSO during weight loading, before graph capture."""
    return SingleTokenBalancedDenseGemv(device)
