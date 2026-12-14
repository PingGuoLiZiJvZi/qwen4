# SPDX-License-Identifier: Apache-2.0
"""Fixed 8-AIV BF16 routed combine + shared gate/tail; no communication."""
import ctypes
from functools import lru_cache
from pathlib import Path
import torch
import torch_npu

class NativeMoETail:
    def __init__(self, device):
        self.device = device
        self.supported_device = torch.npu.get_device_name(device).startswith("Ascend910B4")
        path = Path(__file__).resolve().parents[1] / "libqwen4_moe_complete_tail.so"
        if not path.is_file():
            raise RuntimeError(f"Missing {path}; rebuild before enabling native joint MoE tail")
        self.library = ctypes.CDLL(str(path))
        self.launch = self.library.qwen4_moe_complete_tail_v1_launch
        self.launch.argtypes = [ctypes.c_void_p] * 6
        self.launch.restype = ctypes.c_int

    def supports(self, source, weight, projected, probabilities):
        tensors = (source, weight, projected, probabilities)
        return (
            self.supported_device
            and all(t.device == self.device and t.is_contiguous()
                    and t.data_ptr() % 32 == 0 for t in tensors)
            and source.shape == weight.shape == (1, 2048)
            and projected.shape == (9, 2048) and probabilities.shape == (1, 8)
            and source.dtype == weight.dtype == projected.dtype == torch.bfloat16
            and probabilities.dtype == torch.float32
            and all(torch_npu.get_npu_format(t) in (0, 2) for t in tensors)
        )

    def run(self, source, weight, projected, probabilities):
        if not self.supports(source, weight, projected, probabilities):
            raise ValueError("Unsupported native joint MoE tail metadata")
        output = torch.empty_like(source)
        code = self.launch(torch.npu.current_stream(self.device).npu_stream,
                           source.data_ptr(), weight.data_ptr(), projected.data_ptr(),
                           probabilities.data_ptr(), output.data_ptr())
        if code:
            raise RuntimeError(f"Native joint MoE tail launch failed: {code}")
        return output

@lru_cache(maxsize=8)
def get_native_moe_tail(device):
    """Load only during weight processing; never keep per-call tensors."""
    return NativeMoETail(device)
