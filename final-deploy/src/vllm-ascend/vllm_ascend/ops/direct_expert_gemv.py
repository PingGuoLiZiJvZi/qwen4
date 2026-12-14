# SPDX-License-Identifier: Apache-2.0
"""AscendC Cube GEMV for the opt-in, contiguous-K single-token MoE path.

The owner proves local valid distinct expert IDs using the existing MoE guard.
Weights remain logical [E,K,N] views of physical [E,N,K] storage. A device
engine owns immutable tilings and separate workspaces for each torch stream.
"""

import ctypes
from functools import lru_cache
from pathlib import Path

import torch
import torch_npu

_TOP_K = 8
_BASE_K = 256
_HIDDEN = 2048
_INTERMEDIATE = 256
# Task count = 8 experts * width / tile over 20 Cube cores. A finer tile on the
# wide down projection was measured slower (1347 -> 1408us): the extra
# per-task setup outweighs the better core balance, so both shapes keep 256.
_OUTPUT_TILE = 256


def _output_tile(width: int) -> int:
    del width
    return _OUTPUT_TILE


class DirectExpertGemv:
    def __init__(self, device: torch.device):
        self.device = device
        path = Path(__file__).resolve().parents[1] / "libdirect_expert_gemv.so"
        if not path.is_file():
            raise RuntimeError(f"Missing {path}; rebuild native operators before enabling enable_cube_moe")
        self.library = ctypes.CDLL(str(path))
        self.library.direct_expert_make_tiling.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p, ctypes.c_int]
        self.library.direct_expert_make_tiling.restype = ctypes.c_int
        self.library.direct_expert_workspace_bytes.restype = ctypes.c_uint64
        self.library.direct_expert_launch.argtypes = (
            [ctypes.c_void_p] * 5 + [ctypes.c_uint32] * 5 + [ctypes.c_void_p] * 2
        )
        self.library.direct_expert_launch.restype = ctypes.c_int
        self.workspace_bytes = max(self.library.direct_expert_workspace_bytes(), 1024 * 1024)
        self.workspaces: dict[int, torch.Tensor] = {}
        self.tilings = {}
        for reduction, width in ((_HIDDEN, 2 * _INTERMEDIATE), (_INTERMEDIATE, _HIDDEN)):
            host = ctypes.create_string_buffer(2048)
            size = self.library.direct_expert_make_tiling(
                reduction, _output_tile(width), _BASE_K, host, len(host)
            )
            if size <= 0:
                raise RuntimeError(f"Direct expert GEMV tiling failed: {size}")
            self.tilings[reduction] = torch.tensor(list(host.raw[:size]), device=device, dtype=torch.uint8)

    def project(
        self, source: torch.Tensor, weight: torch.Tensor, expert_ids: torch.Tensor, *, shared_input: bool
    ) -> torch.Tensor:
        """Project validated local experts, preserving BF16 output boundaries.

        Does not read IDs on the CPU or mutate input tensors. Different streams
        receive separate scratch space; a graph retains its workspace owner.
        """
        reduction, width = weight.shape[1:]
        expected = (_HIDDEN, 2 * _INTERMEDIATE) if shared_input else (_INTERMEDIATE, _HIDDEN)
        if not (
            (reduction, width) == expected
            and source.shape == (1 if shared_input else _TOP_K, reduction)
            and source.device == weight.device == expert_ids.device == self.device
            and source.dtype == weight.dtype == torch.bfloat16
            and source.is_contiguous()
            and weight.stride() == (reduction * width, 1, reduction)
            and 8 <= weight.shape[0] <= 256
            and expert_ids.shape == (1, _TOP_K)
            and expert_ids.is_contiguous()
            and expert_ids.dtype in (torch.int32, torch.int64)
            and all(torch_npu.get_npu_format(tensor) in (0, 2) for tensor in (source, weight, expert_ids))
        ):
            raise ValueError("Unsupported direct expert GEMV inputs")
        output = torch.empty((_TOP_K, width), device=self.device, dtype=source.dtype)
        stream = torch.npu.current_stream(self.device)
        key = stream.stream_id
        workspace = self.workspaces.get(key)
        if workspace is None:
            workspace = torch.empty(self.workspace_bytes, device=self.device, dtype=torch.uint8)
            self.workspaces[key] = workspace
        # Resolving the native stream drains preceding torch host-queue work;
        # it does not synchronize the device. Runtime launch is graph-capturable.
        native_stream = stream.npu_stream
        code = self.library.direct_expert_launch(
            native_stream, source.data_ptr(), weight.data_ptr(), expert_ids.data_ptr(), output.data_ptr(),
            reduction, width, _output_tile(width), int(shared_input), int(expert_ids.dtype == torch.int64),
            workspace.data_ptr(), self.tilings[reduction].data_ptr(),
        )
        if code != 0:
            raise RuntimeError(f"Direct expert GEMV launch failed: {code}")
        return output

    def gate_up(self, source: torch.Tensor, weight: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
        return torch_npu.npu_swiglu(self.project(source, weight, expert_ids, shared_input=True))

    def down(self, activation: torch.Tensor, weight: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
        return self.project(activation, weight, expert_ids, shared_input=False)


@lru_cache(maxsize=2)
def get_direct_expert_gemv(device: torch.device) -> DirectExpertGemv:
    """One engine per device worker; construct before model graph capture."""
    return DirectExpertGemv(device)
