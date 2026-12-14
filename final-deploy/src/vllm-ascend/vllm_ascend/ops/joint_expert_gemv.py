# SPDX-License-Identifier: Apache-2.0
"""Joint BF16 local routed/shared projections; the owner retains TP and gating.

Only fixed I=256 single-token local experts are supported. The router owner
must prove eight valid distinct local IDs. No weight conversion occurs here.
"""

import ctypes
from functools import lru_cache
from pathlib import Path

import torch
import torch_npu

from vllm_ascend.ops.triton.single_token_moe import single_token_moe_combine, supports_single_token_moe


_JOINT_ROWS = 9
_ROUTED_ROWS = 8
_HIDDEN = 2048
_INTERMEDIATE = 256
_MAX_LOCAL_EXPERTS = 256
_GM_ALIGNMENT = 32


def supports_joint_down_gemv(
    source: torch.Tensor, routed_weight: torch.Tensor,
    shared_weight: torch.Tensor, ids: torch.Tensor,
) -> bool:
    """Fixed raw ABI metadata guard; ID validity belongs to the router owner."""
    tensors = (source, routed_weight, shared_weight, ids)
    return (
        source.device.type == "npu"
        and all(tensor.device == source.device for tensor in tensors)
        and source.dtype == routed_weight.dtype == shared_weight.dtype == torch.bfloat16
        and source.shape == (_JOINT_ROWS, _INTERMEDIATE)
        and source.is_contiguous()
        and routed_weight.ndim == 3
        and _ROUTED_ROWS <= routed_weight.shape[0] <= _MAX_LOCAL_EXPERTS
        and routed_weight.shape[1:] == (_INTERMEDIATE, _HIDDEN)
        and routed_weight.stride() == (_INTERMEDIATE * _HIDDEN, 1, _INTERMEDIATE)
        and shared_weight.shape == (_HIDDEN, _INTERMEDIATE)
        and shared_weight.is_contiguous()
        and ids.shape == (1, _ROUTED_ROWS)
        and ids.dtype in (torch.int32, torch.int64)
        and ids.is_contiguous()
        and all(torch_npu.get_npu_format(tensor) in (0, 2) for tensor in tensors)
        and all(tensor.data_ptr() % _GM_ALIGNMENT == 0 for tensor in tensors)
    )


def supports_joint_gate_gemv(
    source: torch.Tensor, routed_weight: torch.Tensor,
    shared_weight: torch.Tensor, ids: torch.Tensor,
) -> bool:
    """Fixed raw gate ABI; dynamic ID validity belongs to the router owner."""
    tensors = (source, routed_weight, shared_weight, ids)
    width = 2 * _INTERMEDIATE
    return (
        source.device.type == "npu"
        and all(tensor.device == source.device for tensor in tensors)
        and source.dtype == routed_weight.dtype == shared_weight.dtype == torch.bfloat16
        and source.shape == (1, _HIDDEN)
        and source.is_contiguous()
        and routed_weight.ndim == 3
        and _ROUTED_ROWS <= routed_weight.shape[0] <= _MAX_LOCAL_EXPERTS
        and routed_weight.shape[1:] == (_HIDDEN, width)
        and routed_weight.stride() == (_HIDDEN * width, 1, _HIDDEN)
        and shared_weight.shape == (width, _HIDDEN)
        and shared_weight.is_contiguous()
        and ids.shape == (1, _ROUTED_ROWS)
        and ids.dtype in (torch.int32, torch.int64)
        and ids.is_contiguous()
        and all(torch_npu.get_npu_format(tensor) in (0, 2) for tensor in tensors)
        and all(tensor.data_ptr() % _GM_ALIGNMENT == 0 for tensor in tensors)
    )


def supports_joint_single_token_moe(
    source: torch.Tensor,
    routed_gate: torch.Tensor,
    routed_down: torch.Tensor,
    shared_gate: torch.Tensor,
    shared_down: torch.Tensor,
    ids: torch.Tensor,
    probabilities: torch.Tensor,
) -> bool:
    """Runtime metadata guard, called inside the opaque MoE forward entry."""
    return (
        supports_single_token_moe(source, routed_gate, routed_down, ids, probabilities)
        and routed_gate.stride() == (2048 * 512, 1, 2048)
        and routed_down.stride() == (256 * 2048, 1, 256)
        and shared_gate.shape == (512, 2048)
        and shared_down.shape == (2048, 256)
        and all(
            weight.device == source.device
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
            and torch_npu.get_npu_format(weight) in (0, 2)
            for weight in (shared_gate, shared_down)
        )
    )


class JointExpertGemv:
    def __init__(
        self, device: torch.device, enable_native_down: bool = False,
        enable_native_gate: bool = False,
    ):
        self.device = device
        self._raw_down_launch = None
        self._raw_gate_launch = None
        # Device-name queries belong to loading, never the captured hot path.
        native_device = (
            (enable_native_down or enable_native_gate)
            and torch.npu.get_device_name(device).startswith("Ascend910B4")
        )
        self._native_down_enabled = enable_native_down and native_device
        self._native_gate_enabled = enable_native_gate and native_device
        path = Path(__file__).resolve().parents[1] / "libjoint_expert_gemv.so"
        if not path.is_file():
            raise RuntimeError(f"Missing {path}; rebuild native operators before enabling joint single-token MoE")
        self.library = ctypes.CDLL(str(path))
        self.library.joint_expert_make_tiling.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p, ctypes.c_int]
        self.library.joint_expert_workspace_bytes.restype = ctypes.c_uint64
        self.library.joint_expert_launch.argtypes = (
            [ctypes.c_void_p] * 6 + [ctypes.c_uint32] * 4 + [ctypes.c_void_p] * 2
        )
        self.library.joint_expert_launch.restype = ctypes.c_int
        if self._native_down_enabled:
            try:
                self._raw_down_launch = self.library.joint_expert_down_raw_launch
            except AttributeError as exc:
                raise RuntimeError("Missing joint native down ABI; rebuild native operators before enabling it") from exc
            self._raw_down_launch.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_uint32]
            self._raw_down_launch.restype = ctypes.c_int
        if self._native_gate_enabled:
            try:
                self._raw_gate_launch = self.library.joint_expert_gate_raw_launch
            except AttributeError as exc:
                raise RuntimeError("Missing joint native gate ABI; rebuild native operators before enabling it") from exc
            self._raw_gate_launch.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_uint32]
            self._raw_gate_launch.restype = ctypes.c_int
        self.workspace_bytes = max(self.library.joint_expert_workspace_bytes(), 1024 * 1024)
        self.workspaces: dict[int, torch.Tensor] = {}
        self.tilings = {}
        for reduction in (2048, 256):
            host = ctypes.create_string_buffer(2048)
            size = self.library.joint_expert_make_tiling(reduction, 256, 256, host, len(host))
            if size <= 0:
                raise RuntimeError(f"Joint expert GEMV tiling failed: {size}")
            self.tilings[reduction] = torch.tensor(list(host.raw[:size]), device=device, dtype=torch.uint8)
        # Initialize the loading stream's workspace before any graph capture.
        self._workspace(torch.npu.current_stream(device))

    def _workspace(self, stream: torch.npu.Stream) -> torch.Tensor:
        workspace = self.workspaces.get(stream.stream_id)
        if workspace is None:
            workspace = torch.empty(self.workspace_bytes, device=self.device, dtype=torch.uint8)
            self.workspaces[stream.stream_id] = workspace
        return workspace

    def _project(
        self, source: torch.Tensor, routed_weight: torch.Tensor, shared_weight: torch.Tensor,
        ids: torch.Tensor, reduction: int, width: int,
    ) -> torch.Tensor:
        output = torch.empty((9, width), device=self.device, dtype=torch.bfloat16)
        stream = torch.npu.current_stream(self.device)
        if (
            self._raw_down_launch is not None
            and reduction == _INTERMEDIATE and width == _HIDDEN
            and source.device == self.device
            and supports_joint_down_gemv(source, routed_weight, shared_weight, ids)
        ):
            code = self._raw_down_launch(
                stream.npu_stream, source.data_ptr(), routed_weight.data_ptr(), shared_weight.data_ptr(),
                ids.data_ptr(), output.data_ptr(), int(ids.dtype == torch.int64),
            )
            if code != 0:
                raise RuntimeError(f"Joint native down GEMV launch failed: {code}")
            return output
        if (
            self._raw_gate_launch is not None
            and reduction == _HIDDEN and width == 2 * _INTERMEDIATE
            and source.device == self.device
            and supports_joint_gate_gemv(source, routed_weight, shared_weight, ids)
        ):
            code = self._raw_gate_launch(
                stream.npu_stream, source.data_ptr(), routed_weight.data_ptr(), shared_weight.data_ptr(),
                ids.data_ptr(), output.data_ptr(), int(ids.dtype == torch.int64),
            )
            if code != 0:
                raise RuntimeError(f"Joint native gate GEMV launch failed: {code}")
            return output
        workspace = self._workspace(stream)
        code = self.library.joint_expert_launch(
            stream.npu_stream, source.data_ptr(), routed_weight.data_ptr(), shared_weight.data_ptr(),
            ids.data_ptr(), output.data_ptr(), reduction, width, int(reduction == 2048), int(ids.dtype == torch.int64),
            workspace.data_ptr(), self.tilings[reduction].data_ptr(),
        )
        if code != 0:
            raise RuntimeError(f"Joint expert GEMV launch failed: {code}")
        return output

    def mlp_parts(
        self, source: torch.Tensor, routed_gate: torch.Tensor, routed_down: torch.Tensor,
        shared_gate: torch.Tensor, shared_down: torch.Tensor, ids: torch.Tensor, probabilities: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return BF16 routed sum and ungated shared partial, preserving boundaries.

        Engine construction belongs to weight loading; the runtime router
        decides eligibility using real tensors, never Dynamo fake metadata.
        """
        if not supports_joint_single_token_moe(
            source, routed_gate, routed_down, shared_gate, shared_down, ids, probabilities
        ):
            raise ValueError("Unsupported joint single-token MoE tensors")
        projected = self.mlp_projected(source, routed_gate, routed_down, shared_gate, shared_down, ids)
        routed = single_token_moe_combine(projected[:8], probabilities)
        return routed, projected[8:9]

    def mlp_projected(self, source, routed_gate, routed_down, shared_gate, shared_down, ids):
        """Return current-call BF16 expert rows, without owning their lifetime."""
        pair = self._project(source, routed_gate, shared_gate, ids, 2048, 512)
        activation = torch_npu.npu_swiglu(pair)
        return self._project(activation, routed_down, shared_down, ids, 256, 2048)


@lru_cache(maxsize=4)
def get_joint_expert_gemv(
    device: torch.device, enable_native_down: bool = False, enable_native_gate: bool = False,
) -> JointExpertGemv:
    return JointExpertGemv(device, enable_native_down=enable_native_down, enable_native_gate=enable_native_gate)
