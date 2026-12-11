# SPDX-License-Identifier: Apache-2.0
"""One BF16 NZ expert owner for native grouped GEMM and joint M1 projection.

Pack physical [E,N,K] exactly once, before graph capture. The registered
Parameters expose logical [E,K,N] transpose views of that same format-29
storage. Shared weights retain their existing ND owner. Online reload is
explicitly unsupported; no ND mirror or lazy conversion exists here.
"""

import ctypes
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
import torch_npu

_EXPERTS = 256
_HIDDEN = 2048
_INTERMEDIATE = 256
_TOP_K = 8
_NZ_FORMAT = 29
_ND_FORMATS = (0, 2)
_ALIGNMENT = 32
_RELOAD_ERROR = (
    "enable_bf16_expert_nz does not support online weight reload: the sole NZ "
    "expert storage is fixed before graph capture. Start a new worker to load "
    "a new checkpoint; checkpoint-format and kernel-format updates are refused."
)


def reject_bf16_expert_nz_reload() -> None:
    raise RuntimeError(_RELOAD_ERROR)


def validate_bf16_expert_nz_loading(layer, moe, vllm_config) -> None:
    """Reject unsupported ownership/topology before allocating or rebinding."""
    offload = getattr(vllm_config, "offload_config", None)
    if offload is not None and (offload.uva.cpu_offload_gb > 0 or offload.prefetch.offload_group_size > 0):
        raise ValueError("enable_bf16_expert_nz does not support CPU/UVA/prefetch weight offload")
    if not (
        moe.ep_size == 1
        and moe.tp_size == 2
        and moe.dp_size == 1
        and moe.pcp_size == 1
        and not moe.is_sequence_parallel
        and not moe.has_bias
        and getattr(layer, "quant_config", None) is None
        and moe.num_experts == _EXPERTS
        and getattr(layer, "_ascend_joint_single_token_moe_eligible", False) is True
        and getattr(layer, "ascend_expert_map", None) is None
        and getattr(layer, "global_redundant_expert_num", 0) == 0
        and not layer.apply_router_weight_on_input
        and layer.top_k == _TOP_K
        and getattr(layer.activation, "value", layer.activation) == "silu"
        and not getattr(layer.moe_config, "swiglu_limit", 0.0)
        and not getattr(layer, "swigluoai_uninterleave", False)
        and vllm_config.lora_config is None
        and not vllm_config.parallel_config.enable_eplb
        and torch.npu.get_device_name(layer.w13_weight.device).startswith("Ascend910B4")
    ):
        raise ValueError("enable_bf16_expert_nz requires eligible BF16 TP2/DP1/EP1/PCP1 joint MoE on Ascend910B4")


def _physical_nd(weight, reduction, width):
    if weight.shape == (_EXPERTS, width, reduction) and weight.is_contiguous():
        return weight
    if weight.shape == (_EXPERTS, reduction, width) and weight.stride() == (
        reduction * width,
        1,
        reduction,
    ):
        return weight.transpose(1, 2)
    raise ValueError("enable_bf16_expert_nz requires physical contiguous [E,N,K] expert weights")


@dataclass(frozen=True)
class Bf16ExpertNzOwner:
    gate_physical: torch.Tensor
    down_physical: torch.Tensor

    def __post_init__(self):
        if not (
            self.gate_physical.shape == (_EXPERTS, 2 * _INTERMEDIATE, _HIDDEN)
            and self.down_physical.shape == (_EXPERTS, _HIDDEN, _INTERMEDIATE)
            and self.gate_physical.device.type == "npu"
            and self.down_physical.device == self.gate_physical.device
            and all(
                t.dtype == torch.bfloat16
                and t.is_contiguous()
                and torch_npu.get_npu_format(t) == _NZ_FORMAT
                and t.storage_offset() == 0
                and t.data_ptr() % _ALIGNMENT == 0
                for t in (self.gate_physical, self.down_physical)
            )
        ):
            raise ValueError("Expected sole physical [E,N,K] BF16 format-29 expert owners")

    @property
    def gate_gmm_view(self):
        return self.gate_physical.transpose(1, 2)

    @property
    def down_gmm_view(self):
        return self.down_physical.transpose(1, 2)

    def validate_parameters(self, layer) -> None:
        for parameter, view in (
            (layer.w13_weight, self.gate_gmm_view),
            (layer.w2_weight, self.down_gmm_view),
        ):
            if not (
                parameter.data_ptr() == view.data_ptr()
                and parameter.shape == view.shape
                and parameter.stride() == view.stride()
                and parameter.device == view.device
                and parameter.dtype == view.dtype
                and parameter.storage_offset() == 0
                and torch_npu.get_npu_format(parameter) == _NZ_FORMAT
            ):
                raise RuntimeError(
                    "BF16 NZ expert owner changed after initialization; captured addresses must stay fixed"
                )

    @classmethod
    def install(cls, layer):
        """Cold-load only; keep Parameter objects/loader attributes, retire ND."""
        existing = getattr(layer, "_ascend_bf16_expert_nz_owner", None)
        if existing is not None:
            existing.validate_parameters(layer)
            return existing
        gate = _physical_nd(layer.w13_weight, _HIDDEN, 2 * _INTERMEDIATE)
        down = _physical_nd(layer.w2_weight, _INTERMEDIATE, _HIDDEN)
        if not (
            gate.device.type == "npu"
            and down.device == gate.device
            and all(
                t.dtype == torch.bfloat16 and t.storage_offset() == 0 and torch_npu.get_npu_format(t) in _ND_FORMATS
                for t in (gate, down)
            )
        ):
            raise ValueError("enable_bf16_expert_nz requires initial BF16 ND expert weights")
        # Validate both packed allocations before binding either Parameter.
        owner = cls(torch_npu.npu_format_cast(gate, _NZ_FORMAT), torch_npu.npu_format_cast(down, _NZ_FORMAT))
        # replace_parameter may copy into the old ND allocation. Only cold-load
        # rebinding preserves the actual NZ storage descriptor and all loader
        # attributes on the existing Parameter object.
        layer.w13_weight.data = owner.gate_gmm_view
        layer.w2_weight.data = owner.down_gmm_view
        layer._ascend_bf16_expert_nz_owner = owner
        owner.validate_parameters(layer)
        return owner


def supports_bf16_expert_nz_single_token(source, gate, down, ids, probabilities) -> bool:
    """Metadata only; the existing router proves valid distinct local IDs."""
    return (
        source.device.type == "npu"
        and source.shape == (1, _HIDDEN)
        and source.dtype == gate.dtype == down.dtype == torch.bfloat16
        and gate.shape == (_EXPERTS, _HIDDEN, 2 * _INTERMEDIATE)
        and down.shape == (_EXPERTS, _INTERMEDIATE, _HIDDEN)
        and gate.stride() == (_HIDDEN * 2 * _INTERMEDIATE, 1, _HIDDEN)
        and down.stride() == (_INTERMEDIATE * _HIDDEN, 1, _INTERMEDIATE)
        and ids.shape == probabilities.shape == (1, _TOP_K)
        and ids.dtype in (torch.int32, torch.int64)
        and probabilities.dtype in (torch.bfloat16, torch.float32)
        and all(
            t.device == source.device and t.is_contiguous() and torch_npu.get_npu_format(t) in _ND_FORMATS
            for t in (source, ids, probabilities)
        )
        and all(
            t.device == source.device and t.storage_offset() == 0 and torch_npu.get_npu_format(t) == _NZ_FORMAT
            for t in (gate, down)
        )
        and all(t.data_ptr() % _ALIGNMENT == 0 for t in (source, gate, down, ids, probabilities))
    )


def supports_bf16_expert_nz_joint(source, gate, down, shared_gate, shared_down, ids, probabilities) -> bool:
    return (
        supports_bf16_expert_nz_single_token(source, gate, down, ids, probabilities)
        and shared_gate.shape == (2 * _INTERMEDIATE, _HIDDEN)
        and shared_down.shape == (_HIDDEN, _INTERMEDIATE)
        and all(
            t.device == source.device
            and t.dtype == torch.bfloat16
            and t.is_contiguous()
            and torch_npu.get_npu_format(t) in _ND_FORMATS
            and t.data_ptr() % _ALIGNMENT == 0
            for t in (shared_gate, shared_down)
        )
    )


class Bf16ExpertNzJoint:
    """The validated M1 native ABI; only routed B DMA differs from ND."""

    def __init__(self, device):
        self.device = device
        path = Path(__file__).resolve().parents[1] / "libr113_expert_nz.so"
        if not path.is_file():
            raise RuntimeError(f"Missing {path}; rebuild native operators before enabling BF16 expert NZ")
        self.library = ctypes.CDLL(str(path))
        self.gate_launch = self.library.r113_joint_gate_nz_launch
        self.down_launch = self.library.r113_joint_down_nz_launch
        for launch in (self.gate_launch, self.down_launch):
            launch.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_uint32]
            launch.restype = ctypes.c_int

    def mlp_projected(self, source, gate, down, shared_gate, shared_down, ids):
        # Runtime eligibility is checked by the existing opaque MoE entry.
        stream = torch.npu.current_stream(self.device).npu_stream
        pair = torch.empty((_TOP_K + 1, 2 * _INTERMEDIATE), dtype=torch.bfloat16, device=self.device)
        code = self.gate_launch(
            stream,
            source.data_ptr(),
            gate.data_ptr(),
            shared_gate.data_ptr(),
            ids.data_ptr(),
            pair.data_ptr(),
            int(ids.dtype == torch.int64),
        )
        if code:
            raise RuntimeError(f"BF16 expert NZ gate launch failed: {code}")
        activation = torch_npu.npu_swiglu(pair)
        out = torch.empty((_TOP_K + 1, _HIDDEN), dtype=torch.bfloat16, device=self.device)
        code = self.down_launch(
            stream,
            activation.data_ptr(),
            down.data_ptr(),
            shared_down.data_ptr(),
            ids.data_ptr(),
            out.data_ptr(),
            int(ids.dtype == torch.int64),
        )
        if code:
            raise RuntimeError(f"BF16 expert NZ down launch failed: {code}")
        return out

    def mlp_parts(self, source, gate, down, shared_gate, shared_down, ids, probabilities):
        from vllm_ascend.ops.triton.single_token_moe import single_token_moe_combine

        projected = self.mlp_projected(source, gate, down, shared_gate, shared_down, ids)
        return single_token_moe_combine(projected[:_TOP_K], probabilities), projected[_TOP_K:]


@lru_cache(maxsize=4)
def get_bf16_expert_nz_joint(device):
    return Bf16ExpertNzJoint(device)
