# SPDX-License-Identifier: Apache-2.0
"""B1 GDN input pair using the two original unquantized weight owners."""
import ctypes
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)


@dataclass(frozen=True)
class _WeightOwner:
    # A plain record neither registers another Parameter nor copies storage.
    layer: object
    weight: torch.Tensor
    method: object
    role: str
    # Constant metadata resolved from the completed original weight at load.
    # Dynamo must not read a ModelWeightParameter attribute through this record.
    device: torch.device


def supports_joint_gdn_input_projection(source, main_weight, ba_weight) -> bool:
    return (
        source.shape == (1, 2048)
        and source.device.type == "npu"
        and source.device == main_weight.device == ba_weight.device
        and source.dtype == main_weight.dtype == ba_weight.dtype == torch.bfloat16
        and source.is_contiguous() and source.data_ptr() % 32 == 0
        and main_weight.shape == (6144, 2048)
        and ba_weight.shape == (32, 2048)
        and main_weight.stride() == ba_weight.stride() == (2048, 1)
        and main_weight.storage_offset() == ba_weight.storage_offset() == 0
        and main_weight.data_ptr() % 32 == ba_weight.data_ptr() % 32 == 0
        and torch_npu.get_npu_format(source) in (0, 2)
        and torch_npu.get_npu_format(main_weight) == 29
        and torch_npu.get_npu_format(ba_weight) in (0, 2)
    )


class JointGDNInputProjection:
    def __init__(self, device):
        self.device = device
        self.supported_device = torch.npu.get_device_name(device).startswith("Ascend910B4")
        self.library = None
        if not self.supported_device:
            return
        path = Path(__file__).resolve().parents[1] / "libqwen4_gdn_input_pair_21.so"
        if not path.is_file():
            raise RuntimeError(
                f"Missing {path}; rebuild native operators before enabling "
                "enable_single_token_joint_gdn_input_projection"
            )
        self.library = ctypes.CDLL(str(path))
        self.library.qwen4_gdn_input_pair_21_launch.argtypes = [ctypes.c_void_p] * 6
        self.library.qwen4_gdn_input_pair_21_launch.restype = ctypes.c_int

    def project(self, source, main_weight, ba_weight):
        main_out = source.new_empty((1, 6144))
        ba_out = source.new_empty((1, 32))
        code = self.library.qwen4_gdn_input_pair_21_launch(
            torch.npu.current_stream(self.device).npu_stream,
            source.data_ptr(), main_weight.data_ptr(), ba_weight.data_ptr(),
            main_out.data_ptr(), ba_out.data_ptr(),
        )
        if code:
            raise RuntimeError(f"Joint GDN input projection launch failed: {code}")
        return main_out, ba_out


@lru_cache(maxsize=8)
def get_joint_gdn_input_projection(device):
    """Resolve the DSO during normal weight loading, before capture."""
    return JointGDNInputProjection(device)



def _original_tp_shard_reject_reason(layer) -> str | None:
    """Check original shard metadata without a collective or tensor read."""
    if getattr(layer, "disable_tp", None) is not False:
        return "tp_disabled_or_unknown"
    if getattr(layer, "custom_op", None) is not None:
        return "custom_parallel_op"
    if type(getattr(layer, "tp_size", None)) is not int or layer.tp_size != 2:
        return "tp_size_not_original_2"
    if type(getattr(layer, "tp_rank", None)) is not int or layer.tp_rank not in (0, 1):
        return "tp_rank_not_original_0_or_1"
    try:
        group = get_tp_group()
    except (AssertionError, RuntimeError):
        return "tp_group_unavailable"
    if getattr(group, "world_size", None) != 2:
        return "tp_group_size_not_2"
    if getattr(group, "rank_in_group", None) != layer.tp_rank:
        return "tp_group_rank_mismatch"
    if getattr(layer, "tp_group", None) is not None and layer.tp_group is not group:
        return "foreign_tp_group"
    return None


def _uses_original_tp_shard(layer) -> bool:
    """Ordinary merged linears expose tp_size/rank, without a tp_group field."""
    return _original_tp_shard_reject_reason(layer) is None


def _reject_joint_gdn_input_weight(layer, reason: str) -> None:
    # Only the opt-in load hook calls this; forward never consults diagnostics.
    layer._joint_gdn_input_weight_reject_reason = reason
    logger.debug("Joint GDN input owner rejected: prefix=%s reason=%s",
                 getattr(layer, "prefix", "<unknown>"), reason)


def initialize_joint_gdn_input_weight(layer, method, *, enabled) -> None:
    """Register completed original Parameters; explain opt-in load rejection."""
    layer._joint_gdn_input_weight_owner = None
    if enabled is not True:
        return
    layer._joint_gdn_input_weight_reject_reason = None
    try:
        config = get_current_vllm_config()
    except (AssertionError, RuntimeError):
        _reject_joint_gdn_input_weight(layer, "current_vllm_config_unavailable")
        return
    parallel = getattr(config, "parallel_config", None)
    if not hasattr(config, "lora_config") or config.lora_config is not None:
        _reject_joint_gdn_input_weight(layer, "lora_config_not_disabled")
        return
    if not hasattr(config, "speculative_config") or config.speculative_config is not None:
        _reject_joint_gdn_input_weight(layer, "speculative_config_not_disabled")
        return
    for name, value in (
        ("tensor_parallel_size", 2), ("pipeline_parallel_size", 1),
        ("data_parallel_size", 1), ("prefill_context_parallel_size", 1),
        ("decode_context_parallel_size", 1),
    ):
        if getattr(parallel, name, None) != value:
            _reject_joint_gdn_input_weight(layer, f"{name}_not_{value}")
            return
    if type(method).__name__ != "AscendUnquantizedLinearMethod":
        _reject_joint_gdn_input_weight(layer, "non_original_unquantized_method")
        return
    if getattr(layer, "quant_method", None) is not method:
        _reject_joint_gdn_input_weight(layer, "quant_method_identity_changed")
        return
    if getattr(layer, "quant_config", None) is not None:
        _reject_joint_gdn_input_weight(layer, "quant_config_not_none")
        return
    if getattr(layer, "bias", None) is not None:
        _reject_joint_gdn_input_weight(layer, "bias_not_none")
        return
    if getattr(layer, "gather_output", None) is not False:
        _reject_joint_gdn_input_weight(layer, "gather_output_not_false")
        return
    if getattr(layer, "skip_bias_add", None) is not False:
        _reject_joint_gdn_input_weight(layer, "skip_bias_add_not_false")
        return
    if getattr(layer, "precast_fp32_weight", False):
        _reject_joint_gdn_input_weight(layer, "precast_fp32_weight")
        return
    reason = _original_tp_shard_reject_reason(layer)
    if reason is not None:
        _reject_joint_gdn_input_weight(layer, reason)
        return
    if (getattr(layer, "pcp_group", None) is not None
            and getattr(layer.pcp_group, "world_size", None) != 1):
        _reject_joint_gdn_input_weight(layer, "projection_pcp_group_size_not_1")
        return
    weight = getattr(layer, "weight", None)
    if not isinstance(weight, torch.nn.Parameter):
        _reject_joint_gdn_input_weight(layer, "weight_not_parameter")
        return
    if weight.is_meta:
        _reject_joint_gdn_input_weight(layer, "weight_is_meta")
        return
    if weight.device.type != "npu":
        _reject_joint_gdn_input_weight(layer, "weight_not_npu")
        return
    if weight.dtype != torch.bfloat16:
        _reject_joint_gdn_input_weight(layer, "weight_not_bf16")
        return
    if weight.stride() != (2048, 1):
        _reject_joint_gdn_input_weight(layer, "weight_stride_not_2048_1")
        return
    if weight.storage_offset() != 0:
        _reject_joint_gdn_input_weight(layer, "weight_storage_offset_not_0")
        return
    if weight.data_ptr() % 32:
        _reject_joint_gdn_input_weight(layer, "weight_address_not_32_aligned")
        return
    prefix = getattr(layer, "prefix", "")
    if prefix.endswith(".in_proj_qkvz"):
        role, shape, formats = "main", (6144, 2048), (29,)
    elif prefix.endswith(".in_proj_ba"):
        role, shape, formats = "ba", (32, 2048), (0, 2)
    else:
        _reject_joint_gdn_input_weight(layer, "unsupported_projection_prefix")
        return
    if weight.shape != shape:
        _reject_joint_gdn_input_weight(layer, f"{role}_weight_shape_mismatch")
        return
    if torch_npu.get_npu_format(weight) not in formats:
        _reject_joint_gdn_input_weight(layer, f"{role}_weight_format_mismatch")
        return
    # Keep the pre-existing fail-fast behavior for a missing DSO/symbol.
    if not get_joint_gdn_input_projection(weight.device).supported_device:
        _reject_joint_gdn_input_weight(layer, "unsupported_device")
        return
    layer._joint_gdn_input_weight_owner = _WeightOwner(layer, weight, method, role, weight.device)
    logger.debug("Joint GDN input owner registered: prefix=%s role=%s", prefix, role)


def summarize_joint_gdn_input_owners(model, *, enabled) -> dict | None:
    """Once per completed backbone load, before compilation/capture.

    The generic loader runs all quant-method hooks before children-first model
    hooks. This reads only module/Parameter identity and group metadata.
    """
    if enabled is not True:
        return None
    counts = {role: {"seen": 0, "registered": 0} for role in ("main", "ba")}
    rejected = {}
    first_reject = None
    pairs = {}
    for name, module in model.named_modules():
        prefix = getattr(module, "prefix", name)
        if prefix.endswith(".in_proj_qkvz"):
            role, suffix = "main", ".in_proj_qkvz"
        elif prefix.endswith(".in_proj_ba"):
            role, suffix = "ba", ".in_proj_ba"
        else:
            continue
        counts[role]["seen"] += 1
        owner = getattr(module, "_joint_gdn_input_weight_owner", None)
        accepted = (isinstance(owner, _WeightOwner) and owner.layer is module
                    and owner.role == role and owner.weight is getattr(module, "weight", None)
                    and owner.method is getattr(module, "quant_method", None))
        pairs.setdefault(prefix[:-len(suffix)], set())
        if accepted:
            counts[role]["registered"] += 1
            pairs[prefix[:-len(suffix)]].add(role)
        else:
            reason = getattr(module, "_joint_gdn_input_weight_reject_reason", None)
            reason = reason or ("owner_identity_changed" if owner is not None else "initialize_hook_not_observed")
            rejected[reason] = rejected.get(reason, 0) + 1
            if first_reject is None:
                first_reject = {"prefix": prefix, "role": role, "reason": reason}
    try:
        group = get_tp_group()
        rank, size = getattr(group, "rank_in_group", None), getattr(group, "world_size", None)
    except (AssertionError, RuntimeError):
        rank, size = None, None
    result = {"tp_rank": rank, "tp_size": size, "roles": counts,
              "pairs_registered": sum(roles == {"main", "ba"} for roles in pairs.values()),
              "pairs_seen": len(pairs), "first_reject": first_reject,
              "rejection_counts": rejected}
    logger.info("Joint GDN input owners after weight load: tp_rank=%s tp_size=%s "
                "main=%s/%s ba=%s/%s pairs=%s/%s first_reject=%s rejection_counts=%s",
                rank, size, counts["main"]["registered"], counts["main"]["seen"],
                counts["ba"]["registered"], counts["ba"]["seen"],
                result["pairs_registered"], result["pairs_seen"], first_reject, rejected)
    return result


def can_use_joint_gdn_input_projection(layer, source, pcp_group) -> bool:
    """Trace fixed layout/owner identity; the dynamic row count stays opaque."""
    main = getattr(layer, "in_proj_qkvz", None)
    ba = getattr(layer, "in_proj_ba", None)
    mo = getattr(main, "_joint_gdn_input_weight_owner", None)
    bo = getattr(ba, "_joint_gdn_input_weight_owner", None)
    return (
        isinstance(mo, _WeightOwner) and isinstance(bo, _WeightOwner)
        and main is mo.layer and ba is bo.layer
        and mo.role == "main" and bo.role == "ba"
        and getattr(main, "weight", None) is mo.weight
        and getattr(ba, "weight", None) is bo.weight
        and getattr(main, "quant_method", None) is mo.method
        and getattr(ba, "quant_method", None) is bo.method
        and getattr(main, "bias", None) is None and getattr(ba, "bias", None) is None
        and getattr(layer, "quant_config", None) is None
        and (pcp_group is None or getattr(pcp_group, "world_size", None) == 1)
        and source.ndim == 2 and source.shape[-1] == 2048
        and source.dtype == torch.bfloat16
        and source.device.type == "npu" and source.is_contiguous()
        and source.device == mo.device == bo.device
    )


def single_token_joint_gdn_input_projection(
    source: torch.Tensor, main_weight: torch.Tensor, ba_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if supports_joint_gdn_input_projection(source, main_weight, ba_weight):
        engine = get_joint_gdn_input_projection(source.device)
        if engine.supported_device:
            return engine.project(source, main_weight, ba_weight)
    # Unsupported owners retain their module calls before this opaque boundary.
    # A captured range starts at prefill M, so non-B1 calls must retain both
    # original opaque GEMMs (including their SK/runtime specializations).
    return (torch.ops.vllm.unquantized_gemm(source, main_weight, None),
            torch.ops.vllm.unquantized_gemm(source, ba_weight, None))


def single_token_joint_gdn_input_projection_fake(
    source: torch.Tensor, main_weight: torch.Tensor, ba_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (source.new_empty((*source.shape[:-1], main_weight.shape[0])),
            source.new_empty((*source.shape[:-1], ba_weight.shape[0])))


direct_register_custom_op(
    op_name="single_token_joint_gdn_input_projection",
    op_func=single_token_joint_gdn_input_projection,
    fake_impl=single_token_joint_gdn_input_projection_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
