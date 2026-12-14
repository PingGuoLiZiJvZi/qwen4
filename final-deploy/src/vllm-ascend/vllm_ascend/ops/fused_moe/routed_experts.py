#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
from collections.abc import Iterable

import torch
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.distributed.utils import is_weak_contiguous
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.model_executor.layers.fused_moe import FusedMoERouter, RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod
from vllm.model_executor.model_loader.reload.types import WeightReloadValidator
from vllm.model_executor.utils import replace_parameter

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX, use_cann_megamoe
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.expert_transfer.expert_offload_utils import expert_offload_weights
from vllm_ascend.lora.fused_moe import sync_lora_context
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEWeights, build_fused_experts_input
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.fused_moe.dataclass.shared_experts import RoutedMoEMilestones
from vllm_ascend.ops.fused_moe.eplb import use_allgather_eplb
from vllm_ascend.ops.fused_moe.force_eplb import get_force_eplb_topk
from vllm_ascend.ops.fused_moe.moe_comm_method import (
    AllGatherCommImpl,
    FusedExpertsResult,
    get_moe_comm_method,
)
from vllm_ascend.ops.fused_moe.moe_utils import get_moe_num_logical_experts
from vllm_ascend.ops.fused_moe.prepare_finalize import PrepareAndFinalizeWithAllGather
from vllm_ascend.ops.fused_moe.router.fused_topk_router import AscendFusedTopKRouter
from vllm_ascend.ops.fused_moe.router.grouped_topk_router import AscendGroupedTopKRouter
from vllm_ascend.quantization.nz import NzCastSpec
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import (
    ACL_FORMAT_FRACTAL_NZ,
    _should_trans_nz,
    maybe_trans_nz,
    transpose_expert_weight_last_two_dims,
)


class AscendUnquantizedFusedMoEMethod(UnquantizedFusedMoEMethod):
    """Unquantized MoE method with Ascend-specific kernels.

    The MLP stage is orchestrated by ``MoeActionMethod`` through the same
    gmm1 / act_quant / gmm2 hooks as the quantized schemes. This class
    duck-types the hook interface instead of inheriting ``AscendMoEScheme``
    because it must extend the upstream ``UnquantizedFusedMoEMethod``.
    """

    quant_type = QuantType.NONE
    _small_batch_gmm_enabled: bool = False
    _single_token_moe_enabled: bool = False
    _cube_moe_engine = None
    _joint_moe_engine = None
    _joint_tail_engine = None
    _bf16_expert_nz_owner = None
    _small_group_gmm_hint_enabled: bool = False
    # B8 has the clearest paired gain; B2/B4 remain validation-only.
    _small_group_gmm_hint_batches = (8,)

    def __init__(self, moe: FusedMoEConfig = None):
        super().__init__(moe=moe)
        self.lora_context = None
        self._lora_routing = None

    def set_lora_context(self, lora_context) -> None:
        self.lora_context = lora_context

    @property
    def is_monolithic(self) -> bool:
        return False

    def maybe_make_prepare_finalize(self, routing_tables=None):
        # Ascend uses its own MoE communication and forward_impl path.
        # Do not let upstream modular-kernel initialization replace it.
        return None

    @staticmethod
    def get_eplb_weight_views(layer) -> list[torch.Tensor]:
        w13 = getattr(layer, "w13_weight_list", None) or getattr(layer, "w13_weight", None)
        w2 = getattr(layer, "w2_weight_list", None) or getattr(layer, "w2_weight", None)
        weights = []
        if w13 is not None:
            weights.append(w13)
        if w2 is not None:
            weights.append(w2)
        w13_bias = getattr(layer, "w13_bias", None)
        w2_bias = getattr(layer, "w2_bias", None)
        if w13_bias is not None:
            weights.append(w13_bias)
        if w2_bias is not None:
            weights.append(w2_bias)
        return weights

    def supports_fused_activation(self, activation) -> bool:
        return False

    def process_weights_after_loading(self, layer):
        super(UnquantizedFusedMoEMethod, self).process_weights_after_loading(layer)

        # Keep expert-aware loaders attached for later online weight updates.
        config = get_ascend_config()
        self._joint_tail_engine = None
        enable_fused_mc2 = config.enable_fused_mc2
        self._small_batch_gmm_enabled = getattr(config, "enable_small_batch_gmm", False) is True
        self._single_token_moe_enabled = getattr(config, "enable_single_token_moe", False) is True
        if config.enable_bf16_expert_nz:
            from vllm_ascend.ops.bf16_expert_nz import (
                Bf16ExpertNzOwner,
                get_bf16_expert_nz_joint,
                validate_bf16_expert_nz_loading,
            )

            validate_bf16_expert_nz_loading(layer, self.moe, get_current_vllm_config())
            # Resolve every native ABI before replacing either weight allocation.
            joint_engine = get_bf16_expert_nz_joint(layer.w13_weight.device)
            if config.enable_native_single_token_moe_tail_fusion:
                from vllm_ascend.ops.native_moe_tail import get_native_moe_tail

                self._joint_tail_engine = get_native_moe_tail(layer.w13_weight.device)
            self._bf16_expert_nz_owner = Bf16ExpertNzOwner.install(layer)
            # The owner validator proves BF16/NZ, TP2/DP1/EP1/PCP1, no
            # quantization/LoRA/EPLB/remapping/offload, H2048/I256/top8.
            self._small_group_gmm_hint_enabled = (
                getattr(config, "enable_small_query_gmm_expected_tokens", False) is True
                and get_current_vllm_config().speculative_config is None
            )
            self._joint_moe_engine = joint_engine
            self._cube_moe_engine = None
            logger.info_once(
                "Using sole BF16 NZ expert owners for original grouped GMM and native joint single-token MoE."
            )
            return
        if self._try_prepare_contiguous_k_weights(layer, config):
            if getattr(config, "enable_cube_moe", False) is True and torch.npu.get_device_name().startswith("Ascend910B"):
                from vllm_ascend.ops.direct_expert_gemv import get_direct_expert_gemv

                self._cube_moe_engine = get_direct_expert_gemv(layer.w13_weight.device)
                if getattr(config, "enable_joint_single_token_moe", False) is True and getattr(
                    layer, "_ascend_joint_single_token_moe_eligible", False
                ) is True:
                    from vllm_ascend.ops.joint_expert_gemv import get_joint_expert_gemv

                    self._joint_moe_engine = get_joint_expert_gemv(
                        layer.w13_weight.device,
                        enable_native_down=config.enable_single_token_moe_down_gemv,
                        enable_native_gate=config.enable_single_token_moe_gate_gemv,
                    )
                    if (getattr(config, "enable_native_single_token_moe_tail_fusion", False) is True
                            and torch.npu.get_device_name(layer.w13_weight.device).startswith("Ascend910B4")):
                        from vllm_ascend.ops.native_moe_tail import get_native_moe_tail
                        self._joint_tail_engine = get_native_moe_tail(layer.w13_weight.device)
                logger.info_once("Using native Cube GEMV for contiguous-K single-token BF16 MoE.")
            logger.info_once("Using contiguous-K BF16 MoE weight views while retaining original weight storage.")
            return
        # TODO: Revisit how this check is structured. For example, decide whether to
        # reuse storage in the same place that chooses the expert weight format.
        for name in ("w13_weight", "w2_weight"):
            weight = getattr(layer, name)
            transposed = transpose_expert_weight_last_two_dims(self._maybe_pad_weight(weight.data))
            if weight.shape != transposed.shape and (enable_fused_mc2 or _should_trans_nz(transposed)):
                # NZ packing reads the NPU storage's base shape. Reusing the
                # pre-transpose storage here would pack a rectangular matrix
                # with its old dimensions.
                weight.data = transposed
            else:
                # Preserve the storage used by captured graphs across direct reloads.
                replace_parameter(layer, name, transposed)

        # TODO: Current dispatch_ffn_combine/mega_moe fusion operator ONLY supports NZ format.
        # Therefore, we must cast weights to NZ when fusion is enabled.
        # Once the underlying dispatch_ffn_combine/mega_moe operator is updated to support
        # ND format (or other formats), remove this specific 'if' check and the forced
        # npu_format_cast. At that point, the operator should be able to handle weights
        # in their native format without explicit casting here.
        if enable_fused_mc2:
            use_megamoe = use_cann_megamoe(get_current_vllm_config())
            if not use_megamoe:
                layer.w13_weight.data = torch_npu.npu_format_cast(layer.w13_weight.data, ACL_FORMAT_FRACTAL_NZ)
                layer.w2_weight.data = torch_npu.npu_format_cast(layer.w2_weight.data, ACL_FORMAT_FRACTAL_NZ)
            if use_megamoe:
                if use_megamoe and get_current_hardware_profile().supports(HardwareCapability.CANN_MEGAMOE_MXFP):
                    logger.warning_once(
                        "Unquantized MoE weights are not supported by the A5 mega moe "
                        "(FUSED_MC2) operator. Falling back to the original MoE "
                        "computation for this layer."
                    )
                    layer.w13_weight.data = maybe_trans_nz(layer.w13_weight.data)
                    layer.w2_weight.data = maybe_trans_nz(layer.w2_weight.data)
                else:
                    layer.w13_weight_list = [weight.clone() for weight in layer.w13_weight.data.unbind(dim=0)]
                    layer.w2_weight_list = [weight.clone() for weight in layer.w2_weight.data.unbind(dim=0)]
                    del layer.w13_weight
                    del layer.w2_weight
                    torch.npu.empty_cache()
        else:
            layer.w13_weight.data = maybe_trans_nz(layer.w13_weight.data)
            layer.w2_weight.data = maybe_trans_nz(layer.w2_weight.data)

    def _try_prepare_contiguous_k_weights(self, layer, config) -> bool:
        if not (
            getattr(config, "enable_contiguous_k_moe", False) is True
            and self._single_token_moe_enabled
            and not config.enable_fused_mc2
            and self.moe.ep_size == 1
            and not self.moe.has_bias
            and getattr(layer, "ascend_expert_map", None) is None
            and getattr(layer, "global_redundant_expert_num", 0) == 0
        ):
            return False
        vllm_config = get_current_vllm_config()
        if vllm_config.lora_config is not None or vllm_config.parallel_config.enable_eplb:
            return False
        from vllm_ascend.ops.triton.single_token_moe import contiguous_k_moe_weight_views

        weights = (layer.w13_weight, layer.w2_weight)
        views = contiguous_k_moe_weight_views(*weights)
        if views is None or any(
            weight.device.type != "npu" or torch_npu.get_npu_format(weight) not in (0, 2)
            or _should_trans_nz(view)
            for weight, view in zip(weights, views)
        ):
            return False
        # Both views are validated before installing either. replace_parameter
        # retains loader attributes and these same-storage views require no copy.
        for name, weight, view in zip(("w13_weight", "w2_weight"), weights, views):
            if weight.shape != view.shape or weight.stride() != view.stride():
                replace_parameter(layer, name, view)
        return True

    def apply(
        self,
        layer,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        activation = getattr(layer, "activation", "silu")
        if getattr(layer, "swigluoai_uninterleave", False):
            activation = "swigluoai_uninterleave"

        moe_comm_method = _EXTRA_CTX.moe_comm_method
        if self._single_token_moe_enabled:
            direct_result = self._try_single_token_moe(
                layer, x, topk_weights, topk_ids, activation, moe_comm_method,
                shared_experts=shared_experts, shared_input=shared_experts_input,
            )
            if direct_result is not None:
                return direct_result
        return moe_comm_method.fused_experts(
            fused_experts_input=build_fused_experts_input(
                hidden_states=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                layer=layer,
                quant_type=QuantType.NONE,
                expert_map=layer.ascend_expert_map,
                global_redundant_expert_num=layer.global_redundant_expert_num,
                mc2_mask=layer.ascend_mc2_mask,
                apply_router_weight_on_input=layer.apply_router_weight_on_input,
                pertoken_scale=layer.ascend_pertoken_scale,
                activation=activation,
                lora_context=getattr(layer, "_ascend_moe_lora_context", None),
            ),
            quant_method=self,
        )

    def _try_single_token_moe(
        self, layer, x: torch.Tensor, topk_weights: torch.Tensor,
        topk_ids: torch.Tensor, activation, moe_comm_method,
        *, shared_experts=None, shared_input: torch.Tensor | None = None,
    ) -> FusedExpertsResult | None:
        # Prepare/finalize (including the TP reduction) stay with the comm
        # method. Only local single-token dispatch/MLP/combine are replaced.
        if not (
            isinstance(moe_comm_method, AllGatherCommImpl)
            and self.moe.ep_size == 1
            and not self.moe.has_bias
            and activation == MoEActivation.SILU
            and not (getattr(layer.moe_config, "swiglu_limit", 0.0) or 0.0)
            and not getattr(layer, "swigluoai_uninterleave", False)
            and layer.ascend_expert_map is None
            and layer.global_redundant_expert_num == 0
            and not layer.apply_router_weight_on_input
            and getattr(layer, "_ascend_moe_lora_context", None) is None
            and self.lora_context is None
            and self._lora_routing is None
            and getattr(layer.router, "eplb_state", None) is None
        ):
            return None
        w1, w2 = self.get_mlp_weights(layer)
        if isinstance(w1, list) or isinstance(w2, list) or w1.shape[0] != self.moe.num_experts:
            return None
        from vllm_ascend.ops.fused_moe.moe_mlp import maybe_record_event
        from vllm_ascend.ops.triton.single_token_moe import (
            single_token_moe_combine,
            single_token_moe_down,
            single_token_moe_gate_up,
            supports_single_token_moe,
        )

        nz_owner = self._bf16_expert_nz_owner
        if nz_owner is None:
            eligible = supports_single_token_moe(x, w1, w2, topk_ids, topk_weights)
        else:
            from vllm_ascend.ops.bf16_expert_nz import supports_bf16_expert_nz_single_token

            nz_owner.validate_parameters(layer)
            eligible = supports_bf16_expert_nz_single_token(x, w1, w2, topk_ids, topk_weights)
        if not eligible:
            return None
        joint_engine = self._joint_moe_engine
        if (
            joint_engine is not None
            and shared_experts is not None
            and shared_experts.joint_single_token_moe is True
            and not shared_experts.multistream_overlap
            and shared_experts.lora_context is None
            and shared_input is not None
            and shared_input.shape == x.shape
            and shared_input.data_ptr() == x.data_ptr()
        ):
            from vllm_ascend.ops.joint_expert_gemv import supports_joint_single_token_moe

            shared_gate = shared_experts.layer.gate_up_proj.weight
            shared_down = shared_experts.layer.down_proj.weight
            joint_support = supports_joint_single_token_moe
            if nz_owner is not None:
                from vllm_ascend.ops.bf16_expert_nz import supports_bf16_expert_nz_joint

                joint_support = supports_bf16_expert_nz_joint
            if joint_support(x, w1, w2, shared_gate, shared_down, topk_ids, topk_weights):
                logger.info_once("Using joint BF16 single-token MoE: 18 gate tasks, 72 down tasks; shared input aliases routed input.")
                tail_engine = self._joint_tail_engine
                # Only the exact AllGather finalizer is identity in this topology.
                # The outer runner supplies joint shared input only for scale=1,
                # no output transform and its existing local gate/add policy.
                if (tail_engine is not None and layer.return_with_event is True
                        and type(moe_comm_method) is AllGatherCommImpl
                        and type(moe_comm_method.prepare_finalize) is PrepareAndFinalizeWithAllGather
                        and layer.moe_config.dp_size == 1 and layer.moe_config.pcp_size == 1
                        and layer.moe_config.ep_size == 1 and layer.moe_config.tp_size == 2
                        and layer.moe_config.is_sequence_parallel is False):
                    projected = joint_engine.mlp_projected(x, w1, w2, shared_gate, shared_down, topk_ids)
                    if shared_experts.supports_joint_tail(x, projected, topk_weights, tail_engine):
                        from vllm_ascend.ops.fused_moe.dataclass.joint_tail import JointMoETailPayload
                        return FusedExpertsResult(
                            routed_out=None,
                            joint_tail_payload=JointMoETailPayload(x, projected, topk_weights, tail_engine),
                        )
                    # Unsupported metadata retains the old probability/BF16
                    # combine and old gate-tail behavior, never silent new math.
                    routed = single_token_moe_combine(projected[:8], topk_weights)
                    return FusedExpertsResult(routed_out=routed, joint_shared_out=projected[8:9])
                routed, shared = joint_engine.mlp_parts(x, w1, w2, shared_gate, shared_down, topk_ids, topk_weights)
                return FusedExpertsResult(routed_out=routed, joint_shared_out=shared)
        if nz_owner is not None:
            # Unsupported joint metadata uses the original CANN GMMs with the
            # same NZ owner. Never pass NZ storage to an ND-only GEMV kernel.
            return None
        before_dispatch_evt = maybe_record_event()
        cube_engine = getattr(self, "_cube_moe_engine", None)
        activation_output = (single_token_moe_gate_up(x, w1, topk_ids) if cube_engine is None
                             else cube_engine.gate_up(x, w1, topk_ids))
        before_gmm2_evt = maybe_record_event()
        projected = (single_token_moe_down(activation_output, w2, topk_ids) if cube_engine is None
                     else cube_engine.down(activation_output, w2, topk_ids))
        before_combine_evt = maybe_record_event()
        output = single_token_moe_combine(projected, topk_weights)
        return FusedExpertsResult(
            routed_out=output,
            before_dispatch_evt=before_dispatch_evt,
            before_gmm2_evt=before_gmm2_evt,
            before_combine_evt=before_combine_evt,
            shared_activation_overlap_start_evt=before_gmm2_evt,
        )

    def get_fused_mc2_weights(self, layer):
        """Normalized weight payload for the FUSED_MC2 comm path."""
        w13_weight_list = getattr(layer, "w13_weight_list", None)
        w2_weight_list = getattr(layer, "w2_weight_list", None)
        if _EXTRA_CTX.use_mega_moe:
            w1 = w13_weight_list if isinstance(w13_weight_list, list) else [layer.w13_weight]
            w2 = w2_weight_list if isinstance(w2_weight_list, list) else [layer.w2_weight]
            w1_scale = None
            w2_scale = None
            w1_scale_bias = None
            w2_scale_bias = None
        else:
            w1 = w13_weight_list if isinstance(w13_weight_list, list) else [layer.w13_weight]
            w2 = w2_weight_list if isinstance(w2_weight_list, list) else [layer.w2_weight]
            w1_scale = [torch.tensor([], dtype=torch.int64)]
            w2_scale = [torch.tensor([], dtype=torch.int64)]
            w1_scale_bias = [torch.tensor([], dtype=torch.float32)]
            w2_scale_bias = [torch.tensor([], dtype=torch.float32)]
        return MoEWeights(
            w1=w1,
            w2=w2,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            w1_scale_bias=w1_scale_bias,
            w2_scale_bias=w2_scale_bias,
        )

    def get_mlp_weights(self, layer):
        w13_weight_list = getattr(layer, "w13_weight_list", None)
        w2_weight_list = getattr(layer, "w2_weight_list", None)
        w1 = w13_weight_list if isinstance(w13_weight_list, list) else layer.w13_weight
        w2 = w2_weight_list if isinstance(w2_weight_list, list) else layer.w2_weight
        return w1, w2

    def _maybe_transpose(self, weight, need_trans: bool):
        if not need_trans:
            return weight
        if isinstance(weight, list):
            return [w.transpose(1, 2) for w in weight]
        return weight.transpose(1, 2)

    def _small_group_gmm_tuning_config(self, mlp_compute_input, hidden_states, weight):
        """Metadata-only expected-token hint for the measured native GMM domain.

        This changes only native tiling. It never reads device counts, narrows
        the descriptor, changes router math, or replaces the grouped kernels.
        """
        owner = self._bf16_expert_nz_owner
        layer = mlp_compute_input.layer
        if not (
            self._small_group_gmm_hint_enabled
            and owner is not None
            and layer is not None
            and mlp_compute_input.lora_context is None
            and self.lora_context is None
            and not isinstance(weight, list)
            and hidden_states.device.type == "npu"
            and hidden_states.dtype == weight.dtype == torch.bfloat16
            and hidden_states.device == weight.device
            and hidden_states.ndim == 2
            and hidden_states.shape[0] in tuple(8 * b for b in self._small_group_gmm_hint_batches)
            and hidden_states.is_contiguous()
        ):
            return None
        # Preserve precisely the descriptor ABI measured for each row count.
        batch = hidden_states.shape[0] // 8
        expected_group_type = 2 if batch in (2, 4) else 1
        groups = mlp_compute_input.group_list
        expected_group_shape = (256, 2) if expected_group_type == 2 else (256,)
        if not (
            mlp_compute_input.group_list_type == expected_group_type
            and groups is not None
            and groups.shape == expected_group_shape
            and groups.dtype == torch.int64
            and groups.device == hidden_states.device
            and groups.is_contiguous()
        ):
            return None
        if hidden_states.shape[1] == 2048:
            physical = owner.gate_physical
            shape, stride = (256, 2048, 512), (1048576, 1, 2048)
        elif hidden_states.shape[1] == 256:
            physical = owner.down_physical
            shape, stride = (256, 256, 2048), (524288, 1, 256)
        else:
            return None
        if not (
            weight.shape == shape and weight.stride() == stride
            and weight.storage_offset() == 0
            and weight.data_ptr() == physical.data_ptr()
        ):
            return None
        return [1]

    def apply_gmm1(self, mlp_compute_input: MoEMlpComputeInput):
        layer = mlp_compute_input.layer
        assert layer is not None
        w1, _ = self.get_mlp_weights(layer)
        w1 = self._maybe_transpose(w1, mlp_compute_input.need_trans)
        hidden_states = mlp_compute_input.hidden_states
        w1_bias = layer.w13_bias if self.moe.has_bias else None
        gate_up_out = torch_npu.npu_grouped_matmul(
            x=[hidden_states],
            weight=w1 if isinstance(w1, list) else [w1],
            bias=[w1_bias.to(dtype=torch.float32)] if w1_bias is not None else None,
            split_item=2,
            group_list_type=mlp_compute_input.group_list_type,
            group_type=0,
            group_list=mlp_compute_input.group_list,
            tuning_config=self._small_group_gmm_tuning_config(
                mlp_compute_input, hidden_states, w1
            ),
        )[0]

        # MoE LoRA: only attempt injection when an adapter wraps this layer and
        # the comm method provided routing metadata in lora_context.
        self._lora_routing = None
        lora_context = mlp_compute_input.lora_context
        if lora_context is not None:  # LoRA applied
            from vllm_ascend.lora.fused_moe import (
                _recover_moe_lora_routing_all2all,
                _recover_moe_lora_routing_allgather,
                moe_lora_apply_w13,
            )

            if mlp_compute_input.expanded_row_idx is not None and mlp_compute_input.topk_ids is not None:
                # AllGather path: use npu_moe_init_routing's expanded_row_idx.
                self._lora_routing = _recover_moe_lora_routing_allgather(
                    lora_context,
                    mlp_compute_input.expanded_row_idx,
                    mlp_compute_input.topk_ids,
                )
            elif getattr(lora_context, "exchanged_lora_indices", None) is not None:
                # AlltoAll path: tokens already sorted by expert after exchange.
                self._lora_routing = _recover_moe_lora_routing_all2all(
                    lora_context,
                    group_list=mlp_compute_input.group_list,
                )
            else:
                raise AssertionError(
                    "MoE LoRA requires either expanded_row_idx+topk_ids "
                    "(AllGather) or lora_context.exchanged_lora_indices "
                    "(AlltoAll). Neither was provided."
                )

            moe_lora_apply_w13(
                lora_context,
                gate_up_out=gate_up_out,
                hidden_states=hidden_states,
                lora_routing=self._lora_routing,
            )
        return gate_up_out

    def apply_act_quant(self, mlp_compute_input: MoEMlpComputeInput, hidden_states: torch.Tensor):
        # Apply router weights between activation and down-proj, then keep the
        # activation unquantized.
        if mlp_compute_input.topk_scales is not None:
            hidden_states = hidden_states * mlp_compute_input.topk_scales
        return hidden_states, None

    def apply_gmm2(self, mlp_compute_input: MoEMlpComputeInput, hidden_states, act_out_scale):
        layer = mlp_compute_input.layer
        assert layer is not None
        _, w2 = self.get_mlp_weights(layer)
        w2 = self._maybe_transpose(w2, mlp_compute_input.need_trans)
        w2_bias = layer.w2_bias if self.moe.has_bias else None
        silu_out = hidden_states
        vector_output = None
        topk_ids = mlp_compute_input.topk_ids
        if (
            self._small_batch_gmm_enabled
            and self._bf16_expert_nz_owner is None
            and not isinstance(w2, list)
            and w2_bias is None
            and self._lora_routing is None
            and layer.ascend_expert_map is None
            and w2.shape[0] == self.moe.num_experts
            and topk_ids is not None
            and topk_ids.shape == (1, 8)
            and hidden_states.shape[0] == 8
        ):
            from vllm_ascend.ops.triton.small_batch_gmm import try_small_batch_gmm

            vector_output = try_small_batch_gmm(
                hidden_states, w2, mlp_compute_input.group_list, mlp_compute_input.group_list_type, topk_ids
            )
        if vector_output is None:
            hidden_states = torch_npu.npu_grouped_matmul(
                x=[hidden_states],
                weight=w2 if isinstance(w2, list) else [w2],
                bias=[w2_bias.to(dtype=torch.float32)] if w2_bias is not None else None,
                split_item=2,
                group_list_type=mlp_compute_input.group_list_type,
                group_type=0,
                group_list=mlp_compute_input.group_list,
                tuning_config=self._small_group_gmm_tuning_config(
                    mlp_compute_input, hidden_states, w2
                ),
            )[0]
        else:
            hidden_states = vector_output

        # LoRA w2 delta: applied to the down-proj output, with the activation
        # output as the lora_a input.
        if self._lora_routing is not None:
            from vllm_ascend.lora.fused_moe import moe_lora_apply_w2

            moe_lora_apply_w2(
                self.lora_context,
                down_out=hidden_states,
                silu_out=silu_out,
                lora_routing=self._lora_routing,
            )
            self._lora_routing = None
        return hidden_states


def _empty_like_preserving_npu_format(tensor: torch.Tensor) -> torch.Tensor:
    """Allocate an EPLB buffer with the source tensor's NPU storage format."""
    if tensor.device.type != "npu":
        return torch.empty_like(tensor)

    # ACLNN-only devices force allow_internal_format=False, so torch.empty_like
    # silently converts internal formats such as FRACTAL_NZ_C0_16 to ND. Use
    # the explicit NPU allocator to preserve the expert's storage format.
    assert tensor.storage_offset() == 0, (
        "EPLB expert buffer allocation requires an offset-0 source "
        f"tensor, but got storage_offset={tensor.storage_offset()}"
    )

    result = torch_npu.empty_with_format(
        size=tensor.size(),
        dtype=tensor.dtype,
        layout=tensor.layout,
        device=tensor.device,
        acl_format=int(torch_npu.get_npu_format(tensor)),
    )

    assert result.stride() == tensor.stride(), (
        "EPLB expert buffer allocation must preserve the source stride, "
        f"but got source={tensor.stride()} and buffer={result.stride()}"
    )
    return result


class EplbExpertTensorList(list[torch.Tensor]):
    """Per-expert tensors exposed through the upstream EPLB weight contract."""

    def __init__(
        self,
        tensors: Iterable[torch.Tensor] = (),
        nz_cast_spec: NzCastSpec | None = None,
    ) -> None:
        super().__init__(tensors)
        # The cast these tensors were built with, when it was parameterized. A
        # cast with customize_dtype/input_dtype lands on a C0 variant of
        # FRACTAL_NZ, and whatever rebuilds these weights elsewhere has to
        # reproduce it. The receive buffers inherit it through empty_like.
        self.nz_cast_spec: NzCastSpec | None = nz_cast_spec

    @property
    def is_cuda(self) -> bool:
        # NPU expert lists take the native per-row copy path rather than the
        # CUDA kernel, which requires a single contiguous weight allocation.
        return self[0].is_cuda

    @property
    def shape(self) -> torch.Size:
        return torch.Size((len(self), *self[0].shape))

    def element_size(self) -> int:
        # Upstream registers expert weights via
        # `w.view(torch.uint8) if w.element_size() == 1 else w`, so the
        # container must expose the underlying per-expert item size.
        return self[0].element_size()

    def view(self, dtype: torch.dtype) -> "EplbExpertTensorList":
        # Mirror Tensor.view for a 1-byte dtype reinterpretation while keeping
        # the per-expert container (and its aliasing semantics) intact. The
        # reinterpretation is where upstream registers the weights, so the cast
        # parameters have to survive it.
        return type(self)((tensor.view(dtype) for tensor in self), self.nz_cast_spec)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func is torch.empty_like and not kwargs:
            source = args[0]
            return cls(
                (_empty_like_preserving_npu_format(tensor) for tensor in source),
                source.nz_cast_spec,
            )
        return NotImplemented


class AscendRoutedExperts(RoutedExperts, WeightReloadValidator):  # type: ignore[no-redef]
    """Ascend-owned routed expert container.

    This keeps Ascend quant-method selection with the expert weight owner,
    matching upstream vLLM's RoutedExperts responsibility split.
    """

    def __init__(
        self,
        *args,
        n_shared_experts: int = 0,
        **kwargs,
    ):
        with expert_offload_weights(self, get_ascend_config()):
            super().__init__(*args, **kwargs)
        if self.quant_config is None:
            # Preserve the pre-refactor BF16 lifecycle: let upstream create
            # weights first, then install the Ascend execution method.
            self._replace_quant_method(AscendUnquantizedFusedMoEMethod(self.moe_config))
        self.router: FusedMoERouter | None = None
        ascend_config = get_ascend_config()
        vllm_config = get_current_vllm_config()
        self.n_shared_experts = n_shared_experts
        self.mix_placement = getattr(ascend_config, "mix_placement", False)
        self.enable_npugraph_ex_static_kernel = ascend_config.ascend_compilation_config.enable_static_kernel
        self.global_redundant_expert_num: int = 0
        self.ascend_pertoken_scale: torch.Tensor | None = None
        self.ascend_mc2_mask: torch.Tensor | None = None
        self.return_with_event = False

        runner_type = getattr(vllm_config.model_config, "runner_type", None)
        if runner_type is None:
            logger.warning_once("The runner_type is not set when initializing the model config in the prefill stage")
        else:
            if vllm_config.model_config.runner_type == "draft":
                draft_model_config = vllm_config.speculative_config.draft_model_config
                draft_model_config.draft_moe_quant_type = self.quant_type

    def validate_weight_reload(self) -> None:
        if getattr(self, "_ascend_bf16_expert_nz_owner", None) is not None:
            from vllm_ascend.ops.bf16_expert_nz import reject_bf16_expert_nz_reload

            reject_bf16_expert_nz_reload()

    def weight_loader(
        self, param: torch.nn.Parameter, loaded_weight: torch.Tensor,
        weight_name: str, shard_id: str, expert_id: int, return_success: bool = False,
    ) -> bool | None:
        # Also refuse a caller that bypasses the public reload lifecycle and
        # invokes model.load_weights directly after NZ ownership is installed.
        self.validate_weight_reload()
        return super().weight_loader(param, loaded_weight, weight_name, shard_id, expert_id, return_success)

    def get_expert_weights(self) -> Iterable[torch.Tensor | EplbExpertTensorList]:
        try:
            get_weight_views = self.quant_method.get_eplb_weight_views
        except AttributeError as exc:
            raise NotImplementedError(
                f"{self.quant_method.__class__.__name__} must implement get_eplb_weight_views() for Ascend EPLB."
            ) from exc
        weights = list(get_weight_views(self))
        if not weights:
            raise NotImplementedError(f"EPLB weight views are not defined for {self.quant_method.__class__.__name__}.")
        flattened_weights = []
        for weight in weights:
            if isinstance(weight, (list, tuple)):
                if len(weight) != self.local_num_experts:
                    raise ValueError(
                        "Every EPLB expert tensor list must contain "
                        f"local_num_experts ({self.local_num_experts}) tensors, got {len(weight)}."
                    )
                if not all(is_weak_contiguous(expert_weight) for expert_weight in weight):
                    raise ValueError("Every tensor in an Ascend EPLB expert tensor list must be weakly contiguous.")
                # A quant method that casts its experts with parameters hands
                # the cast over on the view itself; keep it rather than
                # rewrapping the tensors into a bare container.
                flattened_weights.append(
                    weight if isinstance(weight, EplbExpertTensorList) else EplbExpertTensorList(weight)
                )
                continue
            if weight.shape[0] != self.local_num_experts:
                raise ValueError(
                    "The first dimension of every EPLB weight view must equal "
                    f"local_num_experts ({self.local_num_experts}), got {tuple(weight.shape)}."
                )
            if not is_weak_contiguous(weight):
                raise ValueError("Every Ascend EPLB weight view must be weakly contiguous.")
            try:
                flattened_weights.append(weight.view(self.local_num_experts, -1))
            except RuntimeError as exc:
                raise ValueError("Every Ascend EPLB expert row must be flattenable without a copy.") from exc
        return flattened_weights

    @property
    def ascend_expert_map(self) -> torch.Tensor | None:
        """Return the global-to-local map used by Ascend MoE execution.

        Ascend does not use the AITER expert-mask variant, so the upstream
        ``expert_map`` property resolves to the registered ``_expert_map``
        buffer. Read the buffer directly so partial instances used by tests do
        not need the full ``quant_method`` graph.
        """
        return getattr(self, "_expert_map", None)

    @property
    def ep_rank(self) -> int:
        return self.moe_config.ep_rank

    def _map_global_expert_id_to_local_expert_id(self, expert_id: int) -> int:
        static_slots = getattr(self, "_static_logical_to_local_slot", None)
        if static_slots is not None:
            if expert_id < self.moe_config.num_logical_experts:
                return static_slots.get(expert_id, -1)
            redundant = self.moe_config.num_experts - self.moe_config.num_logical_experts
            return super()._map_global_expert_id_to_local_expert_id(expert_id + redundant)
        return super()._map_global_expert_id_to_local_expert_id(expert_id)

    @property
    def quant_type(self) -> QuantType:
        quant_type = QuantType.NONE
        method = getattr(self.quant_method, "quant_method", None)
        if method is not None:
            quant_type = getattr(method, "quant_type", QuantType.NONE)
        return quant_type

    def _select_experts(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        enable_force_load_balance: bool,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.router is None:
            raise RuntimeError("AscendRoutedExperts requires a router for expert selection.")
        topk_weights, topk_ids = self.router._select_experts(
            hidden_states=hidden_states,
            router_logits=router_logits,
            input_ids=input_ids,
        )
        num_shared_experts = self.n_shared_experts
        if num_shared_experts is None:
            num_shared_experts = 0
        num_logical_experts = get_moe_num_logical_experts(
            self,
            self.moe_config.num_experts,
            global_redundant_expert_num=self.global_redundant_expert_num,
            num_shared_experts=num_shared_experts,
        )

        if getattr(self, "mix_placement", False):
            batch_size = topk_ids.shape[0]
            shared_expert_ids = torch.arange(
                num_logical_experts,
                num_logical_experts + num_shared_experts,
                dtype=topk_ids.dtype,
                device=topk_ids.device,
            ).repeat(batch_size, 1)
            shared_expert_weights = torch.ones(
                topk_weights.shape[0],
                num_shared_experts,
                dtype=topk_weights.dtype,
                device=topk_weights.device,
            )
            topk_ids = torch.cat([topk_ids, shared_expert_ids], dim=1)
            topk_weights = torch.cat([topk_weights, shared_expert_weights], dim=1)
        if get_ascend_config().enable_force_eplb:
            topk_ids = get_force_eplb_topk(topk_ids, num_logical_experts)
        elif enable_force_load_balance:
            random_matrix = torch.rand(
                topk_ids.size(0),
                num_logical_experts,
                device=topk_ids.device,
            )
            topk_ids = torch.argsort(random_matrix, dim=1)[:, : topk_ids.size(1)].to(topk_ids.dtype)

        return topk_weights, topk_ids

    def forward_impl(
        self,
        *,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        joint_shared_experts=None,
        joint_shared_input: torch.Tensor | None = None,
    ):
        forward_context = get_forward_context()
        # When static kernels are enabled, the forward pass runs twice
        # (compilation + capture), causing moe_layer_index to overflow.
        if self.enable_npugraph_ex_static_kernel and forward_context.all_moe_layers:
            moe_layer_index = forward_context.moe_layer_index % (len(forward_context.all_moe_layers))
            forward_context.moe_layer_index = moe_layer_index

        # Load balancing for token distribution among experts in dummy_run.
        enable_force_load_balance = _EXTRA_CTX.in_profile_run

        lora_context = getattr(self, "_ascend_moe_lora_context", None)
        moe_comm_method = get_moe_comm_method(_EXTRA_CTX.moe_comm_type, self.moe_config)
        _EXTRA_CTX.moe_comm_method = moe_comm_method
        assert moe_comm_method is not None
        if lora_context is not None:
            sync_lora_context(self.quant_method, lora_context)

        num_source_tokens = hidden_states.shape[0]
        prepare_quant_type = self.quant_type
        if (
            prepare_quant_type in (QuantType.W8A8, QuantType.W8A8MXFP)
            and isinstance(moe_comm_method, AllGatherCommImpl)
            and self.moe_config.pcp_size > 1
            and not self.moe_config.is_sequence_parallel
            and (
                self.apply_router_weight_on_input
                # Subclasses can override expert selection and read activation values.
                or type(self.router) not in (AscendFusedTopKRouter, AscendGroupedTopKRouter)
            )
        ):
            prepare_quant_type = QuantType.NONE
        prepare_output = moe_comm_method.prepare(
            hidden_states=hidden_states,
            router_logits=router_logits,
            # The SP model wrapper already shards and gathers the MoE sequence.
            replace_allreduce=self.moe_config.is_sequence_parallel,
            quant_type=prepare_quant_type,
        )
        hidden_states = prepare_output.hidden_states
        router_logits = prepare_output.router_logits
        mc2_mask = prepare_output.mc2_mask
        padded_hidden_states_shape = prepare_output.padded_hidden_states_shape
        pertoken_scale = prepare_output.pertoken_scale
        if self.router is None:
            raise RuntimeError("AscendRoutedExperts requires a router for expert selection.")
        topk_weights, topk_ids = self._select_experts(
            hidden_states=hidden_states,
            router_logits=router_logits,
            enable_force_load_balance=enable_force_load_balance,
            input_ids=input_ids,
        )
        self.ascend_pertoken_scale = pertoken_scale
        self.ascend_mc2_mask = mc2_mask
        try:
            fused_experts_results: FusedExpertsResult = self.quant_method.apply(
                layer=self,
                x=hidden_states,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                shared_experts=joint_shared_experts,
                shared_experts_input=joint_shared_input if joint_shared_experts is not None else None,
            )
        finally:
            self.ascend_pertoken_scale = None
            self.ascend_mc2_mask = None

        eplb_state = self.router.eplb_state
        if eplb_state is not None:
            # eplb_state imports vllm_ascend.ops.fused_moe at module scope, so a
            # top-level import here would close an import cycle.
            from vllm_ascend.distributed.eplb.eplb_state import AscendEplbLayerState

            assert isinstance(eplb_state, AscendEplbLayerState)
            all_gather_mask = None
            if use_allgather_eplb():
                assert isinstance(moe_comm_method.prepare_finalize, PrepareAndFinalizeWithAllGather)
                all_gather_mask = moe_comm_method.prepare_finalize.all_gather_eplb_mask
            eplb_state.record_load(
                fused_experts_results.expert_tokens,
                fused_experts_results.group_list_type,
                topk_ids=topk_ids,
                num_source_tokens=num_source_tokens,
                is_sequence_parallel=self.moe_config.is_sequence_parallel,
                all_gather_mask=all_gather_mask,
            )

        assert _EXTRA_CTX.moe_comm_method is not None
        pending_tail = getattr(fused_experts_results, "joint_tail_payload", None)
        if pending_tail is None:
            routed_out = _EXTRA_CTX.moe_comm_method.finalize(
                hidden_states=fused_experts_results.routed_out,
                reduce_results=isinstance(_EXTRA_CTX.moe_comm_method, AllGatherCommImpl),
                padded_hidden_states_shape=padded_hidden_states_shape,
            )
        else:
            # Producer proved that this exact finalizer performs no operation.
            # Preserve final TP ownership at the runner after shared gating.
            routed_out = None

        # Clear per-forward LoRA state from long-lived singletons.
        if lora_context is not None:
            sync_lora_context(self.quant_method, None)

        if self.return_with_event:
            return routed_out, RoutedMoEMilestones(
                routed_dispatch_start=fused_experts_results.before_dispatch_evt,
                shared_activation_overlap_start=fused_experts_results.shared_activation_overlap_start_evt,
                routed_combine_start=fused_experts_results.before_combine_evt,
                joint_shared_out=getattr(fused_experts_results, "joint_shared_out", None),
                joint_tail_payload=pending_tail,
            )

        # The vLLM FusedMoE forward_impl does not return events.
        return routed_out


# Preserve the upstream fused-expert loader capability contract.
AscendRoutedExperts.weight_loader.supports_moe_loading = True
