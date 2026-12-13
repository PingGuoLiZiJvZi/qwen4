# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend TextGatedResidual integration for Qwen4Exp HyperConnections.

Keep checkpoint names and layouts inherited from upstream. The matching CANN
package provides the stock path. The A3 candidate uses private prepacked NZ
weights, and both Ascend paths produce final injection weights.
"""

import torch
import torch.nn.functional as F
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.model_executor.utils import refill_derived
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.models.qwen4_exp.amd.hyperconnection import GatedResidual

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.compilation.updatable_graph import _ACTIVE_GRAPH
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.device_communicators import peer_pending
from vllm_ascend.ops.weight_prefetch import prefetch_weight
from vllm_ascend.ops.triton.qwen4_exp.hc import (
    _grouped_gemma_rmsnorm,
    _hc_combine_final_norm,
    _hc_combine_final_norm_segmented,
    _hc_down_silu_inject,
    _hc_gate_mix,
    _hc_silu,
    combine_final,
    grouped_gemma_rmsnorm,
    hc_gate_mix,
    hc_silu,
    warm_peer_combine,
)
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ


def _in_aclgraph_capture_or_warmup() -> bool:
    """Return True during ACLGraph warmup/capture, False in plain eager steps.

    Warmup runs immediately before NPUGraph.capture_begin() execute under
    cudagraph_runtime_mode != NONE so Triton kernels JIT-compile outside stream
    capture, while eager prefill / eager MTP runs keep cudagraph_runtime_mode == NONE.
    """
    if _ACTIVE_GRAPH.get() is not None:
        return True
    if is_forward_context_available() and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE:
        return True
    npu = getattr(torch, "npu", None)
    is_capturing = getattr(npu, "is_current_stream_capturing", None)
    return bool(callable(is_capturing) and is_capturing())


_HC_DECOMPOSED_MAX_ROWS = 256
# A/B switch: decode HC projections with their ND copies instead of NZ.
_DECODE_HC_ND = False


def _hc_decomposed_scope_active() -> bool:
    # Dynamo traces the graph implementation, not the host capture lifecycle.
    # The caller already checks shape, dtype and prepared NZ weights. Keep the
    # decomposed implementation traceable without reading host ContextVars.
    if torch.compiler.is_compiling():
        return True
    return _in_aclgraph_capture_or_warmup()


def _textgr_decomposed_mix(
    normalized: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    lowrank: int,
    hc_count: int,
    use_combine: bool,
    *,
    fuse_down_activation: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run TextGR's projections and gates on an already-normalized input."""
    direct_npu = normalized.device.type == "npu" and not torch.compiler.is_compiling()
    down_output = F.linear(normalized, down)
    if normalized.shape[0] == 1:
        # Stage the gate/up weight while the activation and gate mix run.
        prefetch_weight(up, down_output)
    injection = None
    if use_combine and fuse_down_activation:
        activated, injection = _hc_down_silu_inject(down_output, lowrank, hc_count)
    else:
        silu_fn = _hc_silu if direct_npu else hc_silu
        activated = silu_fn(down_output[:, :lowrank], hc_count)
    # Only the opted-in fixed HC up cache has logical [K,N] orientation.
    # Tensor shape carries the layout through the existing opaque ABI.
    if up.shape == (256, 8192) and lowrank == 256 and normalized.shape[1] == 8192:
        gate = torch.mm(activated, up)
    else:
        gate = F.linear(activated, up)
    mix_fn = _hc_gate_mix if direct_npu else hc_gate_mix
    mixed = mix_fn(normalized, gate, hc_count)
    if use_combine and not fuse_down_activation:
        logits = down_output[:, lowrank : lowrank + hc_count]
        injection = (2.0 * torch.sigmoid(logits.float() / hc_count)).to(normalized.dtype)
    return mixed, injection


def _textgr_mix_runtime(
    hidden_states: torch.Tensor,
    gamma: torch.Tensor,
    down_nd: torch.Tensor,
    up_nd: torch.Tensor,
    down_nz: torch.Tensor,
    up_nz: torch.Tensor,
    eps: float,
    hc_count: int,
    lowrank: int,
    use_combine: bool,
    enable_small_query_nz: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select decode kernels after symbolic prefill compilation, before capture.

    Keep the BF16 rounding boundaries of the native TextGR implementation.
    The custom-op boundary prevents a large prefill tracing shape from baking
    its kernel choice into the shared dynamic graph used for decode.
    """
    if hidden_states.shape[0] == 1 or (
        enable_small_query_nz and hidden_states.ndim == 2
        and hidden_states.shape[0] in (2, 3, 4, 8) and hidden_states.shape[1] == 8192
        and hc_count == 4 and lowrank == 256 and up_nz.shape == (256, 8192)
    ):
        normalized = _grouped_gemma_rmsnorm(hidden_states, gamma, eps, hc_count)
        mixed, injection = _textgr_decomposed_mix(
            normalized, down_nz, up_nz, lowrank, hc_count, use_combine,
            fuse_down_activation=use_combine,
        )
        if injection is None:
            injection = hidden_states.new_empty((hidden_states.shape[0], 0))
        return mixed, injection
    result = torch.ops.cann_ops_transformer.text_gated_residual(
        hidden_states.unsqueeze(0), down_nd[:lowrank], up_nd,
        w_gate=down_nd[lowrank : lowrank + hc_count] if use_combine else None,
        channels=hc_count, gamma=gamma, eps=eps, need_backward=False,
    )
    return (
        result[0].squeeze(0),
        result[1].squeeze(0) if use_combine else hidden_states.new_empty((hidden_states.shape[0], 0)),
    )


def _textgr_mix_runtime_fake(
    hidden_states: torch.Tensor,
    gamma: torch.Tensor,
    down_nd: torch.Tensor,
    up_nd: torch.Tensor,
    down_nz: torch.Tensor,
    up_nz: torch.Tensor,
    eps: float,
    hc_count: int,
    lowrank: int,
    use_combine: bool,
    enable_small_query_nz: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        hidden_states.new_empty((hidden_states.shape[0], hidden_states.shape[1] // hc_count)),
        hidden_states.new_empty((hidden_states.shape[0], hc_count if use_combine else 0)),
    )


direct_register_custom_op(
    op_name="qwen4_exp_textgr_mix_runtime",
    op_func=_textgr_mix_runtime,
    fake_impl=_textgr_mix_runtime_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


def _textgr_combine_mix_runtime(
    hidden_states: torch.Tensor,
    block_output: torch.Tensor,
    previous_injection: torch.Tensor | None,
    gamma: torch.Tensor,
    down_nd: torch.Tensor,
    up_nd: torch.Tensor,
    down_nz: torch.Tensor,
    up_nz: torch.Tensor,
    eps: float,
    hc_count: int,
    lowrank: int,
    use_combine: bool,
    enable_small_query_nz: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse decode residual writeback and norm after symbolic shape dispatch."""
    if hidden_states.shape[0] == 1 or (
        enable_small_query_nz and hidden_states.ndim == 2
        and hidden_states.shape[0] in (2, 3, 4, 8) and hidden_states.shape[1] == 8192
        and hc_count == 4 and lowrank == 256 and up_nz.shape == (256, 8192)
    ):
        down_w, up_w = (down_nd, up_nd) if _DECODE_HC_ND else (down_nz, up_nz)
        peer_pair = None
        if hidden_states.shape[0] == 1:
            # Retain the existing single-row prefetch and peer-reader contract.
            prefetch_weight(down_w, block_output)
            peer_pair = peer_pending.take_pending(block_output)
        else:
            # The peer reader has no row stride. Multi-row HC consumes materialized data.
            peer_pending.materialize_pending(block_output)
        combined, normalized = _hc_combine_final_norm(
            hidden_states, block_output, previous_injection, gamma, eps, hc_count,
            peer_pair=peer_pair,
        )
        mixed, injection = _textgr_decomposed_mix(
            normalized, down_w, up_w, lowrank, hc_count, use_combine,
            fuse_down_activation=use_combine,
        )
        if injection is None:
            injection = hidden_states.new_empty((hidden_states.shape[0], 0))
    else:
        combined = combine_final(hidden_states, block_output, previous_injection, hc_count)
        mixed, injection = _textgr_mix_runtime(
            combined, gamma, down_nd, up_nd, down_nz, up_nz, eps, hc_count, lowrank, use_combine,
            enable_small_query_nz,
        )
    return combined, mixed, injection


def _textgr_combine_mix_runtime_fake(
    hidden_states: torch.Tensor,
    block_output: torch.Tensor,
    previous_injection: torch.Tensor | None,
    gamma: torch.Tensor,
    down_nd: torch.Tensor,
    up_nd: torch.Tensor,
    down_nz: torch.Tensor,
    up_nz: torch.Tensor,
    eps: float,
    hc_count: int,
    lowrank: int,
    use_combine: bool,
    enable_small_query_nz: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mixed, injection = _textgr_mix_runtime_fake(
        hidden_states, gamma, down_nd, up_nd, down_nz, up_nz, eps, hc_count, lowrank, use_combine,
        enable_small_query_nz,
    )
    return hidden_states.new_empty(hidden_states.shape), mixed, injection


direct_register_custom_op(
    op_name="qwen4_exp_textgr_combine_mix_runtime",
    op_func=_textgr_combine_mix_runtime,
    fake_impl=_textgr_combine_mix_runtime_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


def _reduce_combine_mix(
    hidden: torch.Tensor,
    partial: torch.Tensor,
    injection: torch.Tensor,
    gamma: torch.Tensor,
    down_nd: torch.Tensor,
    up_nd: torch.Tensor,
    down_nz: torch.Tensor,
    up_nz: torch.Tensor,
    eps: float,
    hc_count: int,
    lowrank: int,
    use_combine: bool,
    small_query_nz: bool,
    producer: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shard HC rows across TP2 only inside an aligned Piecewise capture."""
    from vllm.distributed import get_tp_group
    from vllm.forward_context import in_piecewise_cudagraph
    from vllm_ascend.ops.register_custom_ops import (
        _maybe_all_reduce_tensor_model_parallel_impl,
        _peer_block_all_reduce_impl,
        _routed_output_is_reduced,
    )

    tp = get_tp_group()
    rows = partial.shape[0]
    shard = rows >= 128 and rows % 2 == 0 and in_piecewise_cudagraph()
    if shard:
        half = rows // 2
        start = tp.rank_in_group * half
        local = slice(start, start + half)
        # The first residual after PLE still has all rows. Following layers
        # carry local residuals and injection weights across attention breaks.
        if hidden.shape[0] == rows:
            hidden, injection = hidden[local], injection[local]
        already_reduced = producer not in ("gdn", "qsa") and (
            _routed_output_is_reduced(producer)
            or getattr(get_forward_context().no_compile_layers[producer],
                       "_shared_gate_add_returns_reduced_output", False)
        )
        block = partial[local] if already_reduced else tp.reduce_scatter(partial, 0)
    elif producer == "gdn":
        block = _peer_block_all_reduce_impl(partial)
    elif producer == "qsa":
        block = tp.all_reduce(partial)
    else:
        block = _maybe_all_reduce_tensor_model_parallel_impl(partial, producer)
    residual, mixed, weights = _textgr_combine_mix_runtime(
        hidden, block, injection, gamma, down_nd, up_nd, down_nz, up_nz,
        eps, hc_count, lowrank, use_combine, small_query_nz,
    )
    return residual, tp.all_gather(mixed, 0) if shard else mixed, weights


def _reduce_combine_mix_fake(*args):
    # The same symbolic graph also serves FULL decode. Only the HC consumers
    # in the compiled pieces can see the local rows at capture time.
    return _textgr_combine_mix_runtime_fake(*args[:-1])


direct_register_custom_op(
    op_name="qwen4_exp_reduce_combine_mix",
    op_func=_reduce_combine_mix,
    fake_impl=_reduce_combine_mix_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


class AscendTextGatedResidual(GatedResidual):
    """Preserve the upstream checkpoint and prepare both Ascend weight layouts."""

    _textgr_gamma: torch.Tensor | None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._textgr_enabled = bool(getattr(self.config, "hc_per_branch_norm", True))
        # Derived FP32 norm affine kept as a plain attribute so level-2 sleep
        # skips redundant buffer backups while refill_derived preserves its
        # ACLGraph address across weight reloads.
        self._textgr_gamma = None
        # Fixed for this owner's load/reload/capture lifetime, never a hot flag.
        self._textgr_up_transpose_enabled = (
            getattr(get_ascend_config(), "enable_hc_up_transposed_nz", False) is True
        )
        self._textgr_small_query_nz_enabled = (
            getattr(get_ascend_config(), "enable_small_query_hc_nz", False) is True
            and self._textgr_up_transpose_enabled
        )
        # Must be set before Linear post-load processing; the vendor ABI
        # consumes ND weights, not linear-layer NZ storage.
        if self._textgr_enabled:
            down = self.input_mix_weight_down_block_inject if self.use_combine else self.input_mix_weight_down
            down.skip_weight_nz_conversion = True
            self.input_mix_weight_up.skip_weight_nz_conversion = True
        self.register_buffer("_textgr_down", None, persistent=False)
        self.register_buffer("_textgr_up", None, persistent=False)
        self.register_buffer("_textgr_gate", None, persistent=False)
        self.register_buffer("_textgr_nz_down", None, persistent=False)
        self.register_buffer("_textgr_nz_up", None, persistent=False)

    def prepare_textgr_weights(self) -> None:
        """Prepare immutable inference views after normal checkpoint loading."""
        # Retain prepared NZ storage until a successful reload can refill it.
        # Clearing here would invalidate already captured weight addresses.
        if not getattr(self, "_textgr_enabled", True):
            return

        # Keep the upstream implementation available when the optional CANN
        # extension is absent.  The operator is registered by the import below.
        try:
            from cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual import (
                text_gated_residual_op_builder,  # noqa: F401
            )

            registered_op = torch.ops.cann_ops_transformer.text_gated_residual
            del registered_op
        except (ImportError, AttributeError, OSError, RuntimeError) as exc:
            self._textgr_enabled = False
            logger.warning_once(
                "CANN TextGatedResidual is unavailable; falling back to the upstream HC implementation: %s",
                exc,
            )
            return

        gamma = self.hc_norm.weight.detach().to(dtype=torch.float32, copy=True).contiguous()
        refill_derived(self, "_textgr_gamma", gamma)
        if self.use_combine:
            merged = self.input_mix_weight_down_block_inject.weight.detach()
            self._textgr_down = merged[: self.config.hc_lowrank].contiguous()
            self._textgr_gate = merged[self.config.hc_lowrank : self.config.hc_lowrank + self.hc_count].contiguous()
        else:
            self._textgr_down = self.input_mix_weight_down.weight.detach().contiguous()
            self._textgr_gate = None
        self._textgr_up = self.input_mix_weight_up.weight.detach().contiguous()

    def _merged_textgr_down(self) -> torch.Tensor:
        if self.use_combine:
            return self.input_mix_weight_down_block_inject.weight.detach()
        return self.input_mix_weight_down.weight.detach()

    def _textgr_nz_unavailable(self, reason: str) -> bool:
        # Initial unsupported models keep the stock path. Once prepared, a
        # failed/incompatible reload must not silently run a stale graph cache.
        if self._textgr_nz_down is not None or self._textgr_nz_up is not None:
            raise RuntimeError(f"TextGR NZ reload cannot preserve its captured cache: {reason}")
        return False

    def prepare_textgr_nz_weights(self) -> bool:
        """Prepare/refill the one NZ cache pair; preserve ND checkpoint weights."""
        if not self._textgr_enabled or self._textgr_up is None:
            return self._textgr_nz_unavailable("stock TextGR or ND weights unavailable")
        down, up = self._merged_textgr_down(), self._textgr_up
        if any(
            weight.dtype != torch.bfloat16
            or weight.device.type != "npu"
            or weight.ndim != 2
            or any(dim == 0 or dim % 16 for dim in weight.shape)
            for weight in (down, up)
        ) or not get_current_hardware_profile().supports(HardwareCapability.QWEN4EXP_TEXTGR_DECOMPOSED_NZ):
            return self._textgr_nz_unavailable("unsupported dtype/device/shape or hardware")
        import torch_npu

        transpose_up = (
            getattr(self, "_textgr_up_transpose_enabled", False) is True
            and up.shape == (8192, 256)
            and self.hc_count == 4 and self.config.hc_lowrank == 256
            and torch.npu.get_device_name(up.device).startswith("Ascend910B4")
        )
        try:
            nz_down = torch_npu.npu_format_cast(down.contiguous(), ACL_FORMAT_FRACTAL_NZ)
            # Exactly one persistent up-NZ cache. The ND Parameter is untouched
            # and remains the stock prefill/checkpoint owner.
            up_source = up.t().contiguous() if transpose_up else up
            nz_up = torch_npu.npu_format_cast(up_source, ACL_FORMAT_FRACTAL_NZ)
        except RuntimeError as exc:
            logger.warning_once("TextGR NZ weight preparation failed, retaining the stock path: %s", exc)
            return self._textgr_nz_unavailable(str(exc))
        if any(torch_npu.get_npu_format(weight) != ACL_FORMAT_FRACTAL_NZ for weight in (nz_down, nz_up)):
            return self._textgr_nz_unavailable("NZ format cast did not produce NZ")
        # Compare both before either refill: the mode and model signature must
        # stay fixed while captured graphs refer to these addresses.
        for name, new in (("_textgr_nz_down", nz_down), ("_textgr_nz_up", nz_up)):
            old = getattr(self, name, None)
            if old is not None and (
                (old.shape, old.dtype, old.device) != (new.shape, new.dtype, new.device)
                or torch_npu.get_npu_format(old) != ACL_FORMAT_FRACTAL_NZ
            ):
                raise RuntimeError(f"TextGR NZ reload changed {name}'s signature; graph recapture is required")
        refill_derived(self, "_textgr_nz_down", nz_down)
        refill_derived(self, "_textgr_nz_up", nz_up)
        return True

    def _can_mix_textgr_nz(self, hidden_states: torch.Tensor) -> bool:
        return (
            self._textgr_gamma is not None
            and self._textgr_nz_down is not None
            and self._textgr_nz_up is not None
            and hidden_states.device == self._textgr_gamma.device
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim == 2
            and hidden_states.shape[1] == self.hyper_hidden_size
            and 0 < hidden_states.shape[0] <= _HC_DECOMPOSED_MAX_ROWS
            and hidden_states.stride(-1) == 1
            and _hc_decomposed_scope_active()
        )

    def mix_textgr_decomposed(
        self,
        hidden_states: torch.Tensor,
        *,
        use_nz: bool,
        normalized: torch.Tensor | None = None,
        fuse_down_activation: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Experimentally compare stock, decomposed ND, and decomposed NZ."""
        if (
            not self._textgr_enabled
            or self._textgr_gamma is None
            or hidden_states.ndim != 2
            or hidden_states.shape[1] != self.hyper_hidden_size
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.device != self._textgr_gamma.device
        ):
            return self.mix(hidden_states)
        if use_nz:
            down, up = self._textgr_nz_down, self._textgr_nz_up
            if down is None or up is None:
                return self.mix(hidden_states)
        else:
            down, up = self._merged_textgr_down(), self._textgr_up
        if normalized is None:
            norm_fn = (
                _grouped_gemma_rmsnorm
                if hidden_states.device.type == "npu" and not torch.compiler.is_compiling()
                else grouped_gemma_rmsnorm
            )
            normalized = norm_fn(hidden_states, self._textgr_gamma, self.config.rms_norm_eps, self.hc_count)
        elif (
            normalized.shape != hidden_states.shape
            or normalized.dtype != hidden_states.dtype
            or normalized.device != hidden_states.device
        ):
            raise ValueError("TextGR normalized input must match the residual shape, dtype, and device")
        mixed, injection = _textgr_decomposed_mix(
            normalized,
            down,
            up,
            self.config.hc_lowrank,
            self.hc_count,
            self.use_combine,
            fuse_down_activation=fuse_down_activation,
        )
        return hidden_states, mixed, injection

    def mix(self, hidden_states: torch.Tensor):
        if not getattr(self, "_textgr_enabled", True):
            return super().mix(hidden_states)

        if hidden_states.ndim != 2 or hidden_states.shape[-1] != self.hyper_hidden_size:
            raise ValueError("TextGatedResidual model input must be [tokens, C*H]")
        if self._textgr_gamma is None:
            raise RuntimeError("Prepare HC weights after checkpoint loading, before requests")
        if (
            self._textgr_nz_down is not None
            and self._textgr_nz_up is not None
            and hidden_states.dtype == torch.bfloat16
        ):
            mixed, injection = torch.ops.vllm.qwen4_exp_textgr_mix_runtime(
                hidden_states, self._textgr_gamma, self._merged_textgr_down(),
                self._textgr_up, self._textgr_nz_down, self._textgr_nz_up,
                self.config.rms_norm_eps, self.hc_count, self.config.hc_lowrank, self.use_combine,
                self._textgr_small_query_nz_enabled,
            )
            return hidden_states, mixed, injection if self.use_combine else None
        down = self.input_mix_weight_down_block_inject if self.use_combine else self.input_mix_weight_down
        if self.use_combine:
            merged = down.weight.detach()
            w_down = merged[: self.config.hc_lowrank]
            w_gate = merged[self.config.hc_lowrank : self.config.hc_lowrank + self.hc_count]
        else:
            w_down = down.weight.detach()
            w_gate = None
        outputs = torch.ops.cann_ops_transformer.text_gated_residual(
            hidden_states.unsqueeze(0),
            w_down,
            self.input_mix_weight_up.weight.detach(),
            w_gate=w_gate,
            channels=self.hc_count,
            gamma=self._textgr_gamma,
            eps=self.config.rms_norm_eps,
            need_backward=False,
        )
        mixed = outputs[0]
        injection = outputs[1].squeeze(0) if self.use_combine else None
        return hidden_states, mixed.squeeze(0), injection

    def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
        if not getattr(self, "_textgr_enabled", True):
            return super().combine_and_mix(hidden_states, prev_block_output, prev_injection)
        if (
            getattr(self, "_textgr_nz_down", None) is not None
            and self._textgr_nz_up is not None
            and hidden_states.dtype == torch.bfloat16
        ):
            combined, mixed, injection = torch.ops.vllm.qwen4_exp_textgr_combine_mix_runtime(
                hidden_states, prev_block_output, prev_injection, self._textgr_gamma,
                self._merged_textgr_down(), self._textgr_up, self._textgr_nz_down, self._textgr_nz_up,
                self.config.rms_norm_eps, self.hc_count, self.config.hc_lowrank, self.use_combine,
                self._textgr_small_query_nz_enabled,
            )
            return combined, mixed, injection if self.use_combine else None
        if self._can_mix_textgr_nz(hidden_states):
            combine_norm = _hc_combine_final_norm_segmented if hidden_states.shape[0] >= 80 else _hc_combine_final_norm
            combined, normalized = combine_norm(
                hidden_states,
                prev_block_output,
                prev_injection,
                self._textgr_gamma,
                self.config.rms_norm_eps,
                self.hc_count,
            )
            return self.mix_textgr_decomposed(combined, use_nz=True, normalized=normalized, fuse_down_activation=True)
        hidden_states = self.combine(hidden_states, prev_block_output, prev_injection)
        return self.mix(hidden_states)

    def combine(self, hidden_states, block_output, injection):
        if not getattr(self, "_textgr_enabled", True):
            return super().combine(hidden_states, block_output, injection)
        return combine_final(hidden_states, block_output, injection, self.hc_count)


def prepare_model_textgr_weights(model: torch.nn.Module) -> None:
    nz_bytes = 0
    nz_modules = 0
    warm_combine = None
    for module in model.modules():
        if isinstance(module, AscendTextGatedResidual):
            module.prepare_textgr_weights()
            if module.prepare_textgr_nz_weights():
                nz_modules += 1
                nz_bytes += sum(
                    weight.untyped_storage().nbytes() for weight in (module._textgr_nz_down, module._textgr_nz_up)
                )
            if warm_combine is None:
                warm_combine = module
    if warm_combine is not None and get_ascend_config().enable_peer_all_reduce:
        # Compile the fused peer-reader combine variants outside graph capture.
        warm_peer_combine(warm_combine.hyper_hidden_size, warm_combine.hc_count, warm_combine.config.rms_norm_eps)
    if nz_modules:
        logger.info("Prepared TextGR FRACTAL_NZ copies for %d modules (%d bytes)", nz_modules, nz_bytes)
