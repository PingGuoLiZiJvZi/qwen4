# SPDX-License-Identifier: Apache-2.0
"""Private target sigmoid single-token BF16 conv + recurrent + gated-norm candidate.

Use only inside the existing opaque GDN owner, with its live metadata. The
weight-loading hook constructs the handle; no library initialization is traced
or deferred to the first graph-capture launch. No per-token packing occurs.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

import torch
import torch_npu
from vllm.distributed import get_pcp_group
from vllm.logger import logger


class NativeGDNFullChain:
    def __init__(self, device: torch.device, library_path: str | None = None):
        self.device = device
        self.device_supported = torch.npu.get_device_name(device).startswith("Ascend910B4")
        path = Path(library_path) if library_path else Path(__file__).resolve().parents[1] / "libqwen4_gdn_sigmoid_packed_chain.so"
        if not path.is_file():
            raise RuntimeError(f"Missing native GDN candidate library: {path}")
        self.library = ctypes.CDLL(str(path))
        # Both libraries intentionally retain the same host ABI. Only the new
        # device entry zeroes idle outputs without the preceding prepare kernel.
        # Explicit legacy library_path remains a materialized-input control.
        self.supports_packed_projection_views = path.name == "libqwen4_gdn_sigmoid_packed_chain.so"
        self.library.qwen4_gdn_sigmoid_chain_v1_launch.argtypes = [ctypes.c_void_p] * 15 + [ctypes.c_uint64] * 3
        self.library.qwen4_gdn_sigmoid_chain_v1_launch.restype = ctypes.c_int
        self._recurrent_scratch: dict[int, torch.Tensor] = {}
        self._logged = False

    def unsupported_reason(self, x, beta, gate, history, state, indices, conv_weight, a_log, dt_bias, z, norm_weight, out, actual_seq_lengths):
        tensors = (x, beta, gate, history, state, indices, conv_weight, a_log, dt_bias, z, norm_weight, out, actual_seq_lengths)
        if not self.device_supported or any(t.device != self.device for t in tensors):
            return "device"
        if any(torch_npu.get_npu_format(t) not in (0, 2) for t in tensors):
            return "physical format must be ND"
        if any(t.dtype != torch.bfloat16 for t in (x, beta, gate, history, state, conv_weight, z, norm_weight, out)):
            return "BF16 tensor dtype"
        if actual_seq_lengths.dtype != torch.int32 or actual_seq_lengths.shape != (2,) or not actual_seq_lengths.is_contiguous():
            return "one-row INT32 device actual sequence lengths"
        if x.shape != (1, 4096) or x.stride(1) != 1:
            return "mixed QKV shape/stride"
        if beta.shape != (1, 16) or gate.shape != (1, 16) or not beta.is_contiguous() or not gate.is_contiguous():
            return "raw beta/gate shape/stride"
        if conv_weight.shape != (4, 4096) or conv_weight.stride() != (4096, 1):
            return "packed conv weight shape/stride"
        if history.ndim != 3 or history.shape[1:] != (3, 4096) or history.stride()[1:] != (4096, 1):
            return "conv history inner layout"
        if history.stride(0) < 12288 or history.stride(0) % 16:
            return "conv history page stride"
        if state.ndim != 4 or state.shape[1:] != (16, 128, 128) or state.stride()[1:] != (16384, 128, 1):
            return "SSM state inner layout"
        if state.stride(0) < 262144 or state.stride(0) % 16 or state.shape[0] != history.shape[0]:
            return "SSM/conv page stride or row count"
        if indices.dtype != torch.int32 or indices.numel() != 1:
            return "one INT32 device state index required"
        if any(t.shape != (16,) or t.dtype != torch.float32 or not t.is_contiguous() for t in (a_log, dt_bias)):
            return "FP32 A_log/dt_bias"
        if norm_weight.shape != (128,) or not norm_weight.is_contiguous():
            return "norm weight layout"
        if z.shape != (1, 16, 128) or z.stride()[1:] != (128, 1):
            return "Z shape/stride"
        if out.shape != (1, 16, 128) or not out.is_contiguous():
            return "output shape/stride"
        if any(t.data_ptr() % 32 for t in tensors if t is not indices and t is not actual_seq_lengths) or indices.data_ptr() % 4 or actual_seq_lengths.data_ptr() % 4:
            return "unaligned base address"
        return None

    def run_into(self, x, beta, gate, history, state, indices, conv_weight, a_log, dt_bias, z, norm_weight, out, actual_seq_lengths):
        reason = self.unsupported_reason(x, beta, gate, history, state, indices, conv_weight, a_log, dt_bias, z, norm_weight, out, actual_seq_lengths)
        if reason is not None:
            return reason
        stream = torch.npu.current_stream(self.device)
        scratch = self._recurrent_scratch.get(stream.stream_id)
        if scratch is None:
            # Allocator operation is graph-safe and warmup normally populates it.
            # Each stream owns its scratch; no shared mutable pointer crosses streams.
            scratch = torch.empty((1, 16, 128), device=self.device, dtype=torch.bfloat16)
            self._recurrent_scratch[stream.stream_id] = scratch
        code = self.library.qwen4_gdn_sigmoid_chain_v1_launch(
            stream.npu_stream, x.data_ptr(), history.data_ptr(), conv_weight.data_ptr(), beta.data_ptr(), gate.data_ptr(),
            state.data_ptr(), indices.data_ptr(), a_log.data_ptr(), dt_bias.data_ptr(), z.data_ptr(), norm_weight.data_ptr(),
            scratch.data_ptr(), out.data_ptr(), actual_seq_lengths.data_ptr(), state.stride(0), history.stride(0), state.shape[0],
        )
        if code:
            raise RuntimeError(f"Native GDN full-chain launch failed: {code}")
        torch.autograd.graph.increment_version((history, state, out))
        if not self._logged:
            logger.info("Native BF16 GDN conv/recurrent/sigmoid-norm candidate active on %s (history/state strides %s/%s)",
                        self.device, history.stride(), state.stride())
            self._logged = True
        return None


@lru_cache(maxsize=16)
def get_native_gdn_full_chain(device: torch.device, library_path: str | None = None):
    return NativeGDNFullChain(device, library_path)


def initialize_native_gdn_full_chain(layer, conv_weight, *, enabled: bool, library_path: str | None = None, batch2_enabled: bool = False):
    """Weight-loading hook; no cache tensors or fake-tensor decisions here."""
    layer._native_gdn_full_chain = None
    layer._native_gdn_batch2_chain = None
    if enabled is not True:
        return
    if (layer.head_k_dim, layer.head_v_dim, layer.num_k_heads // layer.tp_size, layer.num_v_heads // layer.tp_size) != (128, 128, 8, 16):
        return
    if conv_weight.device.type != "npu" or conv_weight.dtype != torch.bfloat16:
        return
    layer._native_gdn_full_chain = get_native_gdn_full_chain(conv_weight.device, library_path)
    if batch2_enabled is True and library_path is None:
        from .native_batch_gdn_full_chain import get_native_batch_gdn_full_chain

        layer._native_gdn_batch2_chain = get_native_batch_gdn_full_chain(conv_weight.device)
    logger.info_once(
        "Native single-token BF16 GDN sigmoid full-chain handle prepared (output activation=%s, norm dtype=%s, eps=%s); live cache layout guarded at dispatch",
        layer.norm.activation, layer.norm.weight.dtype, layer.norm.eps,
    )


def try_native_gdn_full_chain(layer, metadata, mixed_qkv, b, a, z, core_attn_out, conv_weight, recurrent_dt_bias,
                              *, fuse_recurrent: bool, norm_scatter_out=None):
    """Called after existing KV-load wait, before conv mutates state.

    The existing opaque op contains this runtime dispatch; Dynamo's fake body
    is unchanged. False means fall through the original complete path.
    """
    rows = metadata.num_actual_tokens
    engine = (getattr(layer, "_native_gdn_full_chain", None) if rows == 1
              else getattr(layer, "_native_gdn_batch2_chain", None) if rows == 2 else None)
    if engine is None:
        return False
    if (metadata.num_prefills, metadata.num_decodes, metadata.num_decode_tokens,
            metadata.num_spec_decodes) != (0, rows, rows, 0):
        return False
    if not fuse_recurrent or z is None or norm_scatter_out is not None or getattr(metadata, "checkpoint", None) is not None:
        return False
    # Checkpoint capability is not a request: metadata.checkpoint above is the
    # real owner contract; internal checkpoint/export flags only alter prefill.
    if get_pcp_group().world_size != 1 or getattr(layer.out_proj, "pcp_group", None) is not None or layer.prefix.startswith("mtp."):
        return False
    if layer.conv1d.bias is not None or not layer.activation or getattr(layer, "beta_scale", 1.0) != 1.0:
        return False
    norm = layer.norm
    if norm.bias is not None or norm.group_size is not None or norm.eps != 1e-6 or not norm.norm_before_gate:
        return False
    if norm.activation != "sigmoid":
        return False
    indices = metadata.non_spec_state_indices_tensor
    conv_indices = metadata.non_spec_decode_metadata.causal_conv1d.cache_indices
    if indices is None or conv_indices is None or indices.numel() != rows or conv_indices.numel() < rows:
        return False
    # Builder aliases both first slots for the non-spec single-request path;
    # this proves identity without a device read or per-token copy.
    if indices.data_ptr() != conv_indices.data_ptr():
        return False
    history, state = layer.kv_cache[:2]
    reason = engine.run_into(mixed_qkv, b, a, history, state, indices, conv_weight, layer.A_log,
                             recurrent_dt_bias, z, norm.weight, core_attn_out,
                             metadata.non_spec_decode_metadata.actual_seq_lengths)
    if reason is not None:
        logger.warning_once("Native single-token GDN candidate fell back for decode: %s", reason)
        return False
    return True
