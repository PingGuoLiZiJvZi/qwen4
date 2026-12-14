# SPDX-License-Identifier: Apache-2.0
"""Opt-in fixed independent B2 GDN; the original M1 owner is unchanged."""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

import torch
import torch_npu


class NativeBatchGDNFullChain:
    supports_packed_projection_views = True

    def __init__(self, device: torch.device):
        self.device = device
        self.device_supported = torch.npu.get_device_name(device).startswith('Ascend910B4')
        path = Path(__file__).resolve().parents[1] / 'libqwen4_gdn_independent_batch_chain.so'
        if not path.is_file():
            raise RuntimeError(f'Missing opted-in independent B2 GDN library: {path}')
        self.library = ctypes.CDLL(str(path))
        self.library.qwen4_gdn_independent_batch_v1_launch.argtypes = (
            [ctypes.c_void_p] * 15 + [ctypes.c_uint64] * 3 + [ctypes.c_uint32]
        )
        self.library.qwen4_gdn_independent_batch_v1_launch.restype = ctypes.c_int
        self._scratch: dict[int, torch.Tensor] = {}

    def unsupported_reason(self, x, beta, gate, history, state, indices, conv_weight,
                           a_log, dt_bias, z, norm_weight, out, actual_seq_lengths):
        tensors = (x, beta, gate, history, state, indices, conv_weight, a_log,
                   dt_bias, z, norm_weight, out, actual_seq_lengths)
        if not self.device_supported or any(t.device != self.device for t in tensors):
            return 'device'
        if any(torch_npu.get_npu_format(t) not in (0, 2) for t in tensors):
            return 'physical format must be ND'
        if any(t.dtype != torch.bfloat16 for t in (
            x, beta, gate, history, state, conv_weight, z, norm_weight, out,
        )):
            return 'BF16 tensor dtype'
        if (actual_seq_lengths.dtype != torch.int32 or actual_seq_lengths.shape != (3,)
                or not actual_seq_lengths.is_contiguous()):
            return 'B2 INT32 actual lengths'
        if x.shape != (2, 4096) or x.stride() != (6144, 1):
            return 'packed B2 QKV rows'
        if (beta.shape != (2, 16) or gate.shape != (2, 16)
                or beta.stride() != (32, 1) or gate.stride() != (32, 1)):
            return 'packed B2 beta/gate rows'
        if conv_weight.shape != (4, 4096) or conv_weight.stride() != (4096, 1):
            return 'packed conv weight layout'
        if (history.ndim != 3 or history.shape[1:] != (3, 4096)
                or history.stride()[1:] != (4096, 1) or history.stride(0) < 12288
                or history.stride(0) % 16):
            return 'history page layout'
        if (state.ndim != 4 or state.shape[1:] != (16, 128, 128)
                or state.stride()[1:] != (16384, 128, 1)
                or state.stride(0) < 262144 or state.stride(0) % 16
                or state.shape[0] != history.shape[0]):
            return 'SSM page layout'
        if indices.dtype != torch.int32 or indices.numel() != 2 or not indices.is_contiguous():
            return 'two INT32 state indices'
        if any(t.shape != (16,) or t.dtype != torch.float32 or not t.is_contiguous()
               for t in (a_log, dt_bias)):
            return 'FP32 A_log/dt_bias'
        if norm_weight.shape != (128,) or not norm_weight.is_contiguous():
            return 'norm weight layout'
        if z.shape != (2, 16, 128) or z.stride() != (6144, 128, 1):
            return 'packed B2 Z rows'
        if out.shape != (2, 16, 128) or not out.is_contiguous():
            return 'output layout'
        if (any(t.data_ptr() % 32 for t in tensors if t is not indices and t is not actual_seq_lengths)
                or indices.data_ptr() % 4 or actual_seq_lengths.data_ptr() % 4):
            return 'unaligned base address'
        return None

    def run_into(self, x, beta, gate, history, state, indices, conv_weight, a_log,
                 dt_bias, z, norm_weight, out, actual_seq_lengths):
        reason = self.unsupported_reason(x, beta, gate, history, state, indices,
            conv_weight, a_log, dt_bias, z, norm_weight, out, actual_seq_lengths)
        if reason is not None:
            return reason
        stream = torch.npu.current_stream(self.device)
        scratch = self._scratch.get(stream.stream_id)
        if scratch is None:
            scratch = torch.empty((2, 16, 128), device=self.device, dtype=torch.bfloat16)
            self._scratch[stream.stream_id] = scratch
        # Control entry; prefetch produced no material extra benefit in paired tests.
        code = self.library.qwen4_gdn_independent_batch_v1_launch(
            stream.npu_stream, x.data_ptr(), history.data_ptr(), conv_weight.data_ptr(),
            beta.data_ptr(), gate.data_ptr(), state.data_ptr(), indices.data_ptr(),
            a_log.data_ptr(), dt_bias.data_ptr(), z.data_ptr(), norm_weight.data_ptr(),
            scratch.data_ptr(), out.data_ptr(), actual_seq_lengths.data_ptr(),
            state.stride(0), history.stride(0), state.shape[0], 0,
        )
        if code:
            raise RuntimeError(f'Independent B2 GDN launch failed: {code}')
        torch.autograd.graph.increment_version((history, state, out))
        return None


@lru_cache(maxsize=8)
def get_native_batch_gdn_full_chain(device: torch.device):
    return NativeBatchGDNFullChain(device)
