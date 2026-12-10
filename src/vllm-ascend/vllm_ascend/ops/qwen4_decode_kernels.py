# SPDX-License-Identifier: Apache-2.0
"""Opt-in BF16 QSA decode kernels, loaded once by the model owner.

The worker-owned device cache retains the DLL and immutable gather tables for
captured graphs. Runtime guards inspect metadata only. The three opaque Torch
ops keep ctypes and real storage checks outside Dynamo tracing.
"""
from __future__ import annotations

import ctypes
from pathlib import Path

import torch
import torch_npu
from vllm.logger import logger
from vllm.utils.torch_utils import direct_register_custom_op


class Qwen4DecodeKernels:
    def __init__(self, device: torch.device):
        self.device = device
        path = Path(__file__).resolve().parents[1] / "libqwen4_decode_kernels.so"
        if not path.is_file():
            raise RuntimeError(f"Missing {path}; rebuild qwen4_decode_kernels before enabling enable_native_qsa")
        self.library = ctypes.CDLL(str(path))
        for name, signature in (
            ("pack", [ctypes.c_void_p] * 6 + [ctypes.c_uint32] * 3),
            ("scores", [ctypes.c_void_p] * 7 + [ctypes.c_uint64, ctypes.c_uint32]),
            ("norm_strided", [ctypes.c_void_p] * 7 + [ctypes.c_float] + [ctypes.c_uint32] * 4 + [ctypes.c_uint64]),
        ):
            function = getattr(self.library, f"qwen4_decode_{name}_launch")
            function.argtypes = signature
            function.restype = ctypes.c_int
        offsets = []
        for index in range(64):
            lane = index % 32
            axis = 1 if lane % 3 == 1 else 2 if lane % 3 == 2 and lane < 30 else 0
            offsets.append((axis * 64 + index) * 4)
        self.rotary_indices = {
            True: torch.tensor(offsets, device=device, dtype=torch.uint32),
            False: torch.tensor([index * 4 for index in range(64)], device=device, dtype=torch.uint32),
        }

    def _same_device_nd(self, *tensors: torch.Tensor) -> bool:
        return all(t.device == self.device and torch_npu.get_npu_format(t) in (0, 2) for t in tensors)

    @staticmethod
    def _check(code: int, name: str) -> None:
        if code:
            raise RuntimeError(f"Qwen4 decode {name} launch failed: {code}")

    def supports_pack(self, ids, positions, lengths, requests, out, ratio, topk) -> bool:
        return (
            ratio == 4 and topk == 2048
            and self._same_device_nd(ids, positions, lengths, requests, out)
            and ids.shape == (1, 512) and ids.dtype == torch.int64 and ids.is_contiguous()
            and positions.shape == requests.shape == (1,)
            and positions.dtype in (torch.int32, torch.int64)
            and requests.dtype in (torch.int32, torch.int64)
            and lengths.ndim == 1 and lengths.numel() > 0 and lengths.dtype == torch.int32
            and all(t.is_contiguous() for t in (positions, lengths, requests))
            and out.shape == (1, 515) and out.dtype == torch.int32 and out.stride(1) == 1
        )

    def pack(self, ids, positions, lengths, requests, out):
        code = self.library.qwen4_decode_pack_launch(
            torch.npu.current_stream(self.device).npu_stream,
            ids.data_ptr(), positions.data_ptr(), lengths.data_ptr(), requests.data_ptr(), out.data_ptr(),
            positions.dtype == torch.int64, requests.dtype == torch.int64, lengths.numel(),
        )
        self._check(code, "pack")
        return out

    def supports_scores(self, query, cache, weights, table, lengths, max_seq_len) -> bool:
        from vllm_ascend.ops.triton.qwen4_exp.decode_indexer import supports_single_token_indexer

        return self._same_device_nd(query, cache, weights, table, lengths) and supports_single_token_indexer(
            query, cache, weights, table, lengths, max_seq_len
        )

    def scores(self, query, cache, weights, table, lengths, groups):
        out = torch.empty(groups, device=self.device, dtype=torch.float32)
        code = self.library.qwen4_decode_scores_launch(
            torch.npu.current_stream(self.device).npu_stream, query.data_ptr(), cache.data_ptr(),
            weights.data_ptr(), table.data_ptr(), lengths.data_ptr(), out.data_ptr(), cache.stride(0), groups,
        )
        self._check(code, "scores")
        return out

    def supports_norm(self, tensor, weight, cache, positions, sections, rope_dim) -> bool:
        return (
            positions is not None and rope_dim == 64
            and self._same_device_nd(tensor, weight, cache, positions)
            and tensor.shape in ((1, 1, 128), (1, 4, 128)) and tensor.is_contiguous()
            and weight.shape == (128,) and weight.is_contiguous()
            and tensor.dtype == weight.dtype == cache.dtype == torch.bfloat16
            and cache.ndim == 2 and cache.shape[0] > 0 and cache.shape[1] == 64
            and cache.stride() == (64, 1)
            and positions.dtype in (torch.int32, torch.int64)
            and positions.ndim in (1, 2)
            and positions.stride(-1) > 0
            and (positions.ndim != 2 or positions.stride(0) > 0)
            and ((positions.shape == (3, 1) and list(sections) == [11, 11, 10])
                 or (positions.shape == (1,) and not sections))
        )

    def norm(self, tensor, weight, cache, positions, eps):
        mrope = positions.ndim == 2
        out = torch.empty_like(tensor)
        code = self.library.qwen4_decode_norm_strided_launch(
            torch.npu.current_stream(self.device).npu_stream, tensor.data_ptr(), weight.data_ptr(),
            cache.data_ptr(), positions.data_ptr(), self.rotary_indices[mrope].data_ptr(), out.data_ptr(),
            eps, cache.shape[0] - 1, tensor.shape[1], mrope, positions.dtype == torch.int64,
            positions.stride(0) if mrope else 0,
        )
        self._check(code, "norm")
        return out

    def warmup(self):
        # Register all AOT binaries before graph capture, using tiny valid inputs.
        query = torch.zeros((1, 4, 128), device=self.device, dtype=torch.bfloat16)
        cache = torch.zeros((16, 32, 1, 128), device=self.device, dtype=torch.bfloat16)
        weights = torch.ones((1, 4), device=self.device, dtype=torch.float32)
        table = torch.zeros((1, 16), device=self.device, dtype=torch.int32)
        lengths = torch.full((1,), 4, device=self.device, dtype=torch.int32)
        self.scores(query, cache, weights, table, lengths, 512)
        positions = torch.zeros((3, 1), device=self.device, dtype=torch.int64)
        gamma = torch.zeros((128,), device=self.device, dtype=torch.bfloat16)
        rotary = torch.zeros((1, 64), device=self.device, dtype=torch.bfloat16)
        self.norm(query, gamma, rotary, positions, 1e-6)
        ids = torch.zeros((1, 512), device=self.device, dtype=torch.int64)
        out = torch.empty((1, 515), device=self.device, dtype=torch.int32)
        self.pack(ids, positions[0], lengths, table[0, :1], out)


# Explicit process/device ownership: only initialize() creates engines. The
# runtime never constructs a DLL or persistent tensor during graph capture.
_ENGINES: dict[torch.device, Qwen4DecodeKernels] = {}


def initialize_qwen4_decode_kernels(device: torch.device) -> None:
    if not torch.npu.get_device_name(device).startswith("Ascend910B"):
        logger.warning_once("enable_native_qsa uses existing fallbacks on hardware other than Ascend910B")
        return
    if device not in _ENGINES:
        engine = Qwen4DecodeKernels(device)
        engine.warmup()
        _ENGINES[device] = engine
        logger.info("Native QSA decode kernels initialized on %s (pack, scores, exact norm+MRoPE)", device)


def native_qsa_enabled() -> bool:
    from vllm_ascend.ascend_config import get_ascend_config

    try:
        return get_ascend_config().enable_native_qsa is True
    except RuntimeError:
        # Standalone operator use has no model configuration and stays generic.
        return False


def _pack_out(ids: torch.Tensor, positions: torch.Tensor, lengths: torch.Tensor,
              requests: torch.Tensor, out: torch.Tensor, ratio: int, topk: int) -> None:
    engine = _ENGINES.get(ids.device)
    if engine is not None and engine.supports_pack(ids, positions, lengths, requests, out, ratio, topk):
        engine.pack(ids, positions, lengths, requests, out)
        return
    from vllm_ascend.ops.triton.qwen4_exp.qsa import _pack_qsa_group_indices_kernel

    _pack_qsa_group_indices_kernel[(ids.shape[0],)](
        ids, positions, lengths, requests, out, ids.stride(0), ids.stride(1), lengths.stride(0),
        out.stride(0), out.stride(1), ids.shape[0], lengths.shape[0],
        BLOCK_TOPK=topk // ratio, COMPRESS_RATIO=ratio, OUTPUT_WIDTH=out.shape[1], num_warps=1,
    )


def _pack_fake(ids, positions, lengths, requests, out, ratio, topk):
    return None


def _scores(query: torch.Tensor, cache: torch.Tensor, weights: torch.Tensor,
            table: torch.Tensor, lengths: torch.Tensor, max_seq_len: int) -> torch.Tensor:
    groups = max(512, 1 << (((max_seq_len + 3) // 4 - 1).bit_length()))
    engine = _ENGINES.get(query.device)
    if engine is not None and engine.supports_scores(query, cache, weights, table, lengths, max_seq_len):
        return engine.scores(query, cache, weights, table, lengths, groups)
    from vllm_ascend.ops.triton.qwen4_exp.decode_indexer import _decode_indexer_scores_kernel

    out = torch.empty(groups, device=query.device, dtype=torch.float32)
    _decode_indexer_scores_kernel[(groups // 32,)](
        query, cache, weights, table, lengths, out, cache.stride(0), cache.stride(1), groups, 32,
        num_warps=1, enable_fp_fusion=False,
    )
    return out


def _scores_fake(query, cache, weights, table, lengths, max_seq_len):
    groups = max(512, 1 << (((max_seq_len + 3) // 4 - 1).bit_length()))
    return torch.empty(groups, device=query.device, dtype=torch.float32)


def maybe_native_norm(tensor, weight, cache, positions, eps, sections, rope_dim):
    engine = _ENGINES.get(tensor.device)
    if engine is not None and engine.supports_norm(tensor, weight, cache, positions, sections, rope_dim):
        return engine.norm(tensor, weight, cache, positions, eps)
    return None


direct_register_custom_op(op_name="qwen4_decode_pack_out", op_func=_pack_out,
                          fake_impl=_pack_fake, mutates_args=["out"], dispatch_key="PrivateUse1")
direct_register_custom_op(op_name="qwen4_decode_scores", op_func=_scores,
                          fake_impl=_scores_fake, mutates_args=[], dispatch_key="PrivateUse1")
