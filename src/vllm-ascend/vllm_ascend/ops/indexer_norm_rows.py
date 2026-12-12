# SPDX-License-Identifier: Apache-2.0
"""Opt-in ordinary independent-request4-head indexer norm, metadata-only guards.

The model owner initializes the DSO before graph capture. Every row reads its
own strided input/positions. All original M1 math and BF16 boundaries are kept;
this does not assert bitwise agreement with a different CANN/Triton reduction.
"""
from __future__ import annotations

import ctypes
from pathlib import Path

import torch
import torch_npu
from vllm.logger import logger
from vllm.utils.torch_utils import direct_register_custom_op

_ROWS = (2, 4, 8)
_ENGINES = {}


def ordinary_indexer_norm_rows(metadata, rows: int) -> bool:
    """Use host classification; never read device lengths or positions."""
    if rows not in _ROWS or metadata is None or len(metadata) != 2:
        return False
    return all(
        getattr(m, 'num_actual_tokens', None) == rows
        and getattr(m, 'num_prefills', None) == 0
        and getattr(m, 'num_prefill_tokens', None) == 0
        and getattr(m, 'num_decode_tokens', None) == rows
        and getattr(m, 'max_query_len', None) == 1
        and getattr(m, 'seq_lens', None) is not None
        and m.seq_lens.shape == (rows,)
        and getattr(m, 'pcp_context', None) is None
        for m in metadata
    )


def ordinary_configuration(vllm_config) -> bool:
    if getattr(vllm_config, 'speculative_config', None) is not None:
        return False
    parallel = getattr(vllm_config, 'parallel_config', None)
    return parallel is not None and all(getattr(parallel, field, None) == 1 for field in (
        'prefill_context_parallel_size', 'decode_context_parallel_size',
        'pipeline_parallel_size', 'data_parallel_size'))


class IndexerNormRows:
    def __init__(self, device, library=None):
        self.device = torch.device(device)
        if self.device.index is None:
            self.device = torch.device('npu', torch.npu.current_device())
        self.library_path = Path(library or Path(__file__).resolve().parents[1] / 'libqwen4_indexer_norm_rows.so')
        if not self.library_path.is_file():
            raise RuntimeError(f'Missing {self.library_path}; rebuild native operators before enabling small-query indexer norm')
        self.library = ctypes.CDLL(str(self.library_path))
        self.launch = self.library.qwen4_indexer_norm_rows_launch
        self.launch.argtypes = [ctypes.c_void_p]*7 + [ctypes.c_float] + [ctypes.c_uint32]*4 + [ctypes.c_uint64]*3
        self.launch.restype = ctypes.c_int
        offsets = []
        for index in range(64):
            lane = index % 32
            axis = 1 if lane % 3 == 1 else 2 if lane % 3 == 2 and lane < 30 else 0
            offsets.append((axis * 64 + index) * 4)
        self.rotary_indices = {
            True: torch.tensor(offsets, device=self.device, dtype=torch.uint32),
            False: torch.tensor([index*4 for index in range(64)], device=self.device, dtype=torch.uint32),
        }

    def supports(self, tensor, weight, cache, positions, sections, rope_dim):
        if positions is None:
            return False
        tensors = (tensor, weight, cache, positions)
        return bool(
            tensor.ndim == 3 and tensor.shape[0] in _ROWS and tensor.shape[1:] == (4,128)
            and tensor.stride(0) in (512,640) and tensor.stride(1) == 128 and tensor.stride(2) == 1
            and tensor.dtype == weight.dtype == cache.dtype == torch.bfloat16
            and weight.shape == (128,) and weight.is_contiguous()
            and cache.ndim == 2 and 0 < cache.shape[0] <= (1 << 32) and cache.shape[1] == 64
            and cache.stride() == (64,1) and rope_dim == 64
            and positions.dtype in (torch.int32,torch.int64)
            and positions.ndim in (1,2) and positions.shape[-1] == tensor.shape[0]
            and positions.stride(-1) > 0
            and ((positions.ndim == 1 and not sections)
                 or (positions.ndim == 2 and positions.shape[0] == 3 and positions.stride(0) > 0
                     and list(sections) == [11,11,10]))
            and all(t.device == self.device and torch_npu.get_npu_format(t) in (0,2) for t in tensors)
        )

    def norm(self, tensor, weight, cache, positions, eps):
        output = torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)
        mrope = positions.ndim == 2
        code = self.launch(
            torch.npu.current_stream(self.device).npu_stream,
            tensor.data_ptr(), weight.data_ptr(), cache.data_ptr(), positions.data_ptr(),
            self.rotary_indices[mrope].data_ptr(), output.data_ptr(),
            eps, cache.shape[0]-1, tensor.shape[0], mrope, positions.dtype == torch.int64,
            positions.stride(0) if mrope else 0, tensor.stride(0), positions.stride(-1))
        if code:
            raise RuntimeError(f'Independent indexer norm launch failed: {code}')
        return output

    def warmup(self):
        gamma = torch.zeros((128,), device=self.device, dtype=torch.bfloat16)
        cache = torch.zeros((1,64), device=self.device, dtype=torch.bfloat16)
        for rows in _ROWS:
            projected = torch.zeros((rows,640), device=self.device, dtype=torch.bfloat16)
            query = projected[:,:512].view(rows,4,128)
            positions = torch.zeros((3,rows), device=self.device, dtype=torch.int64)
            self.norm(query,gamma,cache,positions,1e-6)


def initialize_indexer_norm_rows(device, vllm_config):
    from vllm_ascend.ascend_config import get_ascend_config
    config = get_ascend_config()
    if getattr(config, 'enable_small_query_native_indexer_norm', False) is not True:
        return False
    if config.enable_native_qsa is not True:
        raise ValueError('enable_small_query_native_indexer_norm requires enable_native_qsa')
    if not ordinary_configuration(vllm_config):
        logger.info_once('Independent indexer norm retains existing path for speculative/parallel configuration')
        return False
    device = torch.device(device)
    if device.index is None:
        device = torch.device('npu',torch.npu.current_device())
    if not torch.npu.get_device_name(device).startswith('Ascend910B4'):
        return False
    if device not in _ENGINES:
        engine = IndexerNormRows(device)
        engine.warmup()
        _ENGINES[device] = engine
        logger.info('Independent BF16 indexer norm initialized on %s (rows2/4/8, original M1 math)',device)
    return True


def _norm_rows(
    tensor: torch.Tensor, weight: torch.Tensor, cache: torch.Tensor,
    positions: torch.Tensor, eps: float, sections: list[int], rope_dim: int,
) -> torch.Tensor:
    engine = _ENGINES.get(tensor.device)
    if engine is not None and engine.supports(tensor,weight,cache,positions,sections,rope_dim):
        return engine.norm(tensor,weight,cache,positions,eps)
    # The rejected ABI has not mutated any input/output. Use the original
    # function, whose M1-only native guard rejects these rows without recursion.
    from vllm_ascend.ops.triton.qwen4_exp.qsa_rmsnorm_mrope import triton_qsa_rmsnorm_mrope
    return triton_qsa_rmsnorm_mrope(tensor,weight,cache,eps,sections,rope_dim,positions)


def _norm_rows_fake(
    tensor: torch.Tensor, weight: torch.Tensor, cache: torch.Tensor,
    positions: torch.Tensor, eps: float, sections: list[int], rope_dim: int,
) -> torch.Tensor:
    return torch.empty(tensor.shape,dtype=tensor.dtype,device=tensor.device)


direct_register_custom_op(op_name='qwen4_indexer_norm_rows',op_func=_norm_rows,
                          fake_impl=_norm_rows_fake,mutates_args=[],dispatch_key='PrivateUse1')
