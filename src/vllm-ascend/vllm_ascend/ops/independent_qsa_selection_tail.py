# SPDX-License-Identifier: Apache-2.0
"""Opt-in independent q1 B2/B4/B8 integer pack and request-layout GBSA rows.

Each returned sparse/count pair belongs only to this selection invocation.
LI scores/TopK, KV stores and the M1/M3 guards remain unchanged. The worker
initializes DSO/labels/overflow before capture; lengths and requests stay live.
"""
from __future__ import annotations
import ctypes
from pathlib import Path

from vllm.logger import logger
from vllm.utils.torch_utils import direct_register_custom_op
import torch
import torch_npu

ROWS = (2, 4, 8)
_ENGINES = {}
MAX_SEQUENCE = 1 << 20


def ordinary_metadata(metadata, rows):
    bound = getattr(metadata, 'max_seq_len', None)
    return bool(
        rows in ROWS and metadata is not None and type(bound) is int
        and getattr(metadata, 'num_actual_tokens', None) == rows
        and getattr(metadata, 'num_prefills', None) == 0
        and getattr(metadata, 'num_prefill_tokens', None) == 0
        and getattr(metadata, 'num_decode_tokens', None) == rows
        and getattr(metadata, 'max_query_len', None) == 1
        and getattr(metadata, 'pcp_context', None) is None
        and getattr(metadata, 'seq_lens', None) is not None
        and metadata.seq_lens.shape == (rows,)
        and getattr(metadata, 'query_start_loc', None) is not None
        and metadata.query_start_loc.shape == (rows + 1,)
        and 0 < bound <= MAX_SEQUENCE
    )


class IndependentQsaSelectionTail:
    def __init__(self, device, library=None):
        self.device = torch.device(device)
        if self.device.type != 'npu':
            raise ValueError('Independent QSA tail is an NPU-only isolated candidate')
        if self.device.index is None:
            self.device = torch.device('npu', torch.npu.current_device())
        if not torch.npu.get_device_name(self.device).startswith('Ascend910B4'):
            raise ValueError('Independent QSA tail is qualified for Ascend910B4 only')
        self.library_path = Path(library or Path(__file__).resolve().parents[1] / 'libqsa_independent_selection_tail.so')
        self.library = ctypes.CDLL(str(self.library_path.resolve()))
        self.launch = self.library.qsa_independent_selection_tail_launch
        self.launch.argtypes = [ctypes.c_void_p]*10 + [ctypes.c_uint32]*8
        self.launch.restype = ctypes.c_int
        self.indices = torch.arange(512, device=self.device, dtype=torch.int32).to(torch.uint32)
        self.overflow = torch.zeros((2,), device=self.device, dtype=torch.int32)

    def supports(self, groups, positions, lengths, requests, out, max_seq_len):
        tensors = (groups, positions, lengths, requests, out)
        return bool(
            groups.ndim == 2 and groups.shape[0] in ROWS and groups.shape[1] == 512
            and groups.dtype == lengths.dtype == out.dtype == torch.int32
            and groups.stride() == (512, 1) and groups.data_ptr() % 32 == 0
            and positions.shape == requests.shape == (groups.shape[0],)
            and lengths.shape == (groups.shape[0],)
            and positions.dtype in (torch.int32, torch.int64)
            and requests.dtype in (torch.int32, torch.int64)
            and out.shape == (groups.shape[0], 2051) and out.stride() == (2051, 1)
            and all(t.device == self.device and t.is_contiguous() for t in tensors)
            and all(torch_npu.get_npu_format(t) in (0, 2) for t in tensors)
            and 0 < max_seq_len <= MAX_SEQUENCE
        )

    def finish(self, groups, positions, lengths, requests, out, max_seq_len,
               *, sparse_out=None, count_out=None):
        if not self.supports(groups, positions, lengths, requests, out, max_seq_len):
            raise ValueError('Unsupported independent QSA tail metadata: retain original pack/rows')
        rows = groups.shape[0]
        sparse = sparse_out if sparse_out is not None else torch.empty((1, rows, 512), device=self.device, dtype=torch.int32)
        count = count_out if count_out is not None else torch.empty((1, rows), device=self.device, dtype=torch.int32)
        if (sparse.shape != (1, rows, 512) or count.shape != (1, rows)
                or any(t.device != self.device or t.dtype != torch.int32 or not t.is_contiguous() for t in (sparse, count))):
            raise ValueError('Invalid fixture destination')
        code = self.launch(torch.npu.current_stream(self.device).npu_stream,
            groups.data_ptr(), self.indices.data_ptr(), positions.data_ptr(), lengths.data_ptr(), requests.data_ptr(),
            out.data_ptr(), sparse.data_ptr(), count.data_ptr(), self.overflow.data_ptr(),
            rows, groups.element_size(), positions.element_size(), lengths.element_size(), requests.element_size(),
            groups.stride(0), out.stride(0), lengths.shape[0])
        if code:
            raise RuntimeError(f'Independent QSA tail launch failed: {code}')
        return sparse, count

    def warmup(self):
        for rows in ROWS:
            groups = torch.zeros((rows,512), device=self.device, dtype=torch.int32)
            positions = torch.full((rows,), -1, device=self.device, dtype=torch.int64)
            lengths = torch.zeros((rows,), device=self.device, dtype=torch.int32)
            requests = torch.arange(rows, device=self.device, dtype=torch.int32)
            out = torch.empty((rows,2051), device=self.device, dtype=torch.int32)
            self.finish(groups, positions, lengths, requests, out, MAX_SEQUENCE)


def ordinary_configuration(vllm_config) -> bool:
    if getattr(vllm_config, 'speculative_config', None) is not None:
        return False
    parallel = getattr(vllm_config, 'parallel_config', None)
    return parallel is not None and all(getattr(parallel, field, None) == 1 for field in (
        'prefill_context_parallel_size', 'decode_context_parallel_size',
        'pipeline_parallel_size', 'data_parallel_size'))


def initialize_independent_qsa_selection_tail(device, vllm_config) -> bool:
    from vllm_ascend.ascend_config import get_ascend_config
    if getattr(get_ascend_config(), 'enable_independent_qsa_selection_tail', False) is not True:
        return False
    if not ordinary_configuration(vllm_config):
        logger.info_once('Independent QSA tail retains the original speculative/parallel route')
        return False
    device = torch.device(device)
    if device.type != 'npu':
        return False
    if device.index is None:
        device = torch.device('npu', torch.npu.current_device())
    if not torch.npu.get_device_name(device).startswith('Ascend910B4'):
        return False
    if device not in _ENGINES:
        engine = IndependentQsaSelectionTail(device)
        engine.warmup()
        _ENGINES[device] = engine
        logger.info('Independent QSA integer tail initialized on %s (q1 rows2/4/8)', device)
    return True


def _fallback(groups, positions, lengths, requests, out, max_seq_len, table, cu_q):
    from vllm_ascend.ops.triton.qwen4_exp.qsa import pack_qsa_group_indices_npu
    from vllm_ascend.ops.triton.qwen4_exp.gbsa_input_preparation import prepare_qsa_gbsa_inputs
    group_count = groups.shape[1]
    out.fill_(-1)
    pack_qsa_group_indices_npu(groups, positions, lengths, requests, 4,
                               group_count * 4, out[:, :group_count + 3])
    sparse, count, _, _, _ = prepare_qsa_gbsa_inputs(
        out[:, :group_count + 3], positions, lengths, requests, table, 1, cu_q)
    return sparse, count


def _finish(
    groups: torch.Tensor, positions: torch.Tensor, lengths: torch.Tensor,
    requests: torch.Tensor, out: torch.Tensor, max_seq_len: int,
    table: torch.Tensor, cu_q: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    engine = _ENGINES.get(groups.device)
    if engine is not None and engine.supports(groups, positions, lengths, requests, out, max_seq_len):
        return engine.finish(groups, positions, lengths, requests, out, max_seq_len)
    return _fallback(groups, positions, lengths, requests, out, max_seq_len, table, cu_q)


def _fake(groups, positions, lengths, requests, out, max_seq_len, table, cu_q):
    return (groups.new_empty((1, groups.shape[0], groups.shape[1]), dtype=torch.int32),
            groups.new_empty((1, groups.shape[0]), dtype=torch.int32))


direct_register_custom_op(op_name='qwen4_independent_qsa_tail_out', op_func=_finish,
                          fake_impl=_fake, mutates_args=['out'], dispatch_key='PrivateUse1')


def maybe_independent_qsa_selection_tail(
    query, groups, positions, lengths, requests, max_seq_len, out, metadata, cu_q,
):
    from vllm_ascend.ascend_config import get_ascend_config
    if (getattr(get_ascend_config(), 'enable_independent_qsa_selection_tail', False) is not True
            or query.ndim != 3 or query.shape[0] not in ROWS
            or query.shape[1:] != (4, 128) or query.dtype != torch.bfloat16
            or type(max_seq_len) is not int or not 0 < max_seq_len <= MAX_SEQUENCE
            or not ordinary_metadata(metadata, query.shape[0]) or out is None):
        return None
    engine = _ENGINES.get(query.device)
    if engine is None or not engine.supports(groups, positions, lengths, requests, out, max_seq_len):
        return None
    table = getattr(metadata, 'block_table', None)
    if not isinstance(table, torch.Tensor):
        return None
    table = table[:lengths.shape[0]]
    if (table.ndim != 2 or table.shape[0] != query.shape[0] or table.shape[1] <= 0
            or table.dtype != torch.int32 or not table.is_contiguous()
            or cu_q is None or cu_q.shape != (query.shape[0] + 1,)
            # LI uses the step builder's INT32 boundaries. The main GBSA
            # metadata owns a separate INT64 cu_q; this tail consumes neither
            # buffer numerically and its original fallback supports both.
            or cu_q.dtype not in (torch.int32, torch.int64) or not cu_q.is_contiguous()
            or any(t.device != query.device for t in (table, cu_q))):
        return None
    return torch.ops.vllm.qwen4_independent_qsa_tail_out(
        groups, positions, lengths, requests, out, max_seq_len, table, cu_q)
