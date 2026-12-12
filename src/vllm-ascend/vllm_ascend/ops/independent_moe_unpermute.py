# SPDX-License-Identifier: Apache-2.0
"""Opt-in exact native-ordered BF16 unpermute for independent B2/B4/B8 rows.

No GMM/shared-expert tail is changed. Inputs/outputs retain their normal Tensor
contract, and unsupported actual layouts use the original abs/cast/native call.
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


def ordinary_configuration(vllm_config) -> bool:
    if (getattr(vllm_config, 'speculative_config', None) is not None
            or getattr(vllm_config, 'lora_config', None) is not None):
        return False
    parallel = getattr(vllm_config, 'parallel_config', None)
    return bool(parallel is not None
        and getattr(parallel, 'tensor_parallel_size', None) == 2
        and not getattr(parallel, 'enable_expert_parallel', False)
        and not getattr(parallel, 'enable_eplb', False)
        and all(getattr(parallel, field, None) == 1 for field in (
            'prefill_context_parallel_size', 'decode_context_parallel_size',
            'pipeline_parallel_size', 'data_parallel_size')))


class IndependentMoeUnpermute:
    def __init__(self, device, library_path=None):
        self.device = torch.device(device)
        if self.device.type != 'npu':
            raise ValueError('Independent unpermute is qualified for Ascend910B4 NPU only')
        if self.device.index is None:
            self.device = torch.device('npu', torch.npu.current_device())
        if not torch.npu.get_device_name(self.device).startswith('Ascend910B4'):
            raise ValueError('Independent unpermute is qualified for Ascend910B4 only')
        path = Path(library_path or Path(__file__).resolve().parents[1] / 'libindependent_unpermute.so')
        self.library = ctypes.CDLL(str(path))
        self.launch = self.library.independent_unpermute_launch
        self.launch.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_uint32] * 2
        self.launch.restype = ctypes.c_int
        self.overflow = torch.zeros(8, device=self.device, dtype=torch.uint8)

    def supports(self, tokens, indices, probabilities):
        rows = probabilities.shape[0] if probabilities.ndim == 2 else 0
        return bool(rows in _ROWS and probabilities.shape == (rows, 8)
            and indices.shape == (rows * 8,) and tokens.ndim == 2 and tokens.shape[1] == 2048
            and 0 < tokens.shape[0] <= rows * 8
            and tokens.dtype == torch.bfloat16 and indices.dtype == torch.int32
            and probabilities.dtype == torch.float32
            and all(t.device == self.device and t.is_contiguous() and t.data_ptr() % 32 == 0
                    and torch_npu.get_npu_format(t) in (0, 2)
                    for t in (tokens, indices, probabilities)))

    def __call__(self, tokens, indices, probabilities):
        if not self.supports(tokens, indices, probabilities):
            raise ValueError('Unsupported independent unpermute inputs')
        output = tokens.new_empty((probabilities.shape[0], 2048))
        code = self.launch(torch.npu.current_stream(self.device).npu_stream,
            tokens.data_ptr(), indices.data_ptr(), probabilities.data_ptr(), output.data_ptr(),
            self.overflow.data_ptr(), probabilities.shape[0], tokens.shape[0])
        if code:
            raise RuntimeError(f'Independent unpermute launch failed: {code}')
        return output

    def warmup(self):
        for rows in _ROWS:
            tokens = torch.zeros((rows * 8, 2048), device=self.device, dtype=torch.bfloat16)
            indices = torch.arange(rows * 8, device=self.device, dtype=torch.int32)
            probabilities = torch.zeros((rows, 8), device=self.device, dtype=torch.float32)
            self(tokens, indices, probabilities)


def initialize_independent_moe_unpermute(device, vllm_config) -> bool:
    from vllm_ascend.ascend_config import get_ascend_config
    if (getattr(get_ascend_config(), 'enable_independent_moe_unpermute', False) is not True
            or not ordinary_configuration(vllm_config)):
        return False
    device = torch.device(device)
    if device.type != 'npu':
        return False
    if device.index is None:
        device = torch.device('npu', torch.npu.current_device())
    if not torch.npu.get_device_name(device).startswith('Ascend910B4'):
        return False
    if device not in _ENGINES:
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError('Initialize independent unpermute before graph capture')
        engine = IndependentMoeUnpermute(device)
        engine.warmup()
        _ENGINES[device] = engine
        logger.info('Independent BF16 topk8 unpermute initialized on %s (rows2/4/8)', device)
    return True


def _original(tokens, indices, probabilities):
    from vllm_ascend.device.device_op import DeviceOperator
    return DeviceOperator.npu_moe_token_unpermute(
        permuted_tokens=tokens, sorted_indices=indices, probs=probabilities.to(tokens.dtype))


def _execute(tokens: torch.Tensor, indices: torch.Tensor, probabilities: torch.Tensor) -> torch.Tensor:
    engine = _ENGINES.get(tokens.device)
    if engine is not None and engine.supports(tokens, indices, probabilities):
        return engine(tokens, indices, probabilities)
    return _original(tokens, indices, probabilities)


def _fake(tokens, indices, probabilities):
    return tokens.new_empty((probabilities.shape[0], tokens.shape[1]))


direct_register_custom_op(op_name='qwen4_independent_moe_unpermute', op_func=_execute,
                          fake_impl=_fake, mutates_args=[], dispatch_key='PrivateUse1')


def independent_moe_unpermute(tokens, indices, probabilities):
    # Pointer/format/stride guards execute inside this opaque boundary, avoiding
    # data_ptr reads on FakeTensors during Dynamo tracing and graph planning.
    return torch.ops.vllm.qwen4_independent_moe_unpermute(tokens, indices, probabilities)
