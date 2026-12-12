# SPDX-License-Identifier: Apache-2.0
"""Independent B2/B4/B8 QSA preparation using the retained native M1 body.

The QSA owner proves Q8/K1, head256, Gemma gamma+1, rotary64, NeoX
interleaved [11,11,10], equal epsilon, no MTP/PCP and valid Torch cache
indices. Positions remain live [3,B] views with positive axis/token strides.
Engines and immutable indices are created before capture, never per step.
"""
import ctypes
import math
from pathlib import Path

import torch
import torch_npu

from vllm.utils.torch_utils import direct_register_custom_op

_SUPPORTED_ROWS = (2, 4, 8)
_ENGINES = {}


class IndependentBatchMainPrepare:
    def __init__(self, device: torch.device, library_path: str | None = None):
        self.device = torch.device(device)
        self.launch = None
        self.indices = None
        self.supported_device = False
        if self.device.type != "npu":
            return
        if self.device.index is None:
            self.device = torch.device("npu", torch.npu.current_device())
        self.supported_device = torch.npu.get_device_name(self.device).startswith("Ascend910B4")
        if not self.supported_device:
            return
        path = Path(library_path) if library_path else (
            Path(__file__).resolve().parents[1] / "libqwen4_independent_batch_main_prepare.so"
        )
        if not path.is_file():
            raise RuntimeError(
                f"Missing {path}; rebuild native operators before enabling "
                "enable_small_query_native_qsa_main"
            )
        self.library = ctypes.CDLL(str(path.resolve()))
        self.launch = self.library.qwen4_independent_batch_main_prepare_launch
        self.launch.argtypes = (
            [ctypes.c_void_p] * 10
            + [ctypes.c_float, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32]
        )
        self.launch.restype = ctypes.c_int
        offsets = []
        for j in range(64):
            lane = j % 32
            axis = 1 if lane % 3 == 1 else (2 if lane % 3 == 2 and lane < 30 else 0)
            offsets.append(4 * (axis * 64 + j))
        self.indices = torch.tensor(offsets, dtype=torch.uint32, device=self.device)

    def supports(self, projection, query_weight, key_weight, cache, positions, eps) -> bool:
        tensors = (projection, query_weight, key_weight, cache, positions)
        if not self.supported_device or any(
            not isinstance(t, torch.Tensor) or t.device != self.device or t.device.type != "npu"
            for t in tensors
        ):
            return False
        if any(torch_npu.get_npu_format(t) not in (0, 2) for t in tensors):
            return False
        return bool(
            projection.ndim == 2 and projection.shape[0] in _SUPPORTED_ROWS
            and projection.shape[1] == 4608 and projection.is_contiguous()
            and projection.stride() == (4608, 1)
            and all(t.dtype == torch.bfloat16 for t in tensors[:4])
            and query_weight.shape == key_weight.shape == (256,)
            and query_weight.is_contiguous() and key_weight.is_contiguous()
            and cache.ndim == 2 and cache.shape[1] == 64
            and 0 < cache.shape[0] < 2**31 and cache.is_contiguous()
            and positions.dtype == torch.int64
            and positions.shape == (3, projection.shape[0])
            and 0 < positions.stride(0) < 2**32
            and 0 < positions.stride(1) < 2**32
            and all(t.data_ptr() % 32 == 0 for t in tensors[:4])
            and positions.data_ptr() % 8 == 0
            and math.isfinite(eps) and eps > 0
        )

    def __call__(self, projection, query_weight, key_weight, cache, positions, eps):
        if not self.supports(projection, query_weight, key_weight, cache, positions, eps):
            raise ValueError("Unsupported independent batch QSA main preparation metadata")
        rows = projection.shape[0]
        q = projection.new_empty((rows, 2048))
        k = projection.new_empty((rows, 256))
        gate = projection.new_empty((rows, 2048))
        status = self.launch(
            torch.npu.current_stream(self.device).npu_stream,
            projection.data_ptr(), query_weight.data_ptr(), key_weight.data_ptr(),
            cache.data_ptr(), positions.data_ptr(), self.indices.data_ptr(),
            q.data_ptr(), k.data_ptr(), gate.data_ptr(), eps,
            positions.stride(0), positions.stride(1), cache.shape[0], rows,
        )
        if status:
            raise RuntimeError(f"Independent batch QSA main preparation returned {status}")
        return q, k, gate


def initialize_independent_batch_main_prepare(device: torch.device) -> bool:
    """Create one worker-local library/table owner and warm it before capture."""
    device = torch.device(device)
    if device.type != "npu":
        return False
    if device.index is None:
        device = torch.device("npu", torch.npu.current_device())
    if device in _ENGINES:
        return True
    engine = IndependentBatchMainPrepare(device)
    if not engine.supported_device:
        return False
    projection = torch.zeros((2, 4608), dtype=torch.bfloat16, device=device)
    weight = torch.zeros((256,), dtype=torch.bfloat16, device=device)
    cache = torch.zeros((1, 64), dtype=torch.bfloat16, device=device)
    positions = torch.zeros((3, 2), dtype=torch.int64, device=device)
    engine(projection, weight, weight, cache, positions, 1e-6)
    _ENGINES[device] = engine
    return True


def _fallback(projection, query_weight, key_weight, cache, positions, eps):
    """Original CANN norm and MRoPE math, retaining arbitrary row count."""
    from vllm.model_executor.layers.rotary_embedding.mrope import triton_mrope

    rows = projection.shape[0]
    qg, k, _ = projection.split([4096, 256, 256], dim=-1)
    q, gate = qg.reshape(rows, 8, 512).chunk(2, dim=-1)
    q = q.reshape(rows, 2048)
    gate = gate.reshape(rows, 2048)
    q, _ = torch.ops._C_ascend.npu_gemma_rms_norm(q.reshape(rows, 8, 256), query_weight, eps)
    k, _ = torch.ops._C_ascend.npu_gemma_rms_norm(k.reshape(rows, 1, 256), key_weight, eps)
    cos, sin = cache[positions].chunk(2, dim=-1)
    q, k = triton_mrope(
        q.reshape(rows, 2048), k.reshape(rows, 256), cos.contiguous(), sin.contiguous(),
        [11, 11, 10], 256, 64, True, True,
    )
    return q, k, gate


def _prepare(
    projection: torch.Tensor, query_weight: torch.Tensor, key_weight: torch.Tensor,
    cache: torch.Tensor, positions: torch.Tensor, eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    engine = _ENGINES.get(projection.device)
    if engine is not None and engine.supports(projection, query_weight, key_weight, cache, positions, eps):
        return engine(projection, query_weight, key_weight, cache, positions, eps)
    return _fallback(projection, query_weight, key_weight, cache, positions, eps)


def _fake(projection, query_weight, key_weight, cache, positions, eps):
    rows = projection.shape[0]
    return (
        projection.new_empty((rows, 2048)),
        projection.new_empty((rows, 256)),
        projection.new_empty((rows, 2048)),
    )


direct_register_custom_op(
    op_name="qwen4_independent_batch_main_prepare",
    op_func=_prepare,
    fake_impl=_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
