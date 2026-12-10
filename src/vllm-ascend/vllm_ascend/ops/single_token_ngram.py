# SPDX-License-Identifier: Apache-2.0
"""Exact one-token n-gram preparation; unsupported metadata uses the owner."""
import ctypes
from pathlib import Path

import torch
import torch_npu
from vllm.logger import logger


def _plain_tensors(tensors):
    device = tensors[0].device
    return (
        device.type == "npu"
        and torch.npu.get_device_name(device).startswith("Ascend910B4")
        and all(t.device == device and t.is_contiguous()
                and torch_npu.get_npu_format(t) in (0, 2) for t in tensors)
    )


class SingleTokenNgram:
    def __init__(self, device, library_path=None):
        self.device = device
        self._context_logged = self._ids_logged = False
        path = Path(library_path) if library_path is not None else Path(__file__).resolve().parents[1] / 'libsingle_token_ngram.so'
        if not path.is_file():
            raise RuntimeError(f"Missing {path}; rebuild before enabling enable_single_token_ngram_prepare")
        self.library = ctypes.CDLL(str(path))
        self.library.single_token_ngram_context_launch.argtypes = (
            [ctypes.c_void_p] * 5 + [ctypes.c_uint32] * 4 + [ctypes.c_uint64, ctypes.c_int32]
        )
        self.library.single_token_ngram_ids_launch.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_uint32, ctypes.c_int32]
        self.library.single_token_ngram_context_launch.restype = self.library.single_token_ngram_ids_launch.restype = ctypes.c_int

    def prepare_context(self, context, mapping, lengths, history, live_requests, eos) -> bool:
        tensors = (context, mapping, lengths, history)
        if not (
            context.ndim == history.ndim == 2
            and mapping.ndim == lengths.ndim == 1
            and context.dtype == lengths.dtype == history.dtype == torch.int32
            and mapping.dtype == torch.int64
            and context.shape[1] == 2 and 1 <= context.shape[0] <= 4
            and 0 <= live_requests <= 1
            and mapping.numel() >= live_requests
            and history.shape[0] <= lengths.numel()
            and (live_requests == 0 or history.shape[0] > 0)
            and _plain_tensors(tensors)
        ):
            return False
        code = self.library.single_token_ngram_context_launch(
            torch.npu.current_stream(context.device).npu_stream,
            context.data_ptr(), mapping.data_ptr(), lengths.data_ptr(), history.data_ptr(),
            context.shape[0], live_requests, history.shape[0], history.shape[1], history.stride(0), eos,
        )
        if code:
            raise RuntimeError(f"Single-token n-gram context preparation failed: {code}")
        if not self._context_logged:
            logger.info("Using native single-token n-gram context preparation on %s", context.device)
            self._context_logged = True
        return True

    def prepare_ids(self, input_ids, starts, context, multipliers, sizes, offsets, out, eos, heads_per_ngram) -> bool:
        tensors = (input_ids, starts, context, multipliers, sizes, offsets, out)
        if not (
            heads_per_ngram == 8
            and input_ids.ndim == starts.ndim == 1
            and input_ids.numel() == 1 and 2 <= starts.numel() <= 5
            and context.ndim == 2 and context.shape[1] == 2
            and context.shape[0] >= starts.numel() - 1
            and input_ids.dtype == starts.dtype == context.dtype == torch.int32
            and all(t.dtype == torch.int64 for t in (multipliers, sizes, offsets, out))
            and multipliers.shape == (3,) and sizes.shape == offsets.shape == (16,)
            and out.shape == (1, 16) and _plain_tensors(tensors)
        ):
            return False
        code = self.library.single_token_ngram_ids_launch(
            torch.npu.current_stream(input_ids.device).npu_stream,
            input_ids.data_ptr(), starts.data_ptr(), context.data_ptr(), multipliers.data_ptr(),
            sizes.data_ptr(), offsets.data_ptr(), out.data_ptr(), starts.numel() - 1, eos,
        )
        if code:
            raise RuntimeError(f"Single-token n-gram IDs preparation failed: {code}")
        if not self._ids_logged:
            logger.info("Using native single-token n-gram IDs preparation on %s", input_ids.device)
            self._ids_logged = True
        return True


# Device ownership is explicit: no lazy DLL initialization inside capture.
_ENGINES: dict[torch.device, SingleTokenNgram] = {}

def native_ngram_enabled() -> bool:
    from vllm_ascend.ascend_config import get_ascend_config
    try:
        return get_ascend_config().enable_single_token_ngram_prepare is True
    except RuntimeError:
        return False


def initialize_single_token_ngram(device: torch.device) -> None:
    if device.index is None:
        device=torch.device("npu",torch.npu.current_device())
    if not torch.npu.get_device_name(device).startswith("Ascend910B4"):
        logger.warning_once("enable_single_token_ngram_prepare retains existing kernels outside Ascend910B4")
        return
    if device in _ENGINES:
        return
    engine=SingleTokenNgram(device)
    # Match actual owner dtypes and padded capacity before graph capture.
    context=torch.empty((4,2),device=device,dtype=torch.int32)
    mapping=torch.zeros((1,),device=device,dtype=torch.int64)
    lengths=torch.zeros((4,),device=device,dtype=torch.int32)
    history=torch.zeros((4,8),device=device,dtype=torch.int32)
    tokens=torch.zeros((1,),device=device,dtype=torch.int32)
    starts=torch.tensor([0,1,1,1,1],device=device,dtype=torch.int32)
    multipliers=torch.ones((3,),device=device,dtype=torch.int64)
    sizes=torch.ones((16,),device=device,dtype=torch.int64)
    offsets=torch.zeros((16,),device=device,dtype=torch.int64)
    out=torch.empty((1,16),device=device,dtype=torch.int64)
    if not engine.prepare_context(context,mapping,lengths,history,1,0):
        raise RuntimeError("Native n-gram startup context metadata rejected")
    if not engine.prepare_ids(tokens,starts,context,multipliers,sizes,offsets,out,0,8):
        raise RuntimeError("Native n-gram startup hash metadata rejected")
    _ENGINES[device]=engine


def maybe_native_ngram_context(context,mapping,lengths,history,live_requests,eos) -> bool:
    engine=_ENGINES.get(context.device) if native_ngram_enabled() else None
    return engine is not None and engine.prepare_context(context,mapping,lengths,history,live_requests,eos)


def maybe_native_ngram_ids(input_ids,starts,context,multipliers,sizes,offsets,out,eos,heads_per_ngram) -> bool:
    engine=_ENGINES.get(input_ids.device) if native_ngram_enabled() else None
    return engine is not None and engine.prepare_ids(input_ids,starts,context,multipliers,sizes,offsets,out,eos,heads_per_ngram)
