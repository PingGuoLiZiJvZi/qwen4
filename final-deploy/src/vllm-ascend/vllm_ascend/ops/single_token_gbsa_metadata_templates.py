# SPDX-License-Identifier: Apache-2.0
"""Pinned original M1 schedules for the proven K2 saved-selection call site.

The immutable bank contains no request/selection state. Every invocation uses
this call's original GBSA-row effective length and actual count; it allocates a
new metadata result, never caches a result across generations, and never
registers a trusted original-provider binding. The native full validator stays.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
import hashlib
from pathlib import Path
import time

import torch
import torch_npu
from vllm.utils.torch_utils import direct_register_custom_op

_PROVIDER_SHA256 = "7f0a0acf7b75f13bfda427b5f0d71e6d18984df488c5ffea301182e3d2a1f1dc"
_BANK_SHA256 = "c7ca13d5bf3e7f5ce3111cd8dc11008ecd865c261d2b36519caf3d415d8e1456"
_BANK_ROWS = 2052
_METADATA_WORDS = 1024


def saved_selection_context(vllm_config) -> bool:
    """Host configuration admission; the caller additionally requires skip_topk."""
    spec = vllm_config.speculative_config
    draft = getattr(spec, "draft_model_config", None)
    parallel = vllm_config.parallel_config
    return bool(
        spec is not None and spec.num_speculative_tokens == 2
        and getattr(getattr(draft, "hf_config", None), "index_share_for_mtp_iteration", False)
        and parallel.tensor_parallel_size == 2
        and parallel.prefill_context_parallel_size == parallel.decode_context_parallel_size == 1
    )


def _pinned_provider() -> bool:
    relative = Path("opp/built-in/op_impl/aicpu/kernel/libtransformer_aicpu_kernels.so")
    for prefix in (Path("/usr/local/Ascend/cann"), Path("/usr/local/Ascend/ascend-toolkit/latest")):
        path = prefix / relative
        if path.is_file():
            return hashlib.sha256(path.read_bytes()).hexdigest() == _PROVIDER_SHA256
    return False


class SavedSelectionMetadata:
    def __init__(self, device: torch.device):
        self.device = torch.device(device)
        self.available = False
        if not torch.npu.get_device_name(device).startswith("Ascend910B4") or not _pinned_provider():
            return
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("Initialize GBSA metadata templates before capture")
        begin = time.perf_counter()
        package = Path(__file__).resolve().parents[1]
        data = (package / "single_token_gbsa_metadata_templates.bin").read_bytes()
        if len(data) != _BANK_ROWS * _METADATA_WORDS * 4 or hashlib.sha256(data).hexdigest() != _BANK_SHA256:
            raise RuntimeError("GBSA original-provider template artifact mismatch")
        cpu_bank = torch.frombuffer(bytearray(data), dtype=torch.int32).reshape(_BANK_ROWS, _METADATA_WORDS)
        self.bank = cpu_bank.to(device=device)
        self.library = ctypes.CDLL(str(package / "libsingle_token_gbsa_metadata_templates.so"))
        self.launch = self.library.single_token_gbsa_metadata_select_launch
        self.launch.argtypes = [ctypes.c_void_p] * 5
        self.launch.restype = ctypes.c_int
        self.available = True
        effective = torch.zeros(1, device=device, dtype=torch.int32)
        count = torch.zeros((1, 1), device=device, dtype=torch.int32)
        self.select(effective, count)
        self.initialization_seconds = time.perf_counter() - begin

    def select(self, effective: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
        out = torch.empty(_METADATA_WORDS, device=effective.device, dtype=torch.int32)
        code = self.launch(
            torch.npu.current_stream(self.device).npu_stream,
            effective.data_ptr(), count.data_ptr(), self.bank.data_ptr(), out.data_ptr(),
        )
        if code:
            raise RuntimeError(f"GBSA metadata template launch failed: {code}")
        return out


@lru_cache(maxsize=8)
def _engine(device: torch.device) -> SavedSelectionMetadata:
    return SavedSelectionMetadata(device)


def initialize_saved_selection_metadata(device: torch.device) -> None:
    _engine(device)


def _saved_selection_metadata(effective: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    engine = _engine(effective.device)
    if not engine.available:
        raise RuntimeError("Unpinned GBSA metadata template provider")
    return engine.select(effective, count)


def _saved_selection_metadata_fake(effective: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    return torch.empty(_METADATA_WORDS, device=effective.device, dtype=torch.int32)


direct_register_custom_op(
    op_name="single_token_gbsa_saved_selection_metadata", op_func=_saved_selection_metadata,
    mutates_args=[], fake_impl=_saved_selection_metadata_fake, dispatch_key="PrivateUse1",
)


def maybe_saved_selection_metadata(query, sparse, count, cu, effective, table):
    # Called only from the K2 skip-topk owner after original per-row preparation.
    # No mutable selection state or original-provider binding is retained.
    tensors = (query, sparse, count, cu, effective, table)
    if not (
        query.device.type == "npu" and query.shape == (1, 8, 256)
        and query.dtype == torch.bfloat16 and sparse.shape == (1, 1, 512)
        and count.shape == (1, 1) and effective.shape == (1,) and cu.shape == (2,)
        and table.shape == (1, 260) and cu.dtype == torch.int64
        and sparse.dtype == count.dtype == effective.dtype == table.dtype == torch.int32
        and all(t.device == query.device and t.is_contiguous() for t in tensors)
        and all(torch_npu.get_npu_format(t) in (0, 2) for t in tensors)
    ):
        return None
    if not _engine(query.device).available:
        return None
    return torch.ops.vllm.single_token_gbsa_saved_selection_metadata(effective, count)
