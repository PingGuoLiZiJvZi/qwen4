# SPDX-License-Identifier: Apache-2.0
"""Opt-in one-token BF16 GBSA; runtime guards execute inside an opaque op.

The provider metadata, sparse IDs, visible length and page table stay dynamic.
The fixed native kernel retains the provider's metadata validation and fallback
is selected from tensor metadata only, without copying device values to CPU.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

import torch
import torch_npu
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.ascend_config import get_ascend_config

_WORKSPACE_BYTES = 127075840


def supports_native_gbsa(q, k, v, ids, count, metadata, cu, lengths, table, out, *, query_rows: int = 1) -> bool:
    tensors = (q, k, v, ids, count, metadata, cu, lengths, table, out)
    return bool(
        q.device.type == "npu"
        and all(t.device == q.device for t in tensors)
        and query_rows in (1, 3) and q.shape == out.shape == (query_rows, 8, 256)
        and q.dtype == k.dtype == v.dtype == out.dtype == torch.bfloat16
        and q.is_contiguous() and out.is_contiguous()
        and k.ndim == v.ndim == 4 and k.shape == v.shape
        and k.shape[0] > 0 and k.shape[1:] == (128, 1, 256)
        and k.stride() == v.stride() == (65536, 256, 256, 1)
        and v.data_ptr() - k.data_ptr() == 65536
        and ids.shape == (1, query_rows, 512) and count.shape == (1, query_rows)
        and metadata.shape == (1024,) and cu.shape == (2,)
        and lengths.shape == (1,) and table.shape == (1, 260)
        and ids.dtype == count.dtype == metadata.dtype == lengths.dtype == table.dtype == torch.int32
        and cu.dtype == torch.int64
        and all(t.is_contiguous() for t in (ids, count, metadata, cu, lengths, table))
        and all(t.data_ptr() % 32 == 0 for t in tensors)
        and all(torch_npu.get_npu_format(t) in (0, 2) for t in tensors)
    )


class NativeGbsa:
    def __init__(self, device: torch.device):
        path = Path(__file__).resolve().parents[1] / "libqwen4_gbsa.so"
        if not path.is_file():
            raise RuntimeError(f"Missing {path}; rebuild native GBSA before enabling enable_native_gbsa")
        self.device = device
        self.provider_library = None
        self.small_query_library = None
        self.provider_bindings: dict[int, object] = {}
        self._next_joint_key = -1
        self.library = ctypes.CDLL(str(path))
        self.library.r45_launch.argtypes = [ctypes.c_void_p] * 13
        self.library.r45_launch.restype = ctypes.c_int
        # One preallocated buffer is handed to the first actual execution stream.
        # Additional streams own separate buffers; captured graphs retain them.
        self.initial_workspace = torch.empty(_WORKSPACE_BYTES, device=device, dtype=torch.uint8)
        self.stream_workspaces: dict[int, torch.Tensor] = {}

    def initialize_provider_schedule(self) -> None:
        if self.provider_library is None:
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError("Initialize provider-owned GBSA before capture")
            path = Path(__file__).resolve().parents[1] / "libqwen4_gbsa_provider_owned.so"
            self.provider_library = ctypes.CDLL(str(path))
            self.provider_library.qwen4_gbsa_owned_provider_v1_launch.argtypes = [ctypes.c_void_p] * 13
            self.provider_library.qwen4_gbsa_owned_provider_v1_launch.restype = ctypes.c_int

    def initialize_small_query_schedule(self) -> None:
        if self.small_query_library is None:
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError("Initialize small-query GBSA before capture")
            path = Path(__file__).resolve().parents[1] / "libsmall_query_gbsa_provider_owned.so"
            self.small_query_library = ctypes.CDLL(str(path))
            self.small_query_library.small_query_gbsa_owned_launch.argtypes = [ctypes.c_void_p] * 13
            self.small_query_library.small_query_gbsa_owned_launch.restype = ctypes.c_int

    def _workspace(self, stream: int) -> torch.Tensor:
        workspace = self.stream_workspaces.get(stream)
        if workspace is None:
            if not self.stream_workspaces:
                workspace = self.initial_workspace
            else:
                workspace = torch.empty(_WORKSPACE_BYTES, device=self.device, dtype=torch.uint8)
            self.stream_workspaces[stream] = workspace
        return workspace

    def launch(self, q, k, v, ids, count, metadata, cu, lengths, table, out,
               binding_key: int = 0) -> None:
        stream = torch.npu.current_stream(self.device).npu_stream
        workspace = self._workspace(stream)
        launch = self.library.r45_launch
        binding = self.provider_bindings.get(binding_key)
        if (getattr(get_ascend_config(), "enable_provider_owned_gbsa_schedule", False) is True and self.provider_library is not None
                and binding is not None):
            from vllm_ascend.ops.gbsa_provider_owner import owns_provider_metadata_binding

            if owns_provider_metadata_binding(binding, metadata, cu, lengths, query_rows=1):
                launch = self.provider_library.qwen4_gbsa_owned_provider_v1_launch
        code = launch(
            stream, q.data_ptr(), k.data_ptr(), v.data_ptr(), ids.data_ptr(), count.data_ptr(),
            metadata.data_ptr(), cu.data_ptr(), lengths.data_ptr(), table.data_ptr(),
            out.data_ptr(), workspace.data_ptr(), None,
        )
        if code:
            raise RuntimeError(f"Native GBSA launch failed: {code}")


    def launch_small_query_if_owned(self, q, k, v, ids, count, metadata, cu, lengths, table, out,
                                    binding_key: int) -> bool:
        binding = self.provider_bindings.get(binding_key)
        if self.small_query_library is None or binding is None:
            return False
        from vllm_ascend.ops.gbsa_provider_owner import owns_provider_metadata_binding

        if not owns_provider_metadata_binding(binding, metadata, cu, lengths, query_rows=3):
            if getattr(get_ascend_config(), "enable_small_query_gbsa_metadata_templates", False) is not True:
                return False
            from vllm_ascend.ops.small_query_gbsa_metadata_templates import owns_joint_metadata_binding

            if not owns_joint_metadata_binding(binding, metadata, cu, lengths):
                return False
        stream = torch.npu.current_stream(self.device).npu_stream
        workspace = self._workspace(stream)
        code = self.small_query_library.small_query_gbsa_owned_launch(
            stream, q.data_ptr(), k.data_ptr(), v.data_ptr(), ids.data_ptr(), count.data_ptr(),
            metadata.data_ptr(), cu.data_ptr(), lengths.data_ptr(), table.data_ptr(),
            out.data_ptr(), workspace.data_ptr(), None,
        )
        if code:
            raise RuntimeError(f"Small-query native GBSA launch failed: {code}")
        return True


@lru_cache(maxsize=8)
def _engine(device: torch.device) -> NativeGbsa:
    return NativeGbsa(device)


def initialize_native_gbsa(device: torch.device) -> None:
    if torch.npu.get_device_name(device).startswith("Ascend910B4"):
        from vllm_ascend.utils import enable_custom_op

        if not enable_custom_op():
            raise RuntimeError("Native GBSA requires the existing _C_ascend provider binding")
        engine = _engine(device)
        if getattr(get_ascend_config(), "enable_provider_owned_gbsa_schedule", False) is True:
            engine.initialize_provider_schedule()
            if getattr(get_ascend_config(), "enable_small_query_native_gbsa", False) is True:
                engine.initialize_small_query_schedule()


def _native_gbsa_out(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, ids: torch.Tensor,
    count: torch.Tensor, metadata: torch.Tensor, cu: torch.Tensor,
    lengths: torch.Tensor, table: torch.Tensor, out: torch.Tensor,
    binding_key: int = 0,
) -> None:
    if (binding_key >= 0 and torch.npu.get_device_name(q.device).startswith("Ascend910B4")
            and supports_native_gbsa(q, k, v, ids, count, metadata, cu, lengths, table, out)):
        _engine(q.device).launch(q, k, v, ids, count, metadata, cu, lengths, table, out, binding_key)
        return
    config = get_ascend_config()
    if (getattr(config, "enable_small_query_native_gbsa", False) is True
            and getattr(config, "enable_provider_owned_gbsa_schedule", False) is True
            and torch.npu.get_device_name(q.device).startswith("Ascend910B4")
            and supports_native_gbsa(q, k, v, ids, count, metadata, cu, lengths, table, out, query_rows=3)
            and _engine(q.device).launch_small_query_if_owned(
                q, k, v, ids, count, metadata, cu, lengths, table, out, binding_key)):
        return
    if binding_key < 0:
        raise RuntimeError("Unknown or invalid joint M3 consumer; retire its model graphs before fallback")
    # Same QSA GBSA contract as the existing caller. No eligibility data reads.
    torch.ops._C_ascend.npu_generic_block_sparse_attention_out(
        q.contiguous(), k, v, ids, count, [1, 4], out, metadata=metadata,
        cu_seqlens_q=cu, seqused_kv=lengths, block_table=table,
        layout_q="TND", layout_kv="PA_BBND", layout_sparse_pattern=4,
        softmax_scale=q.shape[-1] ** -0.5, mask_mode=1, quant_mode=0, softmax_precision=0,
        residual_block_mode=1, is_consistent_topk=False,
    )


def _native_gbsa_out_fake(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, ids: torch.Tensor,
    count: torch.Tensor, metadata: torch.Tensor, cu: torch.Tensor,
    lengths: torch.Tensor, table: torch.Tensor, out: torch.Tensor,
    binding_key: int = 0,
) -> None:
    return None


direct_register_custom_op(
    op_name="qwen4_native_gbsa_out", op_func=_native_gbsa_out,
    mutates_args=["out"], fake_impl=_native_gbsa_out_fake, dispatch_key="PrivateUse1",
)


def register_provider_metadata_binding(binding: object) -> None:
    from vllm_ascend.ops.gbsa_provider_owner import owns_provider_metadata_binding

    if not owns_provider_metadata_binding(binding, binding.tensor):
        raise ValueError("Unowned GBSA metadata binding")
    engine = _engine(binding.tensor.device)
    if engine.provider_library is None:
        raise RuntimeError("Provider-owned GBSA library was not initialized during loading")
    if binding.query_rows == 3 and engine.small_query_library is None:
        raise RuntimeError("Small-query GBSA library was not initialized during loading")
    engine.provider_bindings[binding.registry_key] = binding


def allocate_joint_metadata_key(device: torch.device) -> int:
    engine = _engine(device)
    if engine.small_query_library is None or engine.provider_library is None:
        raise RuntimeError("Initialize existing native M3 GBSA before consumer bootstrap")
    key = engine._next_joint_key
    engine._next_joint_key -= 1
    return key


def register_joint_metadata_binding(binding: object) -> None:
    from vllm_ascend.ops.small_query_gbsa_metadata_templates import owns_joint_metadata_binding

    if not owns_joint_metadata_binding(binding, binding.tensor):
        raise ValueError("Unowned joint M3 consumer binding")
    engine = _engine(binding.tensor.device)
    if engine.small_query_library is None or engine.provider_library is None:
        raise RuntimeError("Native M3 consumer was not initialized before capture")
    if binding.registry_key in engine.provider_bindings:
        raise RuntimeError("Joint M3 registry key already has an owner")
    engine.provider_bindings[binding.registry_key] = binding


def joint_metadata_binding_is_registered(binding: object) -> bool:
    engine = _engine(binding.tensor.device)
    return bool(engine.provider_library is not None and engine.small_query_library is not None
                and engine.provider_bindings.get(binding.registry_key) is binding)


def native_gbsa_out(q, k, v, ids, count, metadata, cu, lengths, table, out,
                    *, metadata_binding: object | None = None) -> None:
    # This scalar handle survives graph capture. Validation is inside the
    # existing opaque runtime, against the retained owner and exact metadata.
    if getattr(metadata_binding, "joint_consumer", False) is True:
        from vllm_ascend.ops.small_query_gbsa_metadata_templates import JointM3ConsumerBinding

        if type(metadata_binding) is not JointM3ConsumerBinding:
            raise ValueError("Unknown joint M3 binding type")
        # These exact tensors and this key enter the main graph at dummy
        # capture; changing the producer never changes the consumer operands.
        metadata, cu, lengths = metadata_binding.tensor, metadata_binding.cu_q, metadata_binding.lengths
    key = getattr(metadata_binding, "registry_key", 0)
    torch.ops.vllm.qwen4_native_gbsa_out(q, k, v, ids, count, metadata, cu, lengths, table, out, key)
