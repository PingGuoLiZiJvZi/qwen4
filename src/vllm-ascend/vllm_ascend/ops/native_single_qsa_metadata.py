# SPDX-License-Identifier: Apache-2.0
"""Exact one-row integer QSA metadata; the builder owns eligibility."""

import ctypes
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import torch
from torch._subclasses.fake_tensor import FakeTensor


class NativeSingleQsaMetadata:
    def __init__(self, path=None):
        self.path = Path(path) if path else Path(__file__).resolve().parents[1] / "libsingle_qsa_metadata.so"
        if not self.path.is_file():
            raise RuntimeError(f"Missing {self.path}; rebuild native operators before enabling single-token QSA metadata")
        self.lib = ctypes.CDLL(str(self.path))
        try:
            self.launch = self.lib.single_qsa_metadata_v2_launch
        except AttributeError as error:
            raise RuntimeError(
                f"{self.path} lacks the INT32/INT64 metadata ABI; rebuild native operators"
            ) from error
        self.launch.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_uint32] * 8
        self.launch.restype = ctypes.c_int

    @staticmethod
    def supports(m, req, pos, vis, slots, *, storage, ratio, circular, mapped, work=None):
        tensors = (
            m.query_start_loc, m.seq_lens, m.slot_mapping,
            m.block_table_tensor, req, pos, vis, slots,
        ) + (() if work is None else (work,))
        return (
            not torch.compiler.is_compiling()
            and not any(isinstance(tensor, FakeTensor) for tensor in tensors)
            and all(tensor.device.type == "npu" and tensor.device == req.device for tensor in tensors)
            and m.num_actual_tokens == 1
            and m.query_start_loc.shape == (2,)
            and m.query_start_loc.dtype == torch.int32
            and m.query_start_loc.is_contiguous()
            and m.seq_lens.shape == (1,)
            and m.seq_lens.dtype == torch.int32
            and m.seq_lens.is_contiguous()
            and m.slot_mapping.shape == (1,)
            and m.slot_mapping.dtype in (torch.int32, torch.int64)
            and m.slot_mapping.is_contiguous()
            and m.block_table_tensor.ndim == 2
            and m.block_table_tensor.shape[0] == 1
            and m.block_table_tensor.dtype == torch.int32
            and 0 < m.block_table_tensor.shape[1] < (1 << 31)
            and 0 < m.block_table_tensor.stride(1) < (1 << 31)
            and all(tensor.ndim == 1 and tensor.numel() >= 1 and tensor.stride(0) == 1
                    for tensor in (req, pos, vis, slots))
            and req.dtype == vis.dtype == torch.int32
            and pos.dtype == slots.dtype == torch.int64
            and all(tensor.data_ptr() % tensor.element_size() == 0 for tensor in tensors)
            and all(isinstance(value, int) and 0 < value < (1 << 31) for value in (storage, ratio))
            and isinstance(circular, int) and 0 <= circular < (1 << 31)
            and mapped in (0, 1)
            and (work is None or (
                circular == 0 and ratio != 1
                and work.shape == (1, 2)
                and work.dtype == torch.int32
                and work.is_contiguous()
            ))
        )

    def run(self, m, req, pos, vis, slots, *, storage, ratio, circular, mapped, work=None, checked=False):
        if not checked and not self.supports(
            m, req, pos, vis, slots,
            storage=storage, ratio=ratio, circular=circular, mapped=mapped, work=work,
        ):
            raise ValueError("Unsupported one-row QSA metadata")
        table = m.block_table_tensor
        code = self.launch(
            torch.npu.current_stream(req.device).npu_stream,
            m.query_start_loc.data_ptr(), m.seq_lens.data_ptr(),
            m.slot_mapping.data_ptr(), table.data_ptr(),
            req.data_ptr(), pos.data_ptr(), vis.data_ptr(), slots.data_ptr(),
            None if work is None else work.data_ptr(),
            storage, ratio, circular, table.shape[1], table.stride(1), mapped, int(work is not None),
            4 if m.slot_mapping.dtype == torch.int32 else 8,
        )
        if code:
            raise RuntimeError(f"single_qsa_metadata_v2_launch failed: {code}")
        returned_slots = m.slot_mapping[:1] if circular == 0 and ratio == 1 else slots[:1]
        return req[:1], pos[:1], vis[:1], returned_slots

    def warmup(self, device):
        # Register the AOT entry outside capture, without replacing builder buffers.
        common = SimpleNamespace(
            num_actual_tokens=1,
            query_start_loc=torch.tensor([0, 1], device=device, dtype=torch.int32),
            seq_lens=torch.tensor([4], device=device, dtype=torch.int32),
            slot_mapping=torch.tensor([0], device=device, dtype=torch.int32),
            block_table_tensor=torch.tensor([[1]], device=device, dtype=torch.int32),
        )
        req = torch.empty(1, device=device, dtype=torch.int32)
        pos = torch.empty(1, device=device, dtype=torch.int64)
        vis = torch.empty(1, device=device, dtype=torch.int32)
        slots = torch.empty(1, device=device, dtype=torch.int64)
        work = torch.empty((1, 2), device=device, dtype=torch.int32)
        self.run(common, req, pos, vis, slots, storage=32, ratio=4, circular=0, mapped=1, work=work)
        self._warmup_owner = (common, req, pos, vis, slots, work)

    def try_build(self, common, builder, k_work):
        circular = builder.kv_cache_spec.block_size if builder.is_circular_buffer else 0
        work = k_work if not builder.is_circular_buffer and builder.compress_ratio != 1 else None
        outputs = (
            builder.token_to_req_buffer, builder.logical_positions_buffer,
            builder.visible_blocks_buffer, builder.slot_mapping_buffer,
        )
        parameters = dict(
            storage=builder.storage_block_size, ratio=builder.compress_ratio,
            circular=circular, mapped=int(common.query_start_loc_cpu[-1]), work=work,
        )
        if not self.supports(common, *outputs, **parameters):
            return None
        return self.run(common, *outputs, **parameters, checked=True)


@lru_cache(maxsize=8)
def get_native_single_qsa_metadata(device):
    device = torch.device(device)
    if not torch.npu.get_device_name(device).startswith("Ascend910B4"):
        return None
    engine = NativeSingleQsaMetadata()
    engine.warmup(device)
    return engine
