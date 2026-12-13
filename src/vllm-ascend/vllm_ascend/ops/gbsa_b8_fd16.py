# SPDX-License-Identifier: Apache-2.0
"""B8 q1 FD16: replace the existing persistent metadata copy, not the consumer.

Host predicates only inspect configuration, shapes and layout. Original CANN
metadata and per-step counts/lengths/cu remain device inputs; the device kernel
copies all 1024 original words on any unrecognized dynamic schedule. No binding
is registered as trusted/original-provider-owned after this transformation.
"""
from __future__ import annotations

import ctypes
import hashlib
from pathlib import Path

import torch
import torch_npu
from vllm.config.compilation import CUDAGraphMode
from vllm.utils.torch_utils import direct_register_custom_op

_ENGINES: dict[torch.device, "B8GbsaFd16"] = {}
_PROVIDER_SHA256 = "7f0a0acf7b75f13bfda427b5f0d71e6d18984df488c5ffea301182e3d2a1f1dc"
_CONSUMER_SHA256 = "fd2a5aa4e2f1817d7dc9b0819b5da21ae4a0e11a1e7c0991acbabdf741d2a102"
_CONSUMER = ("opp/built-in/op_impl/ai_core/tbe/kernel/ascend910b/ops_transformer/"
             "generic_block_sparse_attention/"
             "GenericBlockSparseAttention_cccc6712e5c103d68691cd5c5348953b.o")
_PROVIDER = "opp/built-in/op_impl/aicpu/kernel/libtransformer_aicpu_kernels.so"


def b8_configuration(vllm_config, ascend_config) -> bool:
    """Exact qualified host contract. No length values are read or narrowed."""
    if vllm_config is None:
        return False
    p = getattr(vllm_config, "parallel_config", None)
    model = getattr(vllm_config, "model_config", None)
    cache = getattr(vllm_config, "cache_config", None)
    compilation = getattr(vllm_config, "compilation_config", None)
    return bool(
        getattr(ascend_config, "enable_b8_gbsa_fd16", False) is True
        and getattr(vllm_config, "speculative_config", None) is None
        and getattr(vllm_config, "lora_config", None) is None
        and getattr(vllm_config, "kv_transfer_config", None) is None
        and model is not None and model.dtype == torch.bfloat16
        and getattr(model, "quantization", None) is None
        and cache is not None and cache.cache_dtype in ("auto", "bfloat16")
        and p is not None and p.tensor_parallel_size == 2
        and all(getattr(p, name, None) == 1 for name in (
            "prefill_context_parallel_size", "decode_context_parallel_size",
            "data_parallel_size", "pipeline_parallel_size"))
        and not getattr(p, "enable_expert_parallel", False)
        and not getattr(p, "enable_eplb", False)
        and not getattr(ascend_config, "enable_flashcomm1", False)
        and not getattr(getattr(ascend_config, "sparse_kv_offload_config", None), "enabled", False)
        and compilation is not None
        and compilation.cudagraph_mode in (
            CUDAGraphMode.FULL_DECODE_ONLY, CUDAGraphMode.FULL_AND_PIECEWISE,
        )
    )


def b8_metadata_domain(layer, main, raw, *, full_graph: bool, rows: int, requests: int,
                       max_query_len: int, max_groups: int, fixed_width: int,
                       graph_cu_q) -> bool:
    """Capture-stable physical-B8 domain; padded rows are checked on device.

    The bucket bank intentionally omits qsa_num_live_tokens from its key. Never
    specialize on that value here: zero/short live counts force an exact device
    copy of the original schedule on each replay, including 5->8 padding.
    """
    return bool(
        full_graph and rows == requests == 8
        and not layer.layer_name.startswith("mtp.")
        and (int(layer.num_heads), int(layer.num_kv_heads), int(layer.head_dim)) == (8, 1, 256)
        and int(layer.indexer.compress_ratio) == 4
        and int(layer.indexer.token_topk) == 2048 and max_groups == 512
        and not getattr(layer.indexer, "skip_topk", False)
        and layer.q_norm.weight.dtype == torch.bfloat16
        and int(main.num_actual_tokens) == 8
        and int(main.max_query_len) == max_query_len == fixed_width == 1
        and tuple(main.block_table.shape) == (8, 8195)
        and graph_cu_q is not None and tuple(graph_cu_q.shape) == (9,)
        and getattr(main, "qsa_request_plan", None) is None
        and all(getattr(side, "pcp_context", None) is None for side in (main, raw))
        and int(getattr(raw, "num_prefills", -1)) == 0
        and int(getattr(raw, "num_prefill_tokens", -1)) == 0
        and int(getattr(raw, "num_decode_tokens", -1)) == 8
        and int(getattr(raw, "max_query_len", -1)) == 1
        and tuple(raw.seq_lens.shape) == tuple(raw.token_to_req.shape)
        == tuple(raw.logical_positions.shape) == (8,)
    )


def _provider_and_consumer_qualified() -> bool:
    # Startup-only CPU reads. Unknown SDK binaries retain the original copy.
    for prefix in (Path("/usr/local/Ascend/cann"), Path("/usr/local/Ascend/ascend-toolkit/latest")):
        provider, consumer = prefix / _PROVIDER, prefix / _CONSUMER
        if provider.is_file() and consumer.is_file():
            return (hashlib.sha256(provider.read_bytes()).hexdigest() == _PROVIDER_SHA256
                    and hashlib.sha256(consumer.read_bytes()).hexdigest() == _CONSUMER_SHA256)
    return False


class B8GbsaFd16:
    def __init__(self, device: torch.device):
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("Initialize B8 GBSA FD16 before capture")
        self.device = device
        path = Path(__file__).resolve().parents[1] / "libqwen4_batch_fd_schedule.so"
        if not path.is_file():
            raise RuntimeError(f"Missing {path}; rebuild before enabling enable_b8_gbsa_fd16")
        self.library = ctypes.CDLL(str(path))
        self.launch = self.library.qwen4_batch_fd_schedule_launch
        self.launch.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_uint32]
        self.launch.restype = ctypes.c_int
        self.capture_owners: dict[tuple, tuple[torch.Tensor, ...]] = {}
        self.last_owners: tuple[torch.Tensor, ...] = ()

    def supports(self, source, destination, counts, lengths, cu) -> bool:
        tensors = (source, destination, counts, lengths, cu)
        if not (
            source.shape == destination.shape == (1024,)
            and counts.shape == (1, 8) and lengths.shape == (8,) and cu.shape == (9,)
            and source.dtype == destination.dtype == counts.dtype == lengths.dtype == torch.int32
            and cu.dtype == torch.int64
            and all(t.device == self.device and t.is_contiguous() for t in tensors)
            and all(torch_npu.get_npu_format(t) in (0, 2) for t in tensors)
            and all(t.data_ptr() % 32 == 0 for t in tensors)
        ):
            return False
        # Each is a contiguous 4096-byte view; refuse any overlap, not only x==y.
        return abs(source.data_ptr() - destination.data_ptr()) >= 4096

    def rewrite(self, source, destination, counts, lengths, cu) -> None:
        torch.ops.vllm.qwen4_b8_gbsa_fd16_copy_out(source, destination, counts, lengths, cu)

    def _launch(self, source, destination, counts, lengths, cu) -> None:
        owners = (source, destination, counts, lengths, cu)
        self.last_owners = owners
        if torch.npu.is_current_stream_capturing():
            # The original producer creates a fresh tensor during capture. Keep
            # it in addition to the stable destination retained by the bank.
            key = tuple((t.data_ptr(), tuple(t.shape), tuple(t.stride())) for t in owners)
            self.capture_owners[key] = owners
        # Same direct launch protocol as the matched original-producer fixture
        # and existing native GBSA entries; resolve the TorchNPU stream here.
        code = self.launch(
            torch.npu.current_stream(self.device).npu_stream,
            *(t.data_ptr() for t in owners), 8,
        )
        if code:
            raise RuntimeError(f"B8 GBSA FD16 metadata launch failed: {code}")


def initialize_b8_gbsa_fd16(device, vllm_config, ascend_config):
    if not b8_configuration(vllm_config, ascend_config):
        return None
    device = torch.device(device)
    if device.type != "npu":
        return None
    if device.index is None:
        device = torch.device("npu", torch.npu.current_device())
    if not torch.npu.get_device_name(device).startswith("Ascend910B4"):
        return None
    if not _provider_and_consumer_qualified():
        return None
    if device not in _ENGINES:
        _ENGINES[device] = B8GbsaFd16(device)
    return _ENGINES[device]


def _rewrite_out(source: torch.Tensor, destination: torch.Tensor, counts: torch.Tensor,
                 lengths: torch.Tensor, cu: torch.Tensor) -> None:
    engine = _ENGINES.get(source.device)
    if engine is not None and engine.supports(source, destination, counts, lengths, cu):
        engine._launch(source, destination, counts, lengths, cu)
    else:
        destination.copy_(source)


def _fake(source, destination, counts, lengths, cu):
    return None


direct_register_custom_op(
    op_name="qwen4_b8_gbsa_fd16_copy_out", op_func=_rewrite_out,
    fake_impl=_fake, mutates_args=["destination"], dispatch_key="PrivateUse1",
)
