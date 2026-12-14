# SPDX-License-Identifier: Apache-2.0
"""Pinned original M3 schedules and a fixed joint-producer consumer.

Both controlled producers overwrite one pre-capture consumer. Canonical
provider provenance is kept separate. Every length and schedule stays dynamic.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path
from contextlib import contextmanager

import torch
import torch_npu

_PROVIDER_SHA256 = "7f0a0acf7b75f13bfda427b5f0d71e6d18984df488c5ffea301182e3d2a1f1dc"
_BANK_SHA256 = "2a682c5ce4660c444b05b78bee5411dd61d9afedd0bdb41453eca089cc90a7b4"


def completed_m3_prefix(batch) -> bool:
    """Called after the original exact target K2/builder admission."""
    prefix = getattr(batch, "prefill_len_np", None)
    computed = getattr(batch, "num_computed_prefill_tokens_np", None)
    # Only CPU integer arrays from InputBatch can establish this lower bound.
    if (isinstance(prefix, torch.Tensor) or isinstance(computed, torch.Tensor)
            or prefix is None or computed is None
            or getattr(getattr(prefix, "dtype", None), "kind", None) not in ("i", "u")
            or getattr(getattr(computed, "dtype", None), "kind", None) not in ("i", "u")
            or getattr(prefix, "shape", None) != (1,) or getattr(computed, "shape", None) != (1,)):
        return False
    return bool(
        not batch.is_dummy and not batch.has_prefill and batch.decode_graph_eligible
        and batch.num_reqs == batch.num_reqs_after_padding == 1
        and batch.num_tokens == batch.num_tokens_after_padding == 3
        and batch.num_draft_tokens == 2 and batch.pcp is None
        and batch.dcp_local_seq_lens is None
        and int(prefix[0]) >= 2050 and int(computed[0]) >= int(prefix[0])
    )


def _signature(tensor) -> tuple:
    return (tensor.untyped_storage().data_ptr(), tensor.storage_offset(), tuple(tensor.shape),
            tuple(tensor.stride()), tensor.dtype, tensor.device)


def _metadata_contract(metadata, cu, lengths) -> bool:
    return bool(
        metadata.shape == (1024,) and metadata.dtype == torch.int32
        and cu.shape == (2,) and cu.dtype == torch.int64
        and lengths.shape == (1,) and lengths.dtype == torch.int32
        and metadata.device.type == "npu"
        and all(t.device == metadata.device and t.is_contiguous() for t in (metadata, cu, lengths))
    )


class SmallQueryMetadataTemplates:
    def __init__(self, device: torch.device):
        self.device = torch.device(device)
        self.available = False
        if not torch.npu.get_device_name(device).startswith("Ascend910B4"):
            return
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("Initialize M3 GBSA templates before capture")
        relative = Path("opp/built-in/op_impl/aicpu/kernel/libtransformer_aicpu_kernels.so")
        provider_path = next((root / relative for root in (
            Path("/usr/local/Ascend/cann"), Path("/usr/local/Ascend/ascend-toolkit/latest"),
        ) if (root / relative).is_file()), None)
        if provider_path is None or hashlib.sha256(provider_path.read_bytes()).hexdigest() != _PROVIDER_SHA256:
            return
        try:
            self.provider = torch.ops._C_ascend.npu_generic_block_sparse_attention_metadata
        except AttributeError:
            return
        package = Path(__file__).resolve().parents[1]
        data = (package / "small_query_gbsa_metadata_templates.bin").read_bytes()
        if len(data) != 16384 or hashlib.sha256(data).hexdigest() != _BANK_SHA256:
            raise RuntimeError("M3 original-provider bank artifact mismatch")
        self.bank = torch.frombuffer(bytearray(data), dtype=torch.int32).reshape(4, 1024).to(device=device)
        if not self.bank.is_contiguous() or torch_npu.get_npu_format(self.bank) not in (0, 2):
            return
        self._bank_signature = _signature(self.bank)
        self.library = ctypes.CDLL(str(package / "libsmall_query_gbsa_metadata_templates.so"))
        self.launch = self.library.small_query_gbsa_metadata_select_launch
        self.launch.argtypes = [ctypes.c_void_p] * 5
        self.launch.restype = ctypes.c_int
        self.available = True
        # Warm only the tested AOT entry; no AICPU calls or request state retained.
        visible = torch.tensor([2050, 2051, 2052], device=device, dtype=torch.int32)
        counts = torch.full((1, 3), 512, device=device, dtype=torch.int32)
        self.prepare(self.provider, visible, counts)

    def _bank_owned(self) -> bool:
        try:
            canonical = torch.ops._C_ascend.npu_generic_block_sparse_attention_metadata
        except AttributeError:
            return False
        return bool(self.available and self.provider is canonical and _signature(self.bank) == self._bank_signature)

    def prepare(self, provider, visible, counts):
        if not (self._bank_owned() and provider is self.provider
                and visible.shape == (3,) and counts.shape == (1, 3)
                and visible.dtype == counts.dtype == torch.int32
                and all(t.device == self.device and t.is_contiguous() for t in (visible, counts))
                and all(torch_npu.get_npu_format(t) in (0, 2) for t in (visible, counts))):
            return None
        # Full counts and contiguous suffix are established by the target owner.
        # Original row preparation supplies both controls inside this same graph.
        output = torch.empty(1024, device=self.device, dtype=torch.int32)
        code = self.launch(torch.npu.current_stream(self.device).npu_stream, visible.data_ptr(),
                           counts.data_ptr(), self.bank.data_ptr(), output.data_ptr())
        if code:
            raise RuntimeError(f"M3 template selector launch failed: {code}")
        return output

@lru_cache(maxsize=8)
def get_small_query_metadata_templates(device: torch.device) -> SmallQueryMetadataTemplates:
    return SmallQueryMetadataTemplates(device)


@dataclass(frozen=True, eq=False)
class JointM3ConsumerBinding:
    owner: JointM3MetadataOwner
    tensor: torch.Tensor
    cu_q: torch.Tensor
    lengths: torch.Tensor
    token: object
    signatures: tuple
    registry_key: int
    query_rows: int = 3
    joint_consumer: bool = True


class JointM3MetadataOwner:
    """One immutable consumer lease per original target metadata alias group."""

    def __init__(self, templates: SmallQueryMetadataTemplates, layer_names: tuple[str, ...]):
        self.templates = templates
        self.device = templates.device
        self.layer_names = frozenset(layer_names)
        self.available = templates.available and bool(layer_names)
        self.sealed = False
        self._token = object()
        self._layers: dict[str, JointM3ConsumerBinding] = {}
        self._bindings: dict[int, JointM3ConsumerBinding] = {}
        self._step_sources: dict[int, tuple] = {}
        self._step_groups: dict[tuple, JointM3ConsumerBinding] = {}
        self._preparing = self._bootstrap = False
        if not self.available:
            return
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("Construct M3 consumers before capture")
        self.metadata_pool = torch.empty((len(layer_names), 1024), dtype=torch.int32, device=self.device)
        # An eight-int row keeps every one-int length view 32-byte aligned.
        self.length_pool = torch.empty((len(layer_names), 8), dtype=torch.int32, device=self.device)
        self.cu_q = torch.tensor([0, 3], dtype=torch.int64, device=self.device)
        self._pool_signatures = tuple(_signature(t) for t in (self.metadata_pool, self.length_pool, self.cu_q))

    def check_lease(self) -> None:
        try:
            canonical = torch.ops._C_ascend.npu_generic_block_sparse_attention_metadata
        except AttributeError:
            canonical = None
        if not (self.available and canonical is self.templates.provider
                and self._pool_signatures == tuple(_signature(t) for t in
                                                    (self.metadata_pool, self.length_pool, self.cu_q))):
            raise RuntimeError("M3 consumer lease changed; retire its model graphs before rebinding")
        for binding in self._bindings.values():
            if binding.signatures != tuple(_signature(t) for t in
                                            (binding.tensor, binding.cu_q, binding.lengths)):
                raise RuntimeError("M3 consumer view changed before preparation")
        if self.sealed:
            from vllm_ascend.ops.native_gbsa import joint_metadata_binding_is_registered

            if not all(joint_metadata_binding_is_registered(binding) for binding in self._bindings.values()):
                raise RuntimeError("M3 consumer registry lease changed before preparation")

    @contextmanager
    def preparing(self, bootstrap: bool = False):
        self.check_lease()
        if self._preparing:
            raise RuntimeError("Nested M3 consumer preparation")
        self._preparing, self._bootstrap = True, bool(bootstrap and not self.sealed)
        self._step_sources, self._step_groups = {}, {}
        try:
            yield
            if self._bootstrap:
                if set(self._layers) != self.layer_names:
                    raise RuntimeError("Incomplete target M3 consumer bootstrap")
                self.sealed = True
        finally:
            self._preparing = self._bootstrap = False

    def _associate(self, layer_name: str, binding: JointM3ConsumerBinding, source: tuple) -> None:
        previous = self._layers.get(layer_name)
        if previous is None:
            if not self._bootstrap or layer_name not in self.layer_names:
                raise RuntimeError("A target M3 consumer was not bound before model capture")
            self._layers[layer_name] = binding
        elif previous is not binding:
            raise RuntimeError("Target M3 metadata alias groups changed")
        seen = self._step_sources.setdefault(binding.registry_key, source)
        if seen != source:
            raise RuntimeError("Shared target M3 sources diverged before consumer write")
        self._step_groups[source] = binding

    def associate_shared(self, layer_name: str, binding: object, source: tuple) -> None:
        if not self._preparing or not self.owns(binding, binding.tensor):
            raise RuntimeError("Unowned shared M3 consumer")
        self._associate(layer_name, binding, source)

    def _consumer(self, layer_name: str, source: tuple) -> JointM3ConsumerBinding:
        if not self._preparing:
            raise RuntimeError("M3 consumer writes require the controlled preparation scope")
        binding = self._layers.get(layer_name)
        if binding is None:
            if not self._bootstrap or torch.npu.is_current_stream_capturing():
                raise RuntimeError("Bind target M3 consumers outside capture")
            binding = self._step_groups.get(source)
            if binding is None:
                slot = len(self._bindings)
                if slot >= len(self.layer_names):
                    raise RuntimeError("M3 consumer inventory exceeded its preallocated slots")
                tensor = self.metadata_pool[slot]
                lengths = self.length_pool[slot, :1]
                from vllm_ascend.ops.native_gbsa import allocate_joint_metadata_key, register_joint_metadata_binding

                key = allocate_joint_metadata_key(self.device)
                signatures = tuple(_signature(t) for t in (tensor, self.cu_q, lengths))
                binding = JointM3ConsumerBinding(self, tensor, self.cu_q, lengths,
                                                self._token, signatures, key)
                self._bindings[key] = binding
                register_joint_metadata_binding(binding)
        self._associate(layer_name, binding, source)
        return binding

    def produce(self, layer_name: str, source: tuple, provider: object, dummy, counts, visible,
                raw_lengths, *, template_mode: bool = False) -> JointM3ConsumerBinding:
        self.check_lease()
        if (provider is not self.templates.provider or counts.shape != (1, 3) or visible.shape != (3,)
                or raw_lengths.shape != (1,) or dummy.shape != (1, 3, 512)
                or any(t.dtype != torch.int32 or t.device != self.device or not t.is_contiguous()
                       for t in (counts, visible, raw_lengths, dummy))):
            raise RuntimeError("M3 producer input contract changed")
        binding = self._consumer(layer_name, source)
        # Current device values, including rollback/new-request lengths, always
        # overwrite the controls captured by the main model graph.
        binding.lengths.copy_(raw_lengths)
        if template_mode:
            generated = self.templates.prepare(provider, visible, counts)
            if generated is None:
                raise RuntimeError("Admitted M3 template lost its pinned bank owner")
        else:
            # This exact method actually invokes the canonical provider. The
            # joint binding never claims that its template branch did so.
            generated = provider(
                dummy, counts, 8, 1, 256, [1, 4], cu_seqlens_q=binding.cu_q,
                seqused_kv=binding.lengths, max_seqlen_q=3, max_seqlen_kv=33280,
                layout_q="TND", layout_kv="PA_BBND", layout_sparse_pattern=4,
                mask_mode=1, quant_mode=0, softmax_precision=0,
                residual_block_mode=1, is_consistent_topk=False,
            )
        if not _metadata_contract(generated, binding.cu_q, binding.lengths):
            raise RuntimeError("Controlled M3 producer returned incompatible metadata")
        binding.tensor.copy_(generated)
        return binding

    def owns(self, binding, metadata, cu=None, lengths=None) -> bool:
        if not (type(binding) is JointM3ConsumerBinding and binding.owner is self
                and binding.token is self._token and binding.registry_key < 0
                and binding.query_rows == 3 and binding.tensor is metadata
                and self._bindings.get(binding.registry_key) is binding
                and (self.sealed or self._bootstrap)):
            return False
        try:
            self.check_lease()
        except RuntimeError:
            return False
        return bool(
            binding.signatures == tuple(_signature(t) for t in
                                        (binding.tensor, binding.cu_q, binding.lengths))
            and (cu is None or _signature(cu) == binding.signatures[1])
            and (lengths is None or _signature(lengths) == binding.signatures[2])
        )


def owns_joint_metadata_binding(binding, metadata, cu=None, lengths=None) -> bool:
    return (type(binding) is JointM3ConsumerBinding and type(binding.owner) is JointM3MetadataOwner
            and binding.owner.owns(binding, metadata, cu, lengths))
