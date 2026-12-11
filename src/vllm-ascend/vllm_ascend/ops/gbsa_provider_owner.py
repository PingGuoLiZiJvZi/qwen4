# SPDX-License-Identifier: Apache-2.0
"""Provenance for existing provider writes, not a schedule cache or validator.

Only the QSA adapter records outputs, after the original provider invocation
and its existing persistent copy. Captured replay repeats those same writes.
No constructor/provider import, device-value read, bank or selector is added.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import count

import torch

_KEYS = count(1)


def _storage_signature(tensor: torch.Tensor) -> tuple:
    return (tensor.untyped_storage().data_ptr(), tensor.storage_offset(), tuple(tensor.shape),
            tuple(tensor.stride()), tensor.dtype, tensor.device)


def _tensor_contract(metadata: torch.Tensor, cu: torch.Tensor, lengths: torch.Tensor) -> bool:
    return bool(
        metadata.shape == (1024,) and metadata.dtype == torch.int32
        and cu.shape == (2,) and cu.dtype == torch.int64
        and lengths.shape == (1,) and lengths.dtype == torch.int32
        and metadata.device.type == 'npu'
        and all(t.device == metadata.device and t.is_contiguous() for t in (metadata, cu, lengths))
    )


@dataclass(frozen=True, eq=False)
class ProviderMetadataBinding:
    owner: 'ProviderMetadataOwner'
    tensor: torch.Tensor
    cu_q: torch.Tensor
    lengths: torch.Tensor
    provider: object
    token: object
    signatures: tuple
    registry_key: int
    query_rows: int = 1


class ProviderMetadataOwner:
    def __init__(self) -> None:
        self._token = object()
        self._bindings: dict[tuple, ProviderMetadataBinding] = {}

    def record_provider_output(self, provider: object, generated: torch.Tensor,
                               target: torch.Tensor, cu: torch.Tensor,
                               lengths: torch.Tensor, *, query_rows: int = 1) -> ProviderMetadataBinding | None:
        # This exact callable made `generated`; do not bless arbitrary metadata
        # or a replacement/pure-AIV producer merely for matching tensor shapes.
        try:
            canonical_provider = torch.ops._C_ascend.npu_generic_block_sparse_attention_metadata
        except AttributeError:
            return None
        if (type(query_rows) is not int or query_rows not in (1, 3)
                or provider is not canonical_provider or not _tensor_contract(target, cu, lengths)
                or generated.shape != target.shape or generated.dtype != target.dtype
                or generated.device != target.device or not generated.is_contiguous()):
            return None
        signatures = tuple(_storage_signature(t) for t in (target, cu, lengths))
        key = (query_rows, signatures)
        binding = self._bindings.get(key)
        if binding is None or binding.tensor is not target or binding.provider is not provider:
            binding = ProviderMetadataBinding(self, target, cu, lengths, provider,
                                              self._token, signatures, next(_KEYS), query_rows)
            from vllm_ascend.ops.native_gbsa import register_provider_metadata_binding

            # Engine/DLL were loaded by the existing model owner before capture.
            # No new engine construction is permitted on first runtime use.
            self._bindings[key] = binding
            register_provider_metadata_binding(binding)
        return binding

    def owns(self, binding: ProviderMetadataBinding, metadata: torch.Tensor,
             cu: torch.Tensor | None = None, lengths: torch.Tensor | None = None,
             *, query_rows: int | None = None) -> bool:
        if not isinstance(binding, ProviderMetadataBinding):
            return False
        if (binding.owner is not self or binding.token is not self._token
                or self._bindings.get((binding.query_rows, binding.signatures)) is not binding
                or (query_rows is not None and binding.query_rows != query_rows)
                or binding.tensor is not metadata):
            return False
        try:
            provider = torch.ops._C_ascend.npu_generic_block_sparse_attention_metadata
        except AttributeError:
            return False
        return bool(
            binding.provider is provider
            and binding.signatures == tuple(_storage_signature(t) for t in
                                             (binding.tensor, binding.cu_q, binding.lengths))
            and (cu is None or _storage_signature(cu) == binding.signatures[1])
            and (lengths is None or _storage_signature(lengths) == binding.signatures[2])
        )


def owns_provider_metadata_binding(binding: object, metadata: torch.Tensor,
                                   cu_q: torch.Tensor | None = None,
                                   lengths: torch.Tensor | None = None, *, query_rows: int | None = None) -> bool:
    return isinstance(binding, ProviderMetadataBinding) and binding.owner.owns(
        binding, metadata, cu_q, lengths, query_rows=query_rows)
