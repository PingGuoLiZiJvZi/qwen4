# SPDX-License-Identifier: Apache-2.0
"""Opt-in first-single and first-prefill LI snapshots. Diagnostic synchronization changes timing."""
from __future__ import annotations

import json
import os
import sys

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)
# Fixed at worker import; no configuration/env lookup on each decode token.
LI_METADATA_DIAGNOSTIC_ENABLED = os.environ.get("QWEN4_LI_METADATA_DIAGNOSTIC", "0") == "1"
_claimed_phases: set[str] = set()  # Shared by both sites in each worker/rank.


def _descriptor(tensor):
    if tensor is None:
        return None
    storage = tensor.untyped_storage()
    return {
        "shape": list(tensor.shape), "stride": list(tensor.stride()),
        "dtype": str(tensor.dtype), "device": str(tensor.device),
        "numel": tensor.numel(), "storage_offset": tensor.storage_offset(),
        "data_ptr": tensor.data_ptr(), "storage_ptr": storage.data_ptr(),
        "storage_nbytes": storage.nbytes(),
    }


def _provider_identity():
    module = sys.modules.get("cann_ops_transformer.ops.attention.lightning_indexer_v2.lightning_indexer")
    builder = getattr(module, "lightning_indexer_op_builder", None)
    loaded = getattr(builder, "_loaded_ops", {})
    loaded_extensions = {str(name): getattr(extension, "__file__", None)
                         for name, extension in loaded.items() if "lightning_indexer" in str(name)}
    libraries = set()
    with open("/proc/self/maps", encoding="utf-8") as stream:
        for line in stream:
            name = line.rstrip().split(maxsplit=5)[-1]
            if ("/" in name and any(term in name for term in
                ("libcust_opapi.so", "libopapi_transformer.so", "libopapi.so", "lightning_indexer"))):
                libraries.add(name)
    return {
        "python_provider": getattr(module, "__file__", None),
        "loaded_extensions": loaded_extensions, "mapped_provider_libraries": sorted(libraries),
        "ASCEND_CUSTOM_OPP_PATH": os.environ.get("ASCEND_CUSTOM_OPP_PATH"),
        "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH"),
        "identity_limit": "Loaded paths only; does not force provider load or claim the callsite static dlsym address.",
    }


def run_li_metadata_with_diagnostic(
    op, num_heads_q, num_heads_k, head_dim, topk, *,
    diagnostic_site, diagnostic_metadata, diagnostic_rows, diagnostic_requests,
    diagnostic_source_seq, diagnostic_source_cu, **kwargs,
):
    """Call the original op unchanged, snapshotting once per single-token/prefill phase per rank.

    Enabled mode copies <=7 target batch-one integer values to CPU before op:
    cuQ[2], usedK[1], residual[1], source seq[1], source cuQ[2]. Optional
    cuK/usedQ, if present, are also bounded by this same single request.
    These reads synchronize producer work and can hide an asynchronous race.
    """
    args = (num_heads_q, num_heads_k, head_dim, topk)
    if not LI_METADATA_DIAGNOSTIC_ENABLED or diagnostic_requests != 1:
        return op(*args, **kwargs)
    if diagnostic_rows == 1:
        phase = "single_token_prepare"
    elif diagnostic_rows > 1 and getattr(diagnostic_metadata, "num_prefills", 0) > 0:
        phase = "prefill"
    else:
        return op(*args, **kwargs)
    if phase in _claimed_phases or torch.npu.is_current_stream_capturing():
        return op(*args, **kwargs)
    _claimed_phases.add(phase)  # Claim before IO/copies; both sites share it.
    rank = (torch.distributed.get_rank() if torch.distributed.is_initialized()
            else os.environ.get("RANK", os.environ.get("LOCAL_RANK", "unknown")))
    tensors = {name: kwargs.get(name) for name in
               ("cu_seqlens_q", "cu_seqlens_k", "seqused_q", "seqused_k", "cmp_residual_k")}
    tensors.update(source_seq_lens=diagnostic_source_seq, source_query_start_loc=diagnostic_source_cu)
    device = next(t.device for t in tensors.values() if t is not None)
    properties = torch.npu.get_device_properties(device)
    cube, vector = properties.cube_core_num, properties.vector_core_num
    record = {
        "site": diagnostic_site, "phase": phase, "pid": os.getpid(), "rank": rank,
        "rows": diagnostic_rows, "requests": diagnostic_requests,
        "num_actual_tokens": getattr(diagnostic_metadata, "num_actual_tokens", None),
        "qsa_num_live_tokens": getattr(diagnostic_metadata, "qsa_num_live_tokens", None),
        "num_prefills": getattr(diagnostic_metadata, "num_prefills", None),
        "num_decode_tokens": getattr(diagnostic_metadata, "num_decode_tokens", None),
        "sync_perturbs_timing": True,
        "scalar_attrs": dict(num_heads_q=num_heads_q, num_heads_k=num_heads_k,
                             head_dim=head_dim, topk=topk,
                             **{k: v for k, v in kwargs.items() if k not in tensors}),
        "provider_defaults": {"batch_size": 0, "max_seqlen_q": -1, "max_seqlen_k": -1,
                              "layout_q": "BSND", "layout_k": "BSND", "mask_mode": 0, "cmp_ratio": 1},
        "core_properties": {"cube_core_num": cube, "vector_core_num": vector,
                            "expected_metadata_int32_elements": ((8*(cube+vector)+1023)//1024)*1024},
        "stream": torch.npu.current_stream(device).npu_stream,
        "descriptors": {name: _descriptor(t) for name, t in tensors.items()},
        "provider_before": _provider_identity(),
    }
    logger.warning("LI_METADATA_DIAGNOSTIC_DESCRIPTOR %s", json.dumps(record, default=str, sort_keys=True))
    # No values are written back. No caller buffers/metadata/provider attrs change.
    values = {}
    for name, tensor in tensors.items():
        if tensor is None:
            values[name] = None
        else:
            limit = 2 if name in ("cu_seqlens_q", "cu_seqlens_k", "source_query_start_loc") else 1
            values[name] = tensor.detach().reshape(-1)[:limit].cpu().tolist()
    logger.warning("LI_METADATA_DIAGNOSTIC_VALUES %s", json.dumps({"phase": phase, "rank": rank, "pid": os.getpid(),
                   "values": values, "sync_perturbs_timing": True}, sort_keys=True))
    try:
        output = op(*args, **kwargs)
    except Exception:
        logger.exception("LI_METADATA_DIAGNOSTIC provider call raised; snapshot is diagnostic, not a repair")
        raise
    logger.warning("LI_METADATA_DIAGNOSTIC_OUTPUT %s", json.dumps({"phase": phase, "rank": rank, "pid": os.getpid(),
                   "output_descriptor": _descriptor(output), "provider_after": _provider_identity(),
                   "not_synchronized_after_op": True}, default=str, sort_keys=True))
    return output
