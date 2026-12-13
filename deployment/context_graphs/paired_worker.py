"""Opt-in, one-step FULL/eager comparison in an existing worker.

Use only as a validation worker class. A control file with ``mode: pair``
arms one real decode step; otherwise this wrapper removes itself. The default
snapshots cover complete KV storages. B1 can opt into active rows only.
This is deliberately outside the serving packages.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback
from typing import Any

from vllm_ascend.worker.worker import NPUWorker

CONTROL = Path("/deployment/context_graphs/paired-control.json")
DEFAULT_OUTPUT = Path("/deployment/context_graphs/results/paired")
CHUNK_BYTES = 8 << 20


class PairDiagnosticError(RuntimeError):
    """A validation refusal or tooling failure, rather than a model failure."""


def read_control(path: Path = CONTROL) -> dict:
    if not path.exists():
        return {"mode": "disabled"}
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("Paired control must be an object")
    if value.get("mode", "disabled") not in ("disabled", "pair"):
        raise ValueError("Paired mode must be pair or disabled")
    return value


def select_step(control: dict, info: dict) -> bool:
    if control.get("mode") != "pair" or info.get("dummy") or info.get("profile"):
        return False
    if control.get("batch", 4) != info.get("batch"):
        return False
    lengths = info.get("lengths", [])
    if not lengths or any(type(value) is not int or value <= 0 for value in lengths):
        return False
    if "seq_len" in control and int(control["seq_len"]) not in lengths:
        return False
    if "min_seq_len" in control and max(lengths) < int(control["min_seq_len"]):
        return False
    if "max_seq_len" in control and max(lengths) > int(control["max_seq_len"]):
        return False
    if "has_prefill" in control and bool(control["has_prefill"]) != info.get("has_prefill"):
        return False
    domain = control.get("domain")
    return domain is None or domain == info.get("domain")


def iter_named_tensors(value: Any, prefix: str, tensor_type):
    if isinstance(value, tensor_type):
        yield prefix, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from iter_named_tensors(item, f"{prefix}.{key}", tensor_type)
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from iter_named_tensors(item, f"{prefix}[{index}]", tensor_type)


def storage_groups(named_tensors):
    """Deduplicate full backing storages, including offset K/V/state views."""
    groups = {}
    for name, tensor in named_tensors:
        storage = tensor.untyped_storage()
        key = (str(tensor.device), storage.data_ptr(), storage.nbytes())
        group = groups.setdefault(key, {"tensor": tensor, "names": [], "bytes": storage.nbytes()})
        group["names"].append(name)
    return list(groups.values())


def decode_row_groups(caches, metadata, info):
    """Byte views of Qwen4's writes for ordinary B1, including packed MRoPE IDs."""
    import torch

    if (info["batch"], info["physical_batch"], info["tokens"], info["physical_tokens"]) != (1, 1, 1, 1) or info["has_prefill"]:
        raise ValueError("Active rows require unpadded single-token B1 decode")
    groups = []
    for name, cache in caches.items():
        md = metadata[name]
        tensors = cache if isinstance(cache, (tuple, list)) else (cache,)
        if name.endswith(".linear_attn"):
            slot = int(md.non_spec_state_indices_tensor.reshape(-1)[0])
            paged = False
        elif name.endswith(".ple"):
            slot = int(md.state_indices_tensor.reshape(-1)[0])
            paged = False
        elif name.endswith((".attn", ".raw_key_cache", ".compressed_key_cache")):
            slot = int(md.slot_mapping.reshape(-1)[0])
            if name.endswith(".compressed_key_cache") and slot == -1:
                # Only a completed group of four appends a compressed key.
                if info["lengths"][0] % 4 == 0:
                    raise ValueError("Missing compressed key at a group boundary")
                continue
            paged = True
        else:
            raise ValueError(f"Unknown B1 cache layout: {name}")
        if slot < 0:
            raise ValueError(f"Invalid active slot for {name}")
        for i, tensor in enumerate(tensors):
            row = tensor[divmod(slot, tensor.size(1))] if paged else tensor[slot]
            if not row.is_contiguous():
                raise ValueError(f"Cannot restore noncontiguous row of {name}")
            raw = row.view(torch.uint8).view(-1)
            groups.append({"row": raw, "names": [f"{name}[{i}]"], "bytes": raw.numel()})
    return groups


def iter_metadata_tensors(value: Any, prefix: str, tensor_type, seen=None):
    """Inspect metadata containers, never modules, model weights or request state."""
    if seen is None:
        seen = set()
    if id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, tensor_type):
        yield prefix, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from iter_metadata_tensors(item, f"{prefix}.{key}", tensor_type, seen)
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from iter_metadata_tensors(item, f"{prefix}[{index}]", tensor_type, seen)
    elif is_dataclass(value) and not isinstance(value, type):
        # Ascend attaches extra tensor fields to its dataclass metadata. Read
        # those too; owner/library objects are intentionally not traversed.
        values = dict(vars(value)) if hasattr(value, "__dict__") else {
            field.name: getattr(value, field.name) for field in fields(value)
        }
        for key, item in values.items():
            yield from iter_metadata_tensors(item, f"{prefix}.{key}", tensor_type, seen)


@dataclass
class Snapshot:
    device_view: Any
    cpu: Any
    names: list[str]


def snapshot_storages(groups):
    import torch

    snapshots = []
    for group in groups:
        raw = group.get("row")
        if raw is None:
            tensor = group["tensor"]
            raw = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
                tensor.untyped_storage(), 0, (group["bytes"],), (1,)
            )
        cpu = torch.empty(group["bytes"], dtype=torch.uint8, device="cpu")
        cpu.copy_(raw, non_blocking=False)
        snapshots.append(Snapshot(raw, cpu, group["names"]))
    return snapshots


def restore_storages(snapshots) -> None:
    for entry in snapshots:
        entry.device_view.copy_(entry.cpu, non_blocking=False)


def clone_output(value):
    import torch

    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, tuple):
        return tuple(clone_output(item) for item in value)
    if isinstance(value, list):
        return [clone_output(item) for item in value]
    if value is None:
        return None
    raise TypeError(f"Unsupported paired output {type(value).__name__}; PP must be disabled")


def restore_output(original, saved) -> None:
    import torch

    if isinstance(original, torch.Tensor):
        original.copy_(saved)
    elif original is not None:
        for destination, source in zip(original, saved):
            restore_output(destination, source)


def compare_byte_chunks(expected, actual, chunk_bytes: int = CHUNK_BYTES) -> dict:
    """Compare CPU raw bytes, retaining exact locations rather than a checksum."""
    import torch

    expected = expected.reshape(-1).view(torch.uint8)
    actual = actual.reshape(-1).view(torch.uint8)
    if expected.numel() != actual.numel():
        return {"equal": False, "expected_bytes": expected.numel(), "actual_bytes": actual.numel()}
    first = None
    differences = 0
    for start in range(0, expected.numel(), chunk_bytes):
        end = min(start + chunk_bytes, expected.numel())
        mismatch = expected[start:end] != actual[start:end]
        count = int(mismatch.sum())
        differences += count
        if first is None and count:
            first = start + int(mismatch.nonzero()[0, 0])
    return {"equal": differences == 0, "bytes": expected.numel(),
            "differing_bytes": differences, "first_byte": first}


def compare_output(
    expected, actual, *, logical_tokens: int | None = None,
    padded_tokens: int | None = None,
) -> list[dict]:
    import torch

    left = list(iter_named_tensors(expected, "output", torch.Tensor))
    right = list(iter_named_tensors(actual, "output", torch.Tensor))
    if [name for name, _ in left] != [name for name, _ in right]:
        raise RuntimeError("FULL/eager output structures differ")
    reports = []
    for (name, reference), (_, candidate) in zip(left, right):
        reference_cpu = reference.detach().contiguous().cpu()
        candidate_cpu = candidate.detach().contiguous().cpu()
        row = {"name": name, "shape": list(reference.shape), "dtype": str(reference.dtype)}
        if reference_cpu.shape != candidate_cpu.shape or reference_cpu.dtype != candidate_cpu.dtype:
            row.update(equal=False, actual_shape=list(candidate_cpu.shape), actual_dtype=str(candidate_cpu.dtype))
        else:
            # FULL graphs use physical padding rows.  Those rows are outside
            # the model's logical output and can legitimately differ between
            # a graph replay (padding is masked) and an eager forward (the
            # eager path may still materialize them).  Compare the logical
            # token prefix for token-major hidden outputs, while retaining the
            # full-buffer result as diagnostic evidence.
            logical_reference = reference_cpu
            logical_candidate = candidate_cpu
            padded_elements = 0
            if (
                logical_tokens is not None and logical_tokens >= 0
                and len(reference_cpu.shape) >= 2
                and (padded_tokens is None or reference_cpu.shape[0] == padded_tokens)
                and (padded_tokens is None or candidate_cpu.shape[0] == padded_tokens)
                and reference_cpu.shape[0] >= logical_tokens
                and candidate_cpu.shape[0] >= logical_tokens
            ):
                logical_reference = reference_cpu[:logical_tokens]
                logical_candidate = candidate_cpu[:logical_tokens]
                padded_elements = int(reference_cpu.numel() - logical_reference.numel())
            full = compare_byte_chunks(reference_cpu, candidate_cpu)
            logical = compare_byte_chunks(logical_reference, logical_candidate)
            row.update(logical)
            if padded_elements:
                row.update(
                    full_equal=full["equal"],
                    full_bytes=full.get("bytes", 0),
                    full_differing_bytes=full.get("differing_bytes", 0),
                    full_first_byte=full.get("first_byte"),
                    logical_elements=logical_reference.numel(),
                    ignored_padding_elements=padded_elements,
                )
            if logical_reference.is_floating_point():
                a, b = logical_reference.float(), logical_candidate.float()
                row["max_abs_error"] = float((a - b).abs().max()) if a.numel() else 0.0
                row["finite_expected"] = bool(torch.isfinite(a).all())
                row["finite_actual"] = bool(torch.isfinite(b).all())
                row["equal"] = row["equal"] and row["finite_expected"] and row["finite_actual"]
        reports.append(row)
    return reports


def compare_caches(after) -> list[dict]:
    import torch

    reports = []
    for entry in after:
        first = None
        differences = 0
        size = entry.cpu.numel()
        for start in range(0, size, CHUNK_BYTES):
            end = min(start + CHUNK_BYTES, size)
            current = entry.device_view[start:end].cpu()
            delta = entry.cpu[start:end] != current
            count = int(delta.sum())
            differences += count
            if first is None and count:
                first = start + int(delta.nonzero()[0, 0])
        reports.append({"names": entry.names, "bytes": size,
                        "equal": differences == 0, "differing_bytes": differences,
                        "first_byte": first})
    return reports


def tp_checkpoint(group, stage: str, error: str | None = None) -> None:
    """Agree on each diagnostic arm before either rank launches collectives."""
    import torch.distributed as dist

    errors = [None] * group.world_size
    dist.all_gather_object(errors, error, group=group.cpu_group)
    if any(value is not None for value in errors):
        raise PairDiagnosticError(f"Paired validation {stage} failed across TP ranks: {errors}")


def assert_peer_idle() -> None:
    import torch
    from vllm_ascend.compilation.updatable_graph import _ACTIVE_GRAPH
    from vllm_ascend.distributed.device_communicators import peer_pending

    if torch.npu.is_current_stream_capturing() or _ACTIVE_GRAPH.get() is not None:
        raise RuntimeError("Paired eager arm cannot run inside graph capture/update scope")
    if peer_pending._PENDING is not None:
        raise RuntimeError("Paired arm encountered an unconsumed peer reduction")


def eager_forward(runner, inputs):
    # The tensorless prefetch join has only a PrivateUse1 kernel. Eager
    # dispatch cannot select it without a tensor to identify the backend.
    from unittest.mock import patch
    import torch
    from vllm_ascend.ops.register_custom_ops import _prefetch_join_impl

    def join():
        return _prefetch_join_impl()

    join.default = torch.ops.vllm.qwen4_exp_prefetch_join.default
    with patch.object(torch.ops.vllm, "qwen4_exp_prefetch_join", join):
        return runner.model(**inputs)


def step_info(local: dict, desc) -> dict:
    batch = local["input_batch"]
    lengths = batch.seq_lens_cpu_upper_bound[:batch.num_reqs].tolist()
    return {"batch": int(batch.num_reqs), "physical_batch": int(batch.num_reqs_after_padding),
            "tokens": int(batch.num_tokens), "physical_tokens": int(batch.num_tokens_after_padding),
            "lengths": [int(value) for value in lengths], "has_prefill": bool(batch.has_prefill),
            "prefill_runs_as_decode": (
                None if batch.prefill_runs_as_decode_np is None else batch.prefill_runs_as_decode_np.tolist()),
            "req_ids": list(batch.req_ids), "domain": desc.context_domain,
            "dummy": bool(local.get("dummy_run")), "profile": bool(local.get("is_profile"))}


class PairedNPUWorker(NPUWorker):
    """Validation-only worker: an explicit file arms one deterministic decode pair."""

    def initialize_from_config(self, kv_cache_config) -> None:
        super().initialize_from_config(kv_cache_config)
        self._install_paired_runner()

    def _install_paired_runner(self) -> None:
        runner = self.model_runner
        manager = runner.cudagraph_manager
        original = manager.run_fullgraph
        if getattr(manager, "_paired_validation_installed", False):
            return
        manager._paired_validation_installed = True
        # Keep the diagnostic one-shot per control id.  This lets a single
        # B4 validation worker compare two independently selected states
        # (for example pure decode and prompt-tail) without allowing a
        # repeated request to consume the same expensive snapshot twice.
        used_ids: set[str] = set()

        def paired_run(desc):
            frame = sys._getframe(1)
            local = frame.f_locals
            # This wrapper is not used by capture, memory profiling or helper
            # replays. The local contract is specific to this checkout's V2.
            if frame.f_code.co_name != "execute_model" or local.get("self") is not runner:
                return original(desc)
            if local.get("dummy_run") or local.get("is_profile"):
                return original(desc)
            from vllm.distributed.parallel_state import get_tp_group
            import torch.distributed as dist

            group = get_tp_group()
            info = step_info(local, desc)
            try:
                control = read_control()
                error = None
            except Exception as exc:
                control, error = {"mode": "disabled"}, str(exc)
            signature = hashlib.sha256(json.dumps(control, sort_keys=True).encode()).hexdigest()
            control_id = str(control.get("id", "default"))
            vote = {"signature": signature,
                    "selected": select_step(control, info) and control_id not in used_ids,
                    "disabled": control.get("mode", "disabled") == "disabled", "error": error}
            votes = [None] * group.world_size
            dist.all_gather_object(votes, vote, group=group.cpu_group)
            if all(item["disabled"] for item in votes):
                manager.run_fullgraph = original
                return original(desc)
            if not all(item["selected"] and item["signature"] == signature for item in votes):
                return original(desc)
            used_ids.add(control_id)
            try:
                return self._paired_step(runner, original, desc, local, control, info, group)
            finally:
                manager.run_fullgraph = original

        manager.run_fullgraph = paired_run

    def _paired_step(self, runner, original, desc, local, control, info, group):
        import torch
        from vllm.config.compilation import CUDAGraphMode
        from vllm.forward_context import BatchDescriptor, set_forward_context
        from vllm.model_executor.offloader import get_offloader

        report = {"info": info, "rank": group.rank_in_group, "status": "running",
                  "reference_uses_full_prepared_metadata": True,
                  "limitations": ["Both arms share prepared FULL metadata; a shared metadata error can affect both equally.",
                                  "Peer protocol counters and scratch allocations are not rewound; both arms complete sequentially."],
                  "scope": "Same prepared model inputs and pre-forward KV/state; raw hidden output and complete KV storage bytes. Sampling is not rerun."}
        started = time.perf_counter()
        before = after = graph_output = saved_output = None
        inputs_before = inputs_after = None
        restored = False
        graph_completed = False
        before_restore_started = False
        phase = "preflight"
        try:
            stage_error = None
            try:
                parallel = runner.vllm_config.parallel_config
                if (group.world_size != 2 or runner.vllm_config.speculative_config is not None
                        or parallel.pipeline_parallel_size != 1 or parallel.data_parallel_size != 1
                        or runner.vllm_config.kv_transfer_config is not None
                        or local.get("ubatch_state") is not None):
                    raise ValueError("Paired worker needs ordinary TP2, no PP/DP, connector or microbatch")
                named = list(iter_named_tensors(runner.kv_caches, "kv_caches", torch.Tensor))
                named.extend(iter_named_tensors(getattr(runner, "kv_caches_by_layer", {}), "kv_by_layer", torch.Tensor))
                groups = storage_groups(named)
                cache_keys = {(str(item["tensor"].device), item["tensor"].untyped_storage().data_ptr()) for item in groups}
                if control.get("active_rows_only") is True:
                    groups = decode_row_groups(runner.kv_caches_by_layer, local["attn_metadata"], info)
                    report["scope"] = "B1 hidden output and active cache rows only. Sampling is not rerun."
                    report["limitations"].append("Writes outside the selected rows are not detected or restored.")
                cache_bytes = sum(item["bytes"] for item in groups)
                limit = int(control.get("max_cache_bytes", 24 << 30))
                if not groups or cache_bytes > limit:
                    raise ValueError(f"Cache budget rejected {cache_bytes} bytes (limit {limit})")
                inputs = list(iter_named_tensors(local["model_inputs"], "inputs", torch.Tensor))
                inputs.extend(iter_metadata_tensors(local["attn_metadata"], "metadata", torch.Tensor))
                input_groups = [item for item in storage_groups(inputs)
                                if (str(item["tensor"].device), item["tensor"].untyped_storage().data_ptr()) not in cache_keys]
                input_bytes = sum(item["bytes"] for item in input_groups)
                if input_bytes > int(control.get("max_input_bytes", 256 << 20)):
                    raise ValueError(f"Prepared input/metadata budget rejected {input_bytes} bytes")
                report.update(cache_bytes=cache_bytes, host_snapshot_bytes=2 * (cache_bytes + input_bytes),
                              input_metadata_bytes=input_bytes, minimum_cache_transfer_bytes=5 * cache_bytes)
            except Exception:
                stage_error = traceback.format_exc()
            tp_checkpoint(group, "preflight", stage_error)
            if stage_error is not None:
                report["status"] = "refused"
                report["error_phase"] = "preflight"
                report["error"] = stage_error
                return original(desc)
            phase = "snapshot-before"
            get_offloader().sync_prev_onload()
            torch.npu.synchronize()
            stage_error = None
            try:
                assert_peer_idle()
                before = snapshot_storages(groups)
                inputs_before = snapshot_storages(input_groups)
            except Exception:
                stage_error = traceback.format_exc()
            tp_checkpoint(group, "before-snapshot", stage_error)
            if stage_error is not None:
                report["status"] = "refused"
                report["error_phase"] = "snapshot-before"
                report["error"] = stage_error
                return original(desc)
            report["before_snapshot_s"] = time.perf_counter() - started
            phase = "full-model"
            graph_output = original(desc)
            torch.npu.synchronize()
            graph_completed = True
            phase = "snapshot-after"
            stage_error = None
            try:
                assert_peer_idle()
                saved_output = clone_output(graph_output)
                after = snapshot_storages(groups)
                inputs_after = snapshot_storages(input_groups)
                before_restore_started = True
                restore_storages(before)
                restore_storages(inputs_before)
                torch.npu.synchronize()
            except Exception:
                stage_error = traceback.format_exc()
            tp_checkpoint(group, "restore-before-eager", stage_error)
            sync = local.get("dp_sync_state")
            batch = local["input_batch"]
            phase = "eager-model"
            with set_forward_context(
                local["attn_metadata"], runner.vllm_config,
                num_tokens=batch.num_tokens_after_padding,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                num_tokens_across_dp=sync and sync.num_tokens_across_dp,
                batch_descriptor=BatchDescriptor(
                    num_tokens=batch.num_tokens_after_padding, num_active_loras=desc.num_active_loras),
                ubatch_slices=local.get("ubatch_slices"),
                slot_mapping=local["slot_mappings_by_layer"],
                skip_compiled=True, is_padding=batch.is_padding,
            ):
                eager_output = eager_forward(runner, local["model_inputs"])
            torch.npu.synchronize()
            phase = "comparison"
            assert_peer_idle()
            report["outputs"] = compare_output(
                saved_output, eager_output,
                logical_tokens=int(info.get("tokens", batch.num_tokens_after_padding)),
                padded_tokens=int(batch.num_tokens_after_padding),
            )
            report["caches"] = compare_caches(after)
            report["status"] = ("equal" if all(row["equal"] for row in report["outputs"] + report["caches"])
                                else "different")
        except Exception:
            report["status"] = "error"
            report["error_phase"] = phase
            report["error"] = traceback.format_exc()
            # A diagnostic refusal/comparison failure must not kill serving.
            # Actual model/collective execution failures keep their exception.
            if phase in ("full-model", "eager-model"):
                raise
        finally:
            # The live request must continue from the original FULL result,
            # including buffers that eager evaluation may alias and overwrite.
            restore_error = None
            try:
                if before_restore_started:
                    if after is None or inputs_after is None:
                        raise RuntimeError("Missing FULL-after snapshot for validation rollback")
                    restore_storages(after)
                    restore_storages(inputs_after)
                elif not graph_completed and before is not None:
                    restore_storages(before)
                    if inputs_before is not None:
                        restore_storages(inputs_before)
                if graph_output is not None and saved_output is not None:
                    restore_output(graph_output, saved_output)
                torch.npu.synchronize()
            except Exception:
                restore_error = traceback.format_exc()
            try:
                tp_checkpoint(group, "restore-original-full-result", restore_error)
                restored = graph_completed
            finally:
                report["elapsed_s"] = time.perf_counter() - started
                report["restored"] = restored
                report["restore_error"] = restore_error
                output = Path(control.get("output_dir", str(DEFAULT_OUTPUT)))
                output.mkdir(parents=True, exist_ok=True)
                tag = str(control.get("id", "pair")).replace("/", "_")
                (output / f"{tag}-rank{group.rank_in_group}.json").write_text(json.dumps(report, indent=2))
        # No original FULL ran when preflight/snapshot refused the diagnostic.
        return graph_output if graph_completed else original(desc)
