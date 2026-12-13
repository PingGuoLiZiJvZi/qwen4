#!/usr/bin/env python3
"""Small, single-card generic QSA/GBSA eager-versus-replay probe.

No weights, HTTP requests, or service lifecycle operations. Importing/--plan
does not initialize torch or an NPU. A real run requires an isolated device.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

LENGTHS = (4096, 32768, 32769, 65536, 262144, 1048576)
CAPACITIES = (1, 4, 64)
MAX_LENGTH = 1048576


def scenarios(capacity):
    cases = [(f"uniform-{length}", [length] * capacity) for length in LENGTHS]
    cases.append(("mixed", [LENGTHS[i % len(LENGTHS)] for i in range(capacity)]))
    if capacity > 1:
        cases.append(("padding", [LENGTHS[i % len(LENGTHS)] for i in range(capacity - 1)] + [0]))
    cases.append(("short-after-long", [4096] * capacity))
    return cases


def plan(capacities):
    return {"scope": "Production generic CANN LI-v2 + production packing and GBSA wrapper; operator-level, not whole model.",
            "capacities": capacities, "lengths": LENGTHS,
            "cases": [{"capacity": b, "key": key, "lengths": lengths}
                      for b in capacities for key, lengths in scenarios(b)],
            "memory": "64 MiB compressed indexer cache shared across requests; <4 MiB main KV/table fixture; no model weights.",
            "checks": ["one graph per operator/capacity reused across all lengths",
                       "device lengths, queries, positions, page-table contents change at fixed addresses",
                       "LI packed selections equal fresh eager operator outputs",
                       "GBSA replay equals fresh eager and independent CPU sparse-attention oracle"],
            "limitation": "LI/GBSA schedules are rebuilt outside replay and copied to stable captured buffers, matching host preparation semantics. No whole-model/logit equivalence claim."}


def execute(args, result):
    import torch
    import torch_npu  # noqa: F401
    import cann_ops_transformer  # noqa: F401
    import vllm_ascend.vllm_ascend_C  # noqa: F401
    from vllm_ascend.ops.gbsa import generic_block_sparse_attention as gbsa
    from vllm_ascend.ops.gbsa import generic_block_sparse_attention_metadata as gbsa_metadata
    from vllm_ascend.ops.triton.qwen4_exp.lightning_v2_prepare import prepare_qsa_lightning_v2_inputs
    from vllm_ascend.ops.triton.qwen4_exp.qsa import pack_qsa_group_indices_npu

    torch.npu.set_device(0)
    if torch.npu.device_count() != 1:
        raise RuntimeError("Expose exactly one device to this probe")
    torch.manual_seed(91817)
    device = torch.device("npu:0")
    cache = torch.randn((8192, 32, 1, 128), dtype=torch.bfloat16, device=device)
    key = torch.randn((16, 128, 1, 256), dtype=torch.bfloat16, device=device)
    value = torch.randn_like(key)
    key_cpu, value_cpu = key.float().cpu(), value.float().cpu()

    def save():
        result["peak_memory_bytes"] = int(torch.npu.max_memory_allocated())
        Path(args.output).write_text(json.dumps(result, indent=2) + "\n")

    def record(row):
        result["checks"].append(row)
        save()
        print(json.dumps(row), flush=True)

    for capacity in args.capacities:
        lengths = torch.full((capacity,), 32769, dtype=torch.int32, device=device)
        positions = lengths.long() - 1
        starts = torch.arange(capacity + 1, dtype=torch.int32, device=device)
        mapping = torch.arange(capacity, dtype=torch.int32, device=device)
        index_query = torch.randn((capacity, 4, 128), dtype=torch.bfloat16, device=device)
        index_table = torch.arange(8192, dtype=torch.int32, device=device).repeat(capacity, 1)
        packed_graph = torch.empty((capacity, 515), dtype=torch.int32, device=device)
        w, cu, compressed, residual = prepare_qsa_lightning_v2_inputs(index_query, lengths, starts, 4)

        def li_schedule():
            return torch.ops.cann_ops_transformer.lightning_indexer_metadata(
                4, 1, 128, 512, batch_size=capacity, cu_seqlens_q=cu,
                seqused_k=compressed, cmp_residual_k=residual,
                layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=4)

        schedule = li_schedule()

        def select(out):
            groups, _ = torch.ops.cann_ops_transformer.lightning_indexer(
                index_query, cache, w, 512, block_table=index_table, metadata=schedule,
                return_value=0, cu_seqlens_q=cu, seqused_k=compressed,
                cmp_residual_k=residual, layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=4)
            pack_qsa_group_indices_npu(groups.squeeze(1), positions, lengths, mapping, 4, 2048, out)
            return out

        select(packed_graph)
        torch.npu.synchronize()
        li_graph = torch.npu.NPUGraph()
        with torch.npu.graph(li_graph, auto_dispatch_capture=True):
            select(packed_graph)

        q = torch.randn((capacity, 8, 256), dtype=torch.bfloat16, device=device)
        sparse = torch.full((1, capacity, 8), -1, dtype=torch.int32, device=device)
        counts = torch.full((1, capacity), 2, dtype=torch.int32, device=device)
        main_table = torch.arange(8192, dtype=torch.int32, device=device).repeat(capacity, 1) % 16
        qstarts = torch.arange(capacity + 1, dtype=torch.int64, device=device)
        sparse[0, :, 0] = 0
        sparse[0, :, 1] = lengths // 4 - 1
        attrs = dict(cu_seqlens_q=qstarts, seqused_kv=lengths, mask_mode=1,
                     residual_block_mode=1, softmax_precision=0)

        def main_schedule():
            return gbsa_metadata(sparse, counts, 8, 1, 256, [1, 4],
                                 max_seqlen_q=1, max_seqlen_kv=MAX_LENGTH, **attrs)

        main_metadata = main_schedule()
        main_output = torch.full_like(q, float("nan"))

        def attention(out):
            return gbsa(q, key, value, sparse, counts, [1, 4], metadata=main_metadata,
                        block_table=main_table, softmax_scale=256**-0.5, out=out, **attrs)[0]

        attention(main_output)
        torch.npu.synchronize()
        attention_graph = torch.npu.NPUGraph()
        with torch.npu.graph(attention_graph, auto_dispatch_capture=True):
            attention(main_output)

        stable = tuple(t.data_ptr() for t in (lengths, positions, starts, index_query, index_table,
                                             packed_graph, q, sparse, counts, main_table, main_metadata, main_output))
        result["graphs"].append({"capacity": capacity, "LI_captures": 1, "GBSA_captures": 1})
        for epoch, (tag, values) in enumerate(scenarios(capacity)):
            active = sum(length > 0 for length in values)
            lengths.copy_(torch.tensor(values, dtype=torch.int32, device=device))
            positions.copy_(lengths.long() - 1)
            starts.copy_(torch.arange(capacity + 1, dtype=torch.int32, device=device).clamp_max(active))
            # Production input_adapter._prepare_gbsa keeps full-width graph
            # query boundaries immutable, even when LI's explicit live
            # boundaries repeat at padded rows. Padded KV lengths stay zero.
            index_table.copy_((torch.arange(8192, dtype=torch.int32, device=device)[None, :]
                               + torch.arange(capacity, dtype=torch.int32, device=device)[:, None] * 7 + epoch) % 8192)
            main_table.copy_((index_table + epoch) % 16)
            index_query.mul_(0.9375)
            q.mul_(0.9375)
            fresh = prepare_qsa_lightning_v2_inputs(index_query, lengths, starts, 4)
            for dst, src in zip((w, cu, compressed, residual), fresh):
                dst.copy_(src)
            schedule.copy_(li_schedule())
            sparse.fill_(-1)
            sparse[0, :active, 0] = 0
            sparse[0, :active, 1] = lengths[:active] // 4 - 1
            counts.zero_()
            counts[0, :active] = 2
            main_metadata.copy_(main_schedule())
            li_graph.replay()
            expected_ids = select(torch.empty_like(packed_graph))
            attention_graph.replay()
            eager = attention(torch.full_like(main_output, float("nan")))
            torch.npu.synchronize()
            torch.testing.assert_close(packed_graph[:active], expected_ids[:active], rtol=0, atol=0)
            torch.testing.assert_close(main_output[:active], eager[:active], rtol=0, atol=0)
            q_cpu, table_cpu = q.float().cpu(), main_table.cpu()
            max_oracle_error = 0.0
            for row, length in enumerate(values[:active]):
                last_complete = length // 4 - 1
                selected = list(range(4)) + list(range(last_complete * 4, last_complete * 4 + 4))
                selected.extend(range(length // 4 * 4, length))
                pages = [int(table_cpu[row, token // 128]) for token in selected]
                offsets = [token % 128 for token in selected]
                selected_k = key_cpu[pages, offsets, 0]
                selected_v = value_cpu[pages, offsets, 0]
                scores = torch.einsum("hd,kd->hk", q_cpu[row], selected_k) * 256**-0.5
                oracle = torch.einsum("hk,kd->hd", scores.softmax(-1), selected_v).bfloat16()
                actual = main_output[row].cpu()
                torch.testing.assert_close(actual, oracle, rtol=2e-2, atol=2e-2)
                max_oracle_error = max(max_oracle_error, float((actual.float() - oracle.float()).abs().max()))
            assert stable == tuple(t.data_ptr() for t in (lengths, positions, starts, index_query, index_table,
                                                         packed_graph, q, sparse, counts, main_table, main_metadata, main_output))
            record({"capacity": capacity, "case": tag, "lengths": values, "active": active,
                    "LI_graph_eager_exact": True, "GBSA_graph_eager_exact": True,
                    "GBSA_CPU_oracle_pass": True, "max_GBSA_oracle_abs_error": max_oracle_error,
                    "stable_addresses": True})
        li_graph.reset()
        attention_graph.reset()
    result["status"] = "pass"
    save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--capacities", type=lambda text: [int(item) for item in text.split(",")], default=list(CAPACITIES))
    parser.add_argument("--output", default="/deployment/context_graphs/results/operator.json")
    args = parser.parse_args()
    if not args.capacities or any(b < 1 or b > 64 for b in args.capacities):
        parser.error("capacities must be in 1..64")
    result = {"status": "not_started", "plan": plan(args.capacities), "checks": [], "graphs": []}
    if args.plan:
        print(json.dumps(result["plan"], indent=2))
        return
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    result["status"] = "running"
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    started = time.monotonic()
    try:
        execute(args, result)
    except Exception as exc:
        result.update(status="fail", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        result["elapsed_s"] = time.monotonic() - started
        Path(args.output).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
