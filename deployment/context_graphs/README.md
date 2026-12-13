# Context Graph Validation

This tool uses an existing service. It never starts, stops, or restarts a container.
`plan` and `compare` run entirely on the CPU without contacting the service.
Only `run` sends requests. Each case is one streaming completion payload whose
`prompt` is a list of token-ID lists, with one independent greedy output per list.

The saved eager baseline contains nine batches (1/2/4/8/16/24/32/48/64), 1024
input tokens per request, and eight generated tokens. Reuse its exact prompts:

```bash
python3 deployment/context_graphs/validate.py plan \
  --output deployment/context_graphs/plans/short-1024.json
python3 deployment/context_graphs/validate.py run \
  --plan deployment/context_graphs/plans/short-1024.json \
  --container qwen4-bf16-tp2 \
  --output deployment/context_graphs/results/candidate-short.json
python3 deployment/context_graphs/validate.py compare \
  --reference deployment/batch_decode/baseline-eager-20261212/client-results.json \
  --candidate deployment/context_graphs/results/candidate-short.json \
  --output deployment/context_graphs/results/short-comparison.json
```

The default plan has nine payloads, 199 independent requests, 203776 total input
tokens and 1592 output tokens. `run` rejects plans above 250000 input tokens or
24 cases unless limits are explicitly raised. A failed payload stops the run.
There is no automatic retry, repeat, warmup, profiler, or long benchmark.

For mixed lengths or boundary crossings, supply a JSON array. For example:

```json
[
  {"key": "b1-cross-32k", "lengths": [32765], "output_tokens": 8},
  {"key": "b2-mixed", "lengths": [16384, 32769], "output_tokens": 8},
  {"key": "b3-pad4", "lengths": [1024, 8192, 32769], "output_tokens": 8}
]
```

```bash
python3 deployment/context_graphs/validate.py plan \
  --cases-json deployment/context_graphs/boundary-cases.json \
  --output deployment/context_graphs/plans/boundary.json
```

Each reference document is truncated or repeated as exact token IDs to reach the
requested length. `prompt_indices` optionally selects baseline documents;
otherwise row `i` selects document `i`. Prompts within a case must be distinct.
Use the exact same plan for eager and candidate recordings. The existing 1024
baseline does not prove correctness of newly extended/mixed prompts; those cases
need their own eager reference recording.

Each recording saves input hashes, complete output IDs, first-token and decode
arrival times, the payload ID and derived engine IDs (`cmpl-<payload-id>-<row>`).
Optional Docker logs are read using the payload's wall-clock start/end interval.
The tool parses the runner’s DEBUG records for `QWEN4_CG_SELECT` and requires FULL dispatch on both TP ranks at
the requested batch, including correct upward padding. Observed smaller tail
batches must also use FULL and the correct bucket. A missing dispatch record is
`unproven`. For B1, both ranks must show every decode step in order, with
`short_32k` through length 32768 and `generic_1m` thereafter. A 32766-token
prompt with six samples needs two short steps followed by three generic steps.
Larger batches use `generic_1m`. The `allowed_domains` list can further restrict
the domains accepted for a full batch.

One HTTP payload improves request arrival alignment, but scheduler batches still
require log evidence. Existing dispatch lines lack engine request IDs, so log
association is temporal. Run with the service otherwise idle; external concurrent
traffic can contaminate attribution. A FULL log pass and HTTP completion are
separate from numerical correctness.

`compare` matches identical ordered prompt hashes and batch size, then compares
every generated token and output length, reporting the first mismatch and both
token values for every request. It fails when a case is incomplete, has no unique
matching reference, or differs. This proves generated greedy token equality for
the tested cases. It does not prove that every floating-point logit is identical.

```bash
python3 -m unittest deployment.context_graphs.test_validate -v
```

## Single-Card Operators

`operator_probe.py --plan` is offline. The real probe needs no model weights and
never calls the service. It reuses the public generic LI-v2 operator, production
packing/length preparation and the production GBSA output wrapper. Its compressed
key cache is 64 MiB, shared across requests; long logical page tables reach the
1M address boundary without allocating one full cache per request.

```bash
python3 deployment/context_graphs/operator_probe.py --plan
bash deployment/context_graphs/run_operator_probe.sh --physical-card 8 \
  --capacities 1,4,64 \
  --output /deployment/context_graphs/results/operator-physical8.json
```

The launcher reads `npu-smi` and refuses a busy card. It accepts only physical
3/8/9; it exposes one device to a temporary local-image container, imposes a
120-second timeout, and removes only that container on exit. No image download
or service restart is performed. It reuses existing Torch extension cache to
avoid a cold CANN Python import recompiling many unrelated operators.

Each capacity captures LI and GBSA once, then replays the same graphs for
4096/32768/32769/65536/262144/1048576, mixed lengths, inactive padded rows, and a
return to short contexts. It mutates lengths, positions, queries and page tables
at fixed addresses, comparing packed LI selections and GBSA outputs with freshly
executed eager operators. GBSA is also checked against an independent CPU
sparse-attention oracle (BF16 tolerance 0.02). LI uses the native eager provider
as its reference, not an independent all-key mathematical implementation.

Operator schedules are rebuilt outside the captured core and copied into stable
buffers before replay. This tests the host-prepared-schedule replay contract;
it does not independently validate every metadata-graph producer or whole-model
output. Padded output rows are not part of the model's logical output; active
rows must match while padded request lengths are zero. Inspect the result
`status`, per-case checks, and peak allocated bytes before claiming acceptance.

The first 2026-12-12 attempt used an isolated cache and timed out during CANN
Torch-extension import before running numerical checks. It supplies no numerical
acceptance evidence. The launcher now reuses the existing deployment cache.

The cached run `results/operator-physical8.json` passed all B1 length cases and
the B4 length/mixed cases, then failed its incorrectly constructed padding case:
it copied LI's repeated live query boundaries into GBSA. The production
`input_adapter._prepare_gbsa` uses separate immutable full-width GBSA boundaries.
The corrected probe keeps padded KV lengths at zero and preserves fixed GBSA
boundaries. `results/operator-physical8-fixed-padding.json` passed all 18 B4/B64
cases in 23.44 seconds, with 193.74 MiB peak allocated tensor memory. The maximum
GBSA CPU-oracle absolute error was 0.015625. The failed artifact is retained as
provenance; only its individually recorded successful B1 checks are usable.

The GBSA oracle fixture selects two complete groups plus implicit residual
tokens, including groups at the far end of the logical 1M table. LI independently
selects 512 groups. This probe checks both operators' long-context replay and
addressing, but does not wire the 512 LI results into GBSA or measure full sparse
attention throughput. Whole-model greedy comparisons remain a separate gate.

The opt-in `PairedNPUWorker` diagnostic compares one FULL replay with an eager
forward after restoring the same prepared inputs and complete KV/state backing
storage. FULL graphs use physical padding rows; paired acceptance therefore
compares only the first `num_tokens` logical output rows and retains any padding
differences in `full_*` diagnostic fields.

For ordinary unpadded B1, `"active_rows_only": true` limits KV snapshots to
the mapped K/V, raw indexer, compressed indexer, GDN and PLE writes. The
compressed key is written at 32768 and skipped at 32769. The diagnostic
compares raw bytes so packed integer positions retain their actual bit patterns.
This option cannot detect or restore writes outside the mapped rows. Both
executions share FULL's prepared metadata. Use a separate eager request to
check the metadata preparation path independently.

Current production acceptance (2026-12-12) uses `FULL_DECODE_ONLY`, MTP disabled,
and capture sizes `1,2,4,8,16,24,32,48,64`. There was no separate
`short_32k` graph for B2 or larger in the original design: B1 has the bounded
short graph, while every batch size has a `generic_1m` descriptor. The graph
domain is now part of descriptor lookup and the B1 generic descriptor is
captured with the same long-context metadata ABI as the other generic graphs.

The low-cost live checks recorded B1 `32767` as `short_32k + FULL`, B1 `32769`
as `generic_1m + FULL`, B4 as `generic_1m + FULL` with upward padding, and a
current B4 benchmark matched the eager reference for all four requests and all
eight generated token IDs. The exact artifacts are
`results/b1-32767-current.json`, `results/boundary-current.json`, and
`results/b1-boundary-32768-generic-current.json`, and
`results/b4-benchmark-current-comparison.json`. The old B4 comparison artifact
that reports one token mismatch came from a different scheduler arrival
interleaving; the same service and prompts subsequently matched exactly.

## Chunked Prefill Piecewise

`deployment/start-piecewise-1011.sh` is an opt-in second-stage launcher. It
keeps the decode service configuration unchanged, explicitly enables
`--enable-chunked-prefill`, and captures Piecewise buckets at
128/256/512/768/1024/1536/2048/3072/4096 tokens. It refuses to replace a
running container unless `--start --replace` is supplied. After a dedicated
run, `piecewise_accept.py` checks both TP ranks, exact bucket padding, no eager
reuse, and the supplied pure-prefill redlines; mixed prefill/decode iterations
are reported separately for correctness and scheduling review.
