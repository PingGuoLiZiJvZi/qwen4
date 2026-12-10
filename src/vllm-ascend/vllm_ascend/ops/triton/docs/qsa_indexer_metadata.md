# QSA indexer metadata on Ascend

The production Ascend builder uses upstream
`vllm.models.qwen4_exp.common.qsa_indexer.build_qsa_metadata_triton` unchanged.
Ascend reports `is_arch_support_pdl() == False`; the kernel's CUDA PDL branches
are constexpr-eliminated. The old model adapter forced the Torch fallback at
import time, unnecessarily splitting integer metadata preparation into many
device launches. No kernel override or change to upstream source is needed.

One kernel produces token-to-request indices, logical positions, visible
compressed-block counts and slot mappings. Compressed-cache calls also produce
compression work items. It writes the builder's existing output buffers,
preserving int32 request/count/work fields and int64 positions/slots. Inputs
are current device query starts, sequence lengths, common slots and block
tables. Ring slots exclude null block zero and retain only the current ring
suffix; compressed slots are published only at completed compression groups.
Unmapped padded rows retain the upstream sentinel values. The uncompressed,
non-ring case returns the common slot view directly.

The wrapper, launch geometry and specialization rules remain upstream's:
128 token rows per program, 256 work items, a power-of-two request scan bounded
by configured request capacity. Position and length contents are read on each
launch, without host synchronization. This is integer preparation, so its
optimization removes launches and intermediate memory traffic rather than
adding useful floating-point work.

Local NPU checks compared every output and work buffer exactly against the
upstream Torch implementation: single-token lengths 4096/4097/8192, padded
multi-request rows, a 2048-token prefill chunk and mixed query lengths. Isolated
host submission plus device completion was about 0.15 ms versus 1.6–2.9 ms for
the Torch implementation; this is not an end-to-end throughput claim.
Reproducer and results: `deployment/optimization/r07-qsa-indexer/` in the
deployment workspace.

For an unpadded single request with one token, query starts `[0,1]`, a positive
decode threshold and no PCP context, `AscendQSAIndexerMetadataBuilder` directly
constructs the same one-decode metadata. It avoids CPU `diff`, nonzero filtering
and uniform-length tensor assertions. The same upstream device wrapper still
writes every dynamic field and the same persistent buffers; no sequence length
or page mapping is cached. Raw ring and compressed-cache backends both select
this builder. Other shapes and PCP keep the upstream classification/build path.

The NPU comparison test checks every metadata field against the original
builder, including replay at 4096/4097/8193 with changing physical block tables
and slots. Test entry:

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qsa_indexer_metadata.py
```

## Complete single-token preparation graph

`enable_single_token_metadata_graph=False` adds a Qwen4 model-state option,
independent of the metadata kernel implementation. On an ordinary unpadded
single-request FULL decode, it captures the parent PLE/GDN/QSA metadata builds
and the prepared-input adapter together. Replay skips CPU classification,
metadata object construction and individual device-kernel submission. The
original kernels still rewrite current lengths, physical pages, slots and
state indices. Model floating-point arithmetic is unchanged.

The owner excludes speculation, LoRA, PCP/DCP/DP, KV transfer, RecoverSSM,
model-specific decoder replay and xlite callbacks. Other batch layouts retain
normal preparation and invalidate captured host classification. A subsequent
decode recaptures its host objects. Up to two exact input layouts may own
graphs, allowing alternating worker buffers without capturing every token.
The key includes input storage pointer, offset, shape, stride, dtype/device,
attention state, cache configuration and attention group identity. Input
owners remain alive with their graph. More distinct views use normal builds.

The QSA adapter directly emits preparation while the outer graph is capturing;
it does not replay a nested metadata graph. Model-state `attn_metadata` and
the empty decoder-replay common map are restored on cache hits. Existing
builder buffers remain the outputs consumed by the model graph.

The composed NPU test compares every field from fresh PLE, raw/compressed
QSA, GDN and GBSA scheduling against replay, including 4K/8K page changes,
new physical slots, alternating graphs and request invalidation/recapture:

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_decode_metadata_graph.py
```

An isolated composite build measured about 1225 us versus 99 us per call
including exact input signatures and device completion. This is not pure CPU
time or an end-to-end throughput claim; model results live in workspace r28.
