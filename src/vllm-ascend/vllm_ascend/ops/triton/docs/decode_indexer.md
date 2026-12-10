# single_token_indexer

## Description

- **Function**: Score paged compressed BF16 keys against four query heads for
  one QSA decode token. Select 512 groups with native top-k, then use the
  existing compact or wide-layout QSA packer.
- **Formula**: `score[j] = sum_h weight[h] * max(dot(q[h], key[j]), 0)`.
  Only `floor(seq_len / 4)` complete compression groups are visible.
- **Algorithm**: Each Vector program loads 32 keys of dimension 128 once,
  computes four FP32 dot/relu/weighted contributions, and stores FP32 scores.
  Invisible score tiles are cleared to `-inf` without executing padded QK.
  `torch.topk` selects 512 score-sorted INT64 group IDs for the existing packer.
  The NPU top-k implementation includes an internal INT32-to-INT64 cast;
  the wrapper adds no further cast.
- **Supported modes**: Single-request decode on Ascend. Real hardware
  measurements use 910B4-1. Other rows/head geometries/formats retain LI-v2.

## Parameters

| Parameter | Role | Contract |
| --- | --- | --- |
| `query` | Input | BF16 contiguous ND `[1, 4, 128]` |
| `cache` | Input | BF16 ND `[pages, 32, 1, 128]`, contiguous tokens/dims; physical page stride may include holes |
| `weights` | Input | FP32 contiguous `[1, 4]` |
| `table` | Input | INT32 `[1, columns]`, contiguous columns, covers the configured maximum length |
| `lengths` | Input | INT32 contiguous `[1]`, original-token sequence length |
| `max_seq_len` | Attribute | Positive model length at most 32768 |
| return | Output | INT64 `[1, 512]`, score-sorted group IDs |

## Constraints

All tensors are on the same NPU. The owner proves a single complete query
suffix and valid allocated block IDs. Dynamic lengths cannot exceed the model
bound. A fixed power-of-two score buffer covers that bound, at least 512
entries. Lengths and page IDs remain device inputs; address/value changes do
not require a new kernel specialization.

The wrapper allocates scores and native top-k outputs, and does not mutate
inputs or synchronize with the host. Graph capture retains these allocations.
The existing packer reads only `min(visible_groups, 512)` selected IDs and
writes `-1` padding/tail positions itself. Raw top-k IDs beyond that valid
prefix are unspecified. Equal-score ordering/selection follows native top-k;
FP32 reduction-order differences relative to LI-v2 are possible.

## Origin and Differences

The baseline is Qwen4 `qsa_select_paged_tokens_lightning_v2` using CANN LI-v2.
This implementation reuses each key across the four heads in Vector local
memory, retaining FP32 scoring rather than rounding the dot to BF16. It
preserves the cache layout, existing packing/tail rules and KV-store caller.
It supports both compact and wide packing profiles.

Selection is opt-in through typed `enable_single_token_indexer=False`.
PCP, multi-row prefill, other head geometries, unsupported formats and longer
model bounds use the existing LI-v2 path.

The custom selector does not consume LI-v2 scheduling metadata. For the opt-in
single-request FULL decode path, preparation defers that native schedule;
the forward adapter obtains it only inside the native branch if the runtime
layout check rejects the custom implementation. Existing prepared native
schedules remain reusable for other layouts. This removes an unused AICPU
metadata launch without caching dynamic schedule contents or removing fallback.

## Test Cases

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/models/qwen4_exp/test_lightning_indexer_v2.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_decode_indexer.py
```

CPU tests cover dispatch/fallback and the packing ABI. NPU tests assert the
new implementation is actually called, compare selected sets and packed
tails with LI-v2 across 4K/8K boundaries and the 32K maximum, change query and
page mappings during graph replay, and check distinct valid IDs for tied
scores. Whole-model greedy token comparison and measured performance are
recorded in the workspace r22 report.
