# prepare_ple_decode_metadata

One Vector kernel writes the state slot and initial-state flag for one unpadded
PLE decode request. The Ascend PLE metadata builder calls this public wrapper
before full model graph replay; prefill, speculative decoding, ReplaySSM, PCP,
larger or padded batches retain the upstream builder.

With prefix caching, the state is `table[0, max((length - 1) // block_size, 0)]`;
without it, column zero is selected. The initial-state flag is
`length > query[1] - query[0]`. This combines native indexing, comparison and
copies into graph-stable output buffers, without caching dynamic values.

| Argument | Contract |
| --- | --- |
| `block_table` | NPU INT32 `[1, columns]`, strided columns supported |
| `seq_lens` | Same NPU, contiguous INT32 `[1]` |
| `query_start_loc` | Same NPU, contiguous INT32 `[2]` |
| `state_indices` | Output: same NPU, contiguous INT32 `[1, 1]` |
| `has_initial_states` | Output: same NPU, BOOL `[1]` |
| `block_size` | Positive tokens per state page |
| `prefix_caching` | Whether lengths select the state page |

The builder owns and retains the output storage. Both outputs are overwritten
on each call. Input lengths and physical slot IDs must describe valid allocated
pages. The wrapper performs no allocation, communication or synchronization.
Only page size, prefix mode and table column stride are compile-time constants;
lengths and slot IDs stay in device tensors and do not cause recompilation.

Reference: upstream `PleShortConvAttentionMetadataBuilder._build_non_spec_metadata`.
Integer and boolean fields require exact equality, including after request-slot
changes, state-page boundaries and model graph replay.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_ple_decode_metadata.py
```

Measured NPU and model performance are recorded in the workspace r21 report.
