# Shared expert BF16 gate and local tail fusion

`enable_shared_expert_gate_fusion` defaults to false. It enables joining matching
unreduced shared/routed TP partials in non-SP AllGather, with EP=1, DP=1 and TP>1.
The runner preserves its original final TP SUM. Routed scaling must be one,
output transforms absent, and the hidden dimension unpadded. Other reduction
states retain the original runner path.

For a one-token H=2048 BF16 gate, `supports_shared_expert_gate_tail` checks four
contiguous ND `[1,2048]` tensors on the same NPU: hidden input, gate weight,
shared partial output and routed partial output. The owner additionally proves
an ordinary bias-free unquantized gate, no FP32 precast and no active LoRA.
Unsupported gate metadata uses the registered gate projection and existing
sigmoid/multiply/add path. Prefill continues through that path.

`shared_expert_gate_tail` reads its inputs and returns a fresh BF16 output.
One Vector program computes the FP32 gate dot, rounds its result to BF16,
computes sigmoid and rounds to BF16, multiplies the shared values and rounds
to BF16, then adds routed values and writes BF16. This preserves the three
native intermediate materializations and performs no communication. The FP32
dot reduction order can differ from native Cube, so accuracy uses the project
BF16 tolerance (rtol/atol 2^-6), including after summing TP partials. FP fusion
is disabled to retain those boundaries. The logical work is about 8192 FLOPs
plus one sigmoid for about 20 KiB tensor traffic, before actual GM counters;
no padding FLOPs are counted as useful work.

The operator has one fixed width specialization. Tensor values/pointers do not
specialize JIT code; normal eager model warmup compiles it before graph capture.
No new weight copies or layouts are introduced. With shared multistream off,
the inputs are already ordered on the calling stream, so the new combined tail
does not add a redundant event. Multistream callers retain the routed-ready
wait before consuming its output.

Reference: BF16 `F.linear` gate, BF16 sigmoid, BF16 gated multiply, and BF16 local
add, followed by the original TP reduction. NPU tests cover the partial-sum
rounding order, input/weight/output changes during graph replay, and unsupported
shape/dtype/format fallback. CPU guards check that reduced/EP/DP/SP/quantized,
scaled/transformed cases do not opt into local-partial fusion.

A complete shared MLP with rotating weights exceeding declared L2 measured
14.64 us before versus 11.89 us with the fused tail. This is a microbenchmark,
not sustained model throughput. Deployment measurements and the exact scripts
are recorded separately in `deployment/optimization/r20-stream-static`.

```bash
python3 -m pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_shared_expert_gate_tail.py
```
