# MoE tail add

`moe_tail_add(shared_output, fused_output)` computes the final shared/routed
expert sum. `AscendMoERunner._combine_shared_and_routed_output` calls its opaque
custom-op entry when SuperKernel requires the multi-tensor combine path.
The runtime decision avoids specializing the shared dynamic graph to its
initial prefill shape. The existing plain-add path outside SuperKernel stays
unchanged.

For a single BF16 row of 128–4096 features with unit feature strides on the same
NPU, one Vector program loads the two rows, adds in FP32 and rounds the result
to BF16. A power-of-two feature block masks the tail; widths select JIT
variants. Input values and addresses are runtime inputs. Other row counts,
layouts, dtypes, devices or broadcasting cases use the original Foreach sum.
The fake implementation delegates to Foreach to retain its output metadata.

Inputs are read only; the result has new storage. No persistent state,
communication, CPU tensor reads, global configuration or dtype conversion of
stored inputs is introduced. This is a low-intensity Vector operation: one
addition for two BF16 reads and one write, nominally 1/6 FLOP/B. The improvement
comes from reducing launch/core scheduling overhead, not padding or extra FLOPs.

On the local 910B4-1, a 2048-feature row in an isolated static graph took about
8.28us with Foreach versus 4.37us with one Vector program. A small graph with
MatMul before/after the sum took 29.65us versus 19.64us. Both outputs were
bit-identical and SuperKernel optimization succeeded. These are isolated
microbenchmarks, not end-to-end throughput or a claim for all supported devices.
Other devices retain the same mathematical operation and fallback.

Test entry:
`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_moe_tail_add.py`.
It covers the model row, a masked width, strided fallback, prefill fallback and
graph replay after changing both inputs, with exact native-result comparison.
Deployment reproducer and logs: `deployment/optimization/r10-moe-tail/`.
