# Bounded BF16 dense NZ preparation

`bf16_dense_nz_shapes` is a list of `(input_width, output_width)` pairs,
empty by default. It additionally prepares selected two-dimensional BF16 dense
weights in FRACTAL_NZ on Ascend910B during loading. Both dimensions must be
positive multiples of 16. Convolution, explicit conversion skips, scalar gates
and unselected shapes retain their existing behavior. The existing
`weight_nz_mode` policy applies outside this additional selection; this policy
does not change three-dimensional MoE weights or direct expert GEMV layout.

Preparation updates the original parameter's data; it preserves logical shape,
BF16 values, parameter identity and loader attributes. It retains one weight
storage, and does not keep an additional ND copy. Already-private weights are
reused. Forward still uses the original unquantized GEMM implementation for
decode and prefill. Graph capture observes the finalized weight storage.
If the runtime declines private-format allocation, the retained ND layout is
reported accurately instead of claiming that packing succeeded.

Shape selection supports measured projections independently of the global NZ
mode. This workspace selects `(2048,2048)`, `(256,2048)`, `(2048,640)`.
An initial output-width policy also selected a 32-output BA projection; model
profiling found it slower, so it was removed. The 512-output shared-up projection
also remains on its original layout. This is a layout optimization, not
quantization.

On the measured Ascend910B4-1, 512MiB rotating-weight microbenchmarks measured
the 2048→2048 decode projection at 9.54us ND and 7.65us NZ. Shared up/down and
the FP32-output router scope improved slightly. The 2048→6144 projection was
almost unchanged; removing HC's 12 invalid output rows did not materially
improve its existing NZ implementation. Independent custom M=1 prototypes were
slower for router, HC and the 2048 output, so they were not integrated.

Two representative M2048 prefill microbenchmarks measured ND/NZ 215.28/225.97us
for N6144 and 78.89/83.29us for N2048. This records a local prefill tradeoff;
the serving workload must be measured before claiming request-level speedup.
Deployment round r31 contains model throughput and time-profile results.

Targeted device checks:

```bash
python -m pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/test_bf16_dense_nz.py
```

They check the parameter/loader identity, repeated preparation without another
allocation, decode and multi-row graph replay after in-place ND→NZ weight
reload, and eligibility boundaries. Isolated tests enable internal format as
the serving worker does; otherwise torch_npu may legitimately retain ND.
