# Small BF16 grouped GEMV

`try_small_batch_gmm` implements BF16 small-row grouped matrix multiplication
with FP32 products/accumulation and BF16 output. Inputs and weights are read
only. Production dispatch is opt-in via `enable_small_batch_gmm` (default false)
in `AscendUnquantizedFusedMoEMethod.apply_gmm2`.

The measured fast path is a single-token MoE down projection: eight expanded
expert rows, K=256, N=2048, contiguous ND weights, no bias, LoRA or EP mapping,
and all experts local. Other cases retain native GMM. This is full-precision
BF16; reduction ordering can cause small differences from Cube GMM.

Native top-k ids are distinct. A small Vector kernel ranks the current eight
ids and writes their expert-sorted order, matching init-routing's expanded
rows. The ids stay on device and are reread at each graph replay. Generic
count/cumulative group mapping is also implemented for the public wrapper;
counts/ends are bounded by at most eight rows and converted to INT32 before
the scan. Retaining INT64 made the measured mapping about 47.5us; INT32 about
7us. Production uses the faster top-k mapping rather than scanning 256 groups.

The GEMV kernel partitions output columns by 64 and reduction by 128. Each
Vector program reads contiguous weight columns and accumulates in FP32.
The smaller reduction tile avoids oversized live buffers: the installed
Ascend910B4-1 platform describes 192KiB UB, 20 Cube and 40 Vector cores.
No padding of the token dimension is used. Row count, matrix dimensions and
block sizes specialize the JIT; dynamic expert ids do not specialize it.
Eager MoE warmup executes the same wrapper before capture; there is no new
upstream override or global kernel registry. Additional widths retain native
GMM until measured; do not expand the gate based only on theoretical FLOPs.

Microbenchmarks rotate across all 256 experts (256MiB down-projection weights,
above the platform's declared 168MiB L2), avoiding a repeatedly cached 8MiB
expert set. Initial no-profiler native ND/NZ times were 31.4/32.0us versus
14.2us for GEMV alone. With dynamic mapping and static/SuperKernel pipeline,
native GMM1 + SiLU + GMM2 was 56.4us versus 51.5us with Vector GMM2. The first
INT64 mapping version regressed to 95.3us and was rejected.

MemoryAccess counters: native GMM2 8.595MB and 28.42us, Vector GMM2 8.571MB and
14.17us. Using the same 2MNK useful work, effective intensity is 0.976/0.979
FLOPs/B. These are GM counters, not a per-kernel HBM-controller measurement;
padding-inflated execution FLOPs are not counted as useful work. End-to-end
performance is recorded separately in the deployment optimization log.

```bash
python3 -m pytest -q \
  tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_small_batch_gmm.py
```

Tests compare to native BF16 GMM with rtol/atol 0.008 and cover sparse/empty
groups, repeated expert rows, count/cumulative metadata, source/group/top-k
updates during graph replay, and fallback gates. Observed random pipeline
maximum absolute difference was 6.1e-5. Full model greedy ids are checked
separately before selecting the deployment configuration.

Hardware references: [A2/A3 memory capacities](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/compiler/ptoisa/docs/isa/TASSIGN.md)
and [alignment constraints](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/850/opdevg/Ascendcopdevg/atlas_ascendc_10_00048.html).
The local platform ini and benchmark artifacts are saved under
`deployment/optimization/r14-moe-gemv` in the deployment workspace.
