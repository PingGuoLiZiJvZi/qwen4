# Direct expert Cube GEMV

`enable_cube_moe=False` selects a native AscendC implementation only when the
existing single-token MoE and contiguous-K weight guards succeed on Ascend910B.
The owner proves AllGather/EP1, valid distinct local expert IDs, ordinary SiLU,
no bias/LoRA/EPLB/remapping/redundancy or input router weighting. Unsupported
cases keep the existing implementation. Multi-row prefill is unchanged.

`get_direct_expert_gemv(device)` constructs a device engine before model graph
capture. `gate_up(source, weight, ids)` returns BF16 `[8,256]` activation and
`down(activation, weight, ids)` returns BF16 `[8,2048]` projection. Inputs are
BF16, logical `[E,K,N]` transpose views of physical `[E,N,K]` weights, 8–256
experts; source is `[1,2048]` or `[8,256]`, and contiguous IDs are INT32/INT64
`[1,8]`. The public projection wrapper rejects incompatible metadata. No CPU
read of IDs, weight copy, input mutation or permutation is performed.

The A operand uses the native CubeFormat::VECTOR GEMV mode, with a transposed
ND B operand. This Cube format is distinct from execution on Vector cores.
One kernel runs on at most 20 Cube cores; each core visits remaining expert/N
tiles in a loop. A single-core output tile covers 256 columns, with physical
base M16/N64/K256. The tiler must accept the fixed split; its return is checked.
Both GEMVs accumulate using the native FP32 accumulation and round to BF16.
The original native SwiGLU and existing weighted combine retain their BF16
boundaries. The physical M tile does not multiply useful FLOPs: useful work
remains 16,777,216 gate/up and 8,388,608 down FLOPs per eight-expert call.

The device engine retains two immutable tilings. Scratch tensors are owned
separately by torch stream identity, so capture and auxiliary streams cannot
race through shared workspace. Resolving `npu_stream` drains earlier torch
host-queue submissions before direct launch, without a device synchronization.
The runtime launch supports ordinary NPU graph capture; no JIT variant is
created by changing tensor contents. Core count is deliberately bounded to
20 for the measured A2 implementation; other supported A2 boards may leave
cores unused. Other hardware retains the old path.

Native source is in `csrc/direct_expert_gemv`. The normal wheel/native build
builds and installs `libdirect_expert_gemv.so` alongside the main extension.
For isolated iteration, configure that directory as a standalone CMake project
with the actual `SOC_VERSION` and `ASCEND_CANN_PACKAGE_PATH`, then copy its
library into `vllm_ascend/`. This local runtime fails clearly if enabled without
the library. Device import is deferred until the owner has loaded weights.

Targeted checks:

```bash
python -m pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/test_direct_expert_gemv.py
```

They compare the full BF16 path with independent batched native matmuls,
including INT32/INT64 expert order/membership, source, weight and probability
changes after capture, and wrong-layout rejection. On Ascend910B4-1, a rotating
256-expert complete-chain microbenchmark measured 38.11→35.23us before wrapper
integration. This is isolated evidence; current production-wrapper and model
results are recorded in the deployment workspace r30 report, and must be used
before claiming end-to-end speedup. GM counters include L2 and are distinct
from physical HBM counters.

The final public wrapper measured 37.83→34.80us. Paired 32-call MemoryAccess
replays measured complete-chain GM traffic 26.654→25.422MB and useful GEMM/GM
0.944→0.990. The actual model measured gate/up including activation at
0.991 and down at 0.988 useful GEMM FLOPs/GM B. Hot 4096/256 output IDs were
identical, with 106.92tps versus the prior single 106.35tps; this small change
does not establish stable request speedup. Full 4096/4096 acceptance remains
outstanding. Only three targeted NPU checks and small profiles were run.
