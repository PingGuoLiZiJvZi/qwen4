# Single-token local BF16 MoE

`enable_single_token_moe` defaults to false. `AscendUnquantizedFusedMoEMethod`
selects direct expert access for a single token shared by eight local experts.
Other inputs retain the existing dispatch/MLP/combine path, including the
independently enabled small down-projection GMM.

## Interface and ownership

`supports_single_token_moe(source, gate_up_weight, down_weight, expert_ids,
probabilities)` checks tensor metadata without host reads of device values.
The owner must prove AllGather/EP=1, all experts local, valid distinct ids, no
EPLB/redundancy/remap, bias, LoRA, activation clamp or input router weighting.
Only ordinary SiLU/SwiGLU is selected. The flag belongs to the unquantized
method, so quantized schemes retain their own dispatch.

Tensor requirements:

| Input | Shape | dtype | Layout |
| --- | --- | --- | --- |
| source | `[1,2048]` | BF16 | contiguous ND |
| gate/up weights | `[E,2048,512]`, `8 <= E <= 256` | BF16 | contiguous ND or contiguous-K transpose view |
| down weights | `[E,256,2048]` | BF16 | contiguous ND or contiguous-K transpose view |
| expert ids | `[1,8]`, distinct ids in `[0,E)` | INT32/INT64 | contiguous ND |
| router probabilities | `[1,8]` | FP32/BF16 | contiguous ND |

All tensors must share an NPU device. No inputs are mutated. Outputs are newly
allocated BF16 tensors. After a successful metadata check, the owner calls:

1. `single_token_moe_gate_up(source, weights, ids)` returns `[8,256]` activation.
2. `single_token_moe_down(activation, weights, ids)` returns `[8,2048]`.
3. `single_token_moe_combine(projected, probabilities)` returns `[1,2048]`.

The original top-k order is retained throughout. The gate/up GEMV broadcasts the
single source row and directly loads each expert weight using the device id.
There is no expanded input copy, count scan or expert-sort/unpermute. Products
accumulate in FP32 and each projection rounds to BF16. Original-layout gate/up
retains native `npu_swiglu`; contiguous-K gate/up fuses activation after an
explicit BF16 projection round-trip. Combine first
rounds probabilities to BF16 as native AllGather unpermutation does, computes
FP32 weighted sums, and stores BF16 output.

The communication method's prepare/finalize and TP reduction remain active.
Dispatch, down-start and combine milestones are recorded at the same stage
boundaries when shared-expert overlap is enabled. With EPLB active the owner
falls back so expert load counts remain available.

### Optional contiguous-K storage

`enable_contiguous_k_moe=False` adds an opt-in storage choice when direct
single-token MoE is enabled. Compatible checkpoint weights remain physically
`[E,N,K]`; `contiguous_k_moe_weight_views` returns logical `[E,K,N]` transpose
views. The owner validates both tensors before installing either view, retaining
the parameter objects, loader attributes and storage addresses. No second
resident weight copy is allocated. Repeated preparation accepts an installed
view without transposing it twice; checkpoint reloading can restore the raw
physical view, fill the same storage, then prepare the logical views again.

The Vector implementation uses `[N_tile,K_tile]` accumulators and reduces along
contiguous K. Fused gate/up uses K512/N8 paired gate/up tiles and down uses
K256/N32. The fused kernel reduces each projection, rounds it to BF16, converts
back to FP32 and evaluates `gate / (1 + exp(-gate)) * up`, then stores BF16.
The projected pair no longer needs a separate global-memory write/read or a
native activation launch. Both projections keep the BF16 boundaries above. The
native multi-row GMM receives the same logical transpose views. LoRA, EPLB,
EP/remapping/redundancy, bias, FUSED_MC2 and forced NZ retain the old storage
path. Runtime expert IDs and probabilities are not changed.

The NPU storage/reload test exercises the fused public wrapper, compares with
the native routed reference and
updates inputs, expert order, probabilities and weight contents after capture.
It asserts parameter identity, pointer identity and loader attributes. A
64-row two-GMM prefill microbenchmark produced identical BF16 output with
the transpose views and comparable latency. The complete rotating-expert
decode microbenchmark initially measured 47.43 us for the original layout and
40.73 us for contiguous K with native SwiGLU and weighted combination. This is
an isolated measurement, not an end-to-end throughput claim; model and GM/HBM
measurements are recorded in the deployment workspace r23 report.

Before activation fusion, four-step model profiling replaced all 80 projection calls per token. The
gate/up task sum fell from 1.123 to 0.875 ms on rank 0 (1.128 to 0.914 ms on
rank 1); down remained about 0.60 ms. However, useful GEMM FLOPs per measured
GM byte fell from 0.981 to 0.936 for gate/up and 0.974 to 0.958 for down.
Narrower output tiles increase program count and repeated small accesses;
GM includes L2 and does not establish physical HBM amplification. The hot
4096/256 request produced identical token IDs but 99.36 tps versus the prior
single measurement of 103.58 tps, so no end-to-end speedup is claimed.

In r24, retaining the same weight storage and down/combine calls, paired
K512/N8 gate/up plus activation measured 37.85 us for the complete chain,
versus 40.74 us for the unfused contiguous-K wrapper. Wider-output pure
projection tiles were slower. A short MemoryAccess replay retained all 128
complete call sequences and measured gate+activation GEMM/GM intensity
0.9374 to 0.9384, with no doubled weight reads. Shorter-K fused tiles improved
this ratio to 0.968/0.983 but were slower; selection uses full-pipeline time.
These isolated results do not establish an end-to-end model speedup.

## Hardware and graph behavior

Measured on Ascend910B4-1: 20 Cube/40 Vector cores, declared 192 KiB UB. The two
original-layout GEMVs use Vector with contiguous 64-column BF16 slices; K tiles are 256 for
shared-input gate/up and 128 for down. The initial narrow gate/up+activation
fusion in r17 doubled GM reads and was rejected. Contiguous-K activation fusion
instead reads along the reduction axis and preserves projection rounding.
No weight quantization, new packing, or
extra resident weight copies are introduced.

Runtime tensor values, ids and probabilities do not specialize JIT kernels.
The declared two projection shapes, broadcast flag and fixed tiles determine
the two GEMV variants. INT32 versus INT64 ids and FP32 versus BF16 probabilities
add dtype variants. Normal model warmup compiles the variants before capture;
there is no additional warmup registry. Dynamic device inputs are read again
on every replay. Prefill/multiple-token shapes use the original path.

## Accuracy and performance evidence

Reference: native `npu_moe_init_routing_v2`, BF16 GMM1, native SwiGLU, BF16 GMM2,
and `npu_moe_token_unpermute` with BF16 probabilities. Operator tests cover both
id dtypes, unequal probabilities, changing expert membership/order and inputs
on graph replay, plus format/dtype/shape fallback. Integration guards cover
EP, bias, activation/clamp, remap/redundancy, router input weighting, LoRA and
EPLB. Run the NPU tests on an isolated device:

```bash
python3 -m pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_single_token_moe.py
```

On the 256-expert rotating-workset static graph microbenchmark, the routed
pipeline through weighted output took 56.10 us for the previous path versus
47.68 us direct. Both expert-weight working sets exceed the declared L2.
Router linear/top-k are excluded from both. Microbenchmark source and raw
samples are in `deployment/optimization/r18-single-token-moe/` in the deployment
workspace; this is not a model throughput claim. Whole-model short-request results are
recorded separately there: 4096-in/256-out at 90.09 tokens/s, TTFT 839.10 ms,
all 256 greedy token ids identical to the deployment baseline. A four-step
device profile confirms 80 GEMVs and 40 weighted combines per token, with
compute coverage 8.865/8.7795 ms on the two ranks (previous 9.231/9.254 ms).
These short measurements do not establish full4096-output throughput.

The one-replay MemoryAccess sample of the actual wrappers measured gate/up
17.065472 MB at 0.9831 useful GEMM FLOPs/GM B, and down 8.572 MB at 0.9787.
These count useful 2MNK only, excluding padding; GM counters are not physical
HBM controller traffic. The earlier narrow fusion's approximately doubled GM
reads are absent. Hardware layout guidance is consistent with
[FlagGems' Ascend memory hierarchy and UB notes](https://flagos-ai.github.io/FlagGems/optimization/ascend/):
Vector computation operates in UB, GM is cached through L2, and live temporaries
and multibuffering must fit within the device's UB budget. These general notes
do not establish the exact bandwidth/capacity of a particular board SKU.
