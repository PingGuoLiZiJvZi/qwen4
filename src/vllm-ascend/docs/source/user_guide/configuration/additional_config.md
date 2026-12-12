# Additional Configuration

Additional configuration is a mechanism provided by vLLM to allow plugins to control internal behavior by themselves. VLLM Ascend uses this mechanism to make the project more flexible.

## Migration Guide

Starting from [PR #9064](https://github.com/vllm-project/vllm-ascend/pull/9064), vLLM Ascend is migrating supported environment variables to `--additional-config`.

### Important Notice

- **Current Support**: Both environment variables and `--additional-config` are supported during the transition period
- **Recommendation**: Use `--additional-config` for new deployments and migrate existing configurations
- **Future Plan**: Environment variables will be **removed** in a future release; only `--additional-config` will be supported

## How to use

With either online mode or offline mode, users can use additional configuration. Take Qwen3 as an example:

**Online mode**:

```bash
vllm serve Qwen/Qwen3-8B --additional-config='{"config_key":"config_value"}'
```

**Offline mode**:

```python
from vllm import LLM

LLM(model="Qwen/Qwen3-8B", additional_config={"config_key":"config_value"})
```

### Configuration options

The following table lists additional configuration options available in vLLM Ascend:

| Name                                | Type | Default | Description                                                                                               |
|-------------------------------------|------|---------|-----------------------------------------------------------------------------------------------------------|
| `xlite_graph_config`                | dict | `{}`    | Configuration options for Xlite graph mode                                                                |
| `finegrained_tp_config`             | dict | `{}`    | Configuration options for fine-grained tensor parallelism. See [Fine-Grained Tensor Parallelism](../feature_guide/Fine_grained_TP.md). |
| `ascend_compilation_config`         | dict | `{}`    | Configuration options for Ascend compilation                                                              |
| `ascend_warmup_config`              | dict | `{}`    | Configuration options for startup warmup that overlaps weight loading                                     |
| `sparse_kv_offload_config` | dict | `{}` (offload disabled) | Sparse Decode KV offload. Enable only on D; 950 DT&950PR products are not supported. See [Mooncake V2 with SFA KV Offload](../feature_guide/mooncake_sfa_v2.md#sparse-kv-offload-settings) for the Mooncake configuration and parameter defaults. |
| `eplb_config`                       | dict | `{}`    | Ascend extensions for upstream EPLB. See [Expert Parallelism Load Balancer](../feature_guide/expert_parallelism_load_balancer.md). |
| `scheduler_config`                  | dict | `{}`    | Configuration options for Ascend scheduler extensions, including balance scheduling, recompute scheduling, DyntraLB, ShortRequestFirst, and dynamic chunked pipeline parallel. |
| `refresh`                           | bool | `False` | Whether to refresh global Ascend configuration content. This is usually used by rlhf or UT/E2E test case. |
| `runtime_config_path`               | str  | `None`  | Path to Runtime Guard JSON config. Default: `<cwd>/runtime/config/runtime_config.json`. See [Runtime Guard](../feature_guide/runtime_guard.md). |
| `runtime_config_hot_reload`         | bool | `False` | Enable hot-reload of `runtime_config.json` (startup-only; not a JSON field). |
| `runtime_config`                    | dict | `None`  | Startup overlay merged into runtime config defaults (detectors, dump quota, report flags). |
| `runtime_report_dir`                | str  | `None`  | Override report root directory. Default: `<cwd>/runtime/report`. |
| `runtime_dump_dir`                 | str  | `None`  | Seed KV dump root (`dump.dump_dir`). Default derived from report root. |
| `dump_config`                       | dict | `None`  | Inline msprobe dump configuration. vLLM Ascend will materialize it to a temporary JSON file and pass that file to the debugger. |
| `dump_config_path`                  | str  | `None`  | Configuration file path for msprobe dump (compatible legacy option).                                      |
| `enable_shared_expert_dp`           | bool | `False` | Replicate shared-expert weights across TP ranks and run the shared expert with data parallelism. This option is independent of upstream MoE sequence parallelism; either feature or both can be enabled. It improves performance but consumes more memory. |
| `enable_force_eplb`                 | bool | `False` | Force a deterministic round-robin expert routing to measure the EPLB performance ceiling. **Analysis and profiling only — never enable in production.** It replaces the real MoE router output, so model results and accuracy are invalid. |
| `multistream_overlap_shared_expert` | bool | `False` | Whether to enable multi-stream shared expert. This option only takes effect on MoE models with shared experts. |
| `enable_cpu_binding`                | bool | `True`  | Enables Ascend-native CPU binding on ARM servers. Set to `False` to disable. See [CPU Binding](../feature_guide/cpu_binding.md). |
| `enable_worker_final_gc_freeze` | bool | `False` | Opt in to upstream-style worker static-heap freezing after final compile/warmup. Does not disable GC or change thresholds; new allocations remain normally tracked. Shutdown, model load/reload, weight-update start, config update and sleep unfreeze the owned heap; only another normal warmup refreezes it. Intended for ordinary stable serving, not arbitrary custom model mutations. No latency improvement or GC attribution is implied. |
| `enable_peer_all_reduce` | bool | `False` | Opt-in same-host TP=2 BF16 SUM for contiguous tensors of 1–8192 elements using CANN IPC memory and two Notify handshakes. No quantization. Requires peer-capable devices and sequential collective calls without independent concurrent streams. Other group sizes, groups, dtypes and payloads retain the existing path. Validated on PCIe 910B and CANN 9.3. |
| `enable_small_query_native_peer_sum` | bool | `False` | Use a three-AIV BF16 SUM for captured [3,2048] peer all-reduce on Ascend910B4. Publication, Notify, ring storage and eager/other-shape paths keep the original protocol. |
| `enable_small_batch_gmm` | bool | `False` | Opt-in Vector GEMV for single-token BF16 MoE down projections: eight expert rows, K=256, N=2048, contiguous ND weights, no bias/LoRA/EP remap, and all experts local. Uses current device top-k ids to reconstruct expert-sorted rows. Other cases retain native GMM. Tested on 910B; BF16 inputs/output and FP32 accumulation, no quantization. |
| `enable_single_token_moe` | bool | `False` | Opt-in direct top-k expert access for one BF16 token, eight local experts, H=2048/I=256 and contiguous ND weights. Skips permutation and group-count mapping; retains BF16 projection rounding, native SiLU and TP prepare/finalize. Requires AllGather, EP=1, no bias/LoRA/EPLB, no activation clamp or input router weighting. Other cases retain the existing path, including `enable_small_batch_gmm` when enabled. Validated on 910B. |
| `enable_contiguous_k_moe` | bool | `False` | With `enable_single_token_moe`, keep compatible BF16 expert weights physically `[E,N,K]` and expose logical `[E,K,N]` transpose views. Decode reduces along contiguous K and fuses BF16-rounded gate/up with SwiGLU; native multi-row GMM consumes the same views. Requires EP=1, no bias/LoRA/EPLB/remapping or forced NZ/FUSED_MC2. H=2048/I=256, 8–256 local experts. Retains storage and loader attributes without a second weight copy. |
| `enable_bf16_expert_nz` | bool | `False` | Experimental Ascend910B4 BF16 expert storage for exactly 256 local experts, H2048/I256, TP2/DP1/EP1/PCP1 with no sequence parallelism, bias, LoRA, EPLB, remapping, redundant experts, MC2 or expert offload. Requires the existing single-token/contiguous-K/Cube/joint MoE flags, both native joint projection flags and shared gate fusion. At cold loading, pack physical `[E,N,K]` once to true FRACTAL_NZ (format29) and expose same-storage logical `[E,K,N]` transpose views. The original CANN two-GMM route handles M3 and prefill; `libr113_expert_nz.so` supplies the validated joint M1 compatibility projections. No persistent ND expert mirror or per-token weight conversion is retained. Online checkpoint-format and kernel-format reloads are explicitly rejected before writes; load a new worker for a new checkpoint. Disabled leaves existing ownership and dispatch unchanged. |
| `enable_cube_moe` | bool | `False` | With eligible contiguous-K single-token MoE on Ascend910B, use native Cube GEMV for gate/up and down, preserving BF16 projection and activation boundaries. Requires rebuilding `libdirect_expert_gemv.so`; other layouts and unsupported hardware keep existing paths. Does not change prefill or quantize weights. |
| `enable_hc_up_transposed_nz` | bool | `False` | Ascend910B4 BF16 fixed HC4 up projection K256/N8192: prepare only one transposed up-NZ cache `[256,8192]` and use `torch.mm` in single-row decomposed decode. The ND Linear Parameter/checkpoint and stock multi-row CANN prefill remain unchanged; down-NZ orientation stays original. Supported reloads refill existing NZ storage in place; failed or signature-changing reloads raise instead of silently serving stale captured weights. Fixed per owner before capture; other shapes/devices or `False` retain original up-NZ/`F.linear`. No new native library. |
| `enable_dynamic_draft_vocab_shortlist` | bool | `False` | Experimental fixed per-rank Top2048 draft vocabulary. Requires ordinary greedy K2, draft logits cache disabled, upstream `use_local_argmax_reduction`, TP2/DP1/PP1/PCP1/DCP1, batch1, and the qualified BF16 V248320/H2048 shared ND head. Current target logits choose device seed `cu_num_logits[0]+num_sampled[0]-1`; two drafts reuse immutable-source BF16 rows in private scratch. Changes the draft proposal distribution and may reduce acceptance. Target projection and rejection remain original. A single-card synthetic complete producer/two-head A/B passed; TP collective and whole-model acceptance/throughput are unvalidated. |
| `enable_small_query_hc_nz` | bool | `False` | Experimental BF16 exact three-row HC4/H2048/R256 chain using existing prepared down-NZ and transposed up-NZ caches. Requires `enable_hc_up_transposed_nz`; fixed per owner before capture. Fuses ordinary residual combine/norm and retains every BF16 boundary; M3 reductions remain materialized and never use the single-row peer reader. Other shapes keep the stock runtime route. A fixed complete-chain and HC/router/routed-GMM local A/B passed on Ascend910B4 under the original BF16 tolerance; model output IDs and end-to-end throughput remain unvalidated for this option. |
| `enable_small_query_sparse_expert_groups` | bool | `False` | Experimental Ascend910B4 BF16 M3/H2048, 256 local experts/top8, TP2/DP1 AllGather route. Requires single-token and contiguous-K MoE opt-ins, no MC2/EP/EPLB/LoRA, remapping, redundant experts or quantization. The original native routing API emits sparse `[expert,count]` pairs once; both original grouped matmuls reuse them and skip empty experts, with unchanged weights, SwiGLU and unpermute. Other inputs retain dense counts. A complete HC/router/MoE local fixed A/B saved about 349µs per 40 layers; formal model IDs and throughput remain pending. |
| `enable_independent_moe_unpermute` | bool | `False` | Ascend910B4 NoEP independent B2/B4/B8 BF16 topk8 unpermute. Combines signed INT32 index abs, FP32 probability rounding to BF16 and native expert0-assignment / experts1..7 ordered FP32 Muls+Add into one512-column-per-task launch (8/16/32AIV tasks). Requires TP2, DP/PP/PCP/DCP sizes1, no MTP/EPLB/LoRA, 256local experts, contiguous ND BF16 permuted tokens `[P,2048]` with0<P<=8B, FP32 weights `[B,8]`, and INT32 indices `[8B]`. Preserves BF16 probability/output rounding, zero-probability NaN skip, valid signed index flags and out-of-range upper skip. INT32_MIN is outside the original producer contract. `libindependent_unpermute.so` and persistent overflow initialize/warm up before capture. B1/M3, other topology/dtype/shape/layout and absent engine retain original abs/cast/native route. MoE Tensor return/restore view, native GMM and shared-expert tail are unchanged. |
| `enable_joint_single_token_moe` | bool | `False` | With the existing single-token/contiguous-K/Cube flags and shared gate fusion enabled, jointly schedule eight local routed experts and one TP2-sharded shared expert on Ascend910B (hidden2048, intermediate256 per card). Requires `libjoint_expert_gemv.so`; its engine and tilings load before graph capture. Only the eligible shared module's gate/up and down retain ND during loading, with no per-token conversion or duplicate persistent weights. Runtime guards inside the opaque MoE entry retain fallback for prefill, layouts, quantization, LoRA, expert routing/locality, SP/PCP/DP and multistream execution. Routed BF16 combine precedes the original shared gate/tail and TP reduction. |
| `enable_native_single_token_moe_tail_fusion` | bool | `False` | Experimental fixed BF16 joint single-token tail on Ascend910B4: combine eight routed expert rows and gate/add shared row in one 8-AIV kernel. Requires joint MoE, shared gate fusion, TP2/DP1/EP1/PCP1, no SP/LoRA/quantization/output transform, scale1 and an identity AllGather finalizer. Explicit gate/sigmoid BF16 materialization matches the original CANN reference but changes the current Triton scalar rounding behavior. Only local-tail samples measured; target request validation is still required. Original two-tail fallback and final TP reduction remain unchanged. Requires independent libqwen4_moe_complete_tail.so. |
| `enable_single_token_moe_down_gemv` | bool | `False` | On Ascend910B4, replace only the eligible joint single-token MoE down projection with a fixed native BF16 GEMV. Requires `enable_joint_single_token_moe` and a rebuilt `libjoint_expert_gemv.so`; gate/up, SwiGLU, routed combine and shared gating keep their original behavior. Uses the existing contiguous-K ND weight storage without conversion or duplicate persistent weights. Other devices, shapes, formats and layouts retain the SDK projection; `False` retains the SDK down projection; the gate/up switch is independent. Dynamic expert IDs and activations remain device inputs in graph replay. |
| `enable_single_token_moe_gate_gemv` | bool | `False` | On Ascend910B4, replace the eligible joint single-token BF16 gate/up projection (K=2048, N=512; eight routed experts plus one shared expert) with a fixed native GEMV. Requires `enable_joint_single_token_moe` and rebuilt `libjoint_expert_gemv.so`; independent of `enable_single_token_moe_down_gemv`. Retains contiguous-K ND weights, BF16 projection materialization before original SwiGLU, device-read dynamic expert IDs and SDK fallback for other metadata/devices. Engine/ABI initialization occurs during weight loading; unsupported shapes/layouts retain the SDK projection. |
| `enable_single_token_rope_prepare` | bool | `False` | On Ascend910B4, prepare one unpadded request with one or three tokens through the ordered TorchNPU Tensor queue. Preserve the original three-axis INT64 positions owner, dynamic prefill/delta/slot metadata, and original fallback for other layouts. Requires `libsmall_query_queue_bridge.so`, `libsingle_token_rope.so` with v2/v3 entries, and `libsmall_query_draft_gather.so` beside the package; initialized before capture. |
| `enable_native_single_token_gdn_full_chain` | bool | `False` | Ascend910B4 ordinary BF16 single-token GDN conv + recurrent delta rule + sigmoid-gated RMSNorm in one native Vector kernel. Requires output_gate_type=`sigmoid` and rebuilt `libqwen4_gdn_sigmoid_packed_chain.so`; eligible packed one-row QKVZ/BA use zero-copy views, and the native idle branch zeroes the entire result without changing state. Native guard rejection executes the original prepare/zero path; the independent legacy sigmoid library remains available for materialized-input controls; SiLU/swish output gates retain the original path, local Q/K heads8, V heads16 and head dimension128. Dynamic INT32 state slots and device actual sequence lengths remain live, including idle zero-output replay without cache writes; padded shared-slab cache row strides are supported. Prefill, speculation, checkpoints, incompatible layouts/dtypes and unsupported parallelism retain the original path. |
| `enable_single_token_ngram_prepare` | bool | `False` | Ascend910B4 exact single-token PLE n-gram context gathering and INT64 hash preparation (ngram order 3, heads per order 8, up to four graph request slots). Requires rebuilt `libsingle_token_ngram.so`; model-state initialization loads and warms it before capture and fails clearly if missing. Context/input/history/starts/lengths are INT32; mapping/hash parameters/output are INT64. Live request/rollback/EOS remain device data; other layouts and multi-token requests retain existing kernels. |
| `bf16_dense_nz_shapes` | list of `(input, output)` pairs | `[]` | Additionally prepack selected BF16 2D dense weight shapes to NZ on Ascend910B. Dimensions must be positive multiples of 16; an empty list disables this additional policy. Respects convolution/explicit conversion skips and leaves the existing `weight_nz_mode` policy outside the selected shapes. Does not change 3D MoE storage. Selected unquantized BF16 vocabulary heads also use this explicit `(K,N)` list on Ascend910B: prepare the original Parameter storage before target capture and MTP sharing; tied embedding storage and dynamic draft shortlist are incompatible. |
| `enable_shared_expert_gate_fusion` | bool | `False` | Opt-in BF16 shared-gate dot/sigmoid/multiply plus local routed addition for H=2048, one token and an ordinary bias-free unquantized gate. Allows matching unreduced TP partials in non-SP AllGather to join before the runner's original single TP SUM. No routed scaling/output transform or hidden padding. Other gate tensors retain registered gate/add execution; other reduction topologies retain the original runner. |
| `enable_small_query_shared_gate_tail` | bool | `False` | Ascend910B4 exact three-row BF16 H2048 shared expert output consumer. Requires shared gate fusion, TP2/DP1/EP1/PCP1, no sequence parallelism or shared multistream, and an ordinary bias-free unquantized gate without LoRA or FP32-precast weights. Fuses gate projection, BF16 sigmoid, BF16 shared multiplication and local routed addition; the original routed unpermute, shared MLP and final TP SUM remain in their existing positions. Other shapes/layouts keep original dispatch. Initializes `libm3_shared_gate_tail.so` once before capture. One complete 40-layer local A/B saved about509µs with every tested output bit exact; model validation remains pending. |
| `enable_small_query_fused_embedding` | bool | `False` | Fuse standard TP2 unquantized BF16 masked embedding for 1/3 rows and hidden size 2048 on Ascend910B4; keep the original weight owner and TP SUM. Other shapes, added vocabulary, LoRA, quantization and parallel layouts use the original path. |
| `enable_single_token_indexer` | bool | `False` | Opt-in single-request QSA decode scoring with four BF16/128 query heads and one shared paged BF16 key head, page size 32, compression ratio 4 and top-512 groups. Reuses keys across heads before native top-k and existing index packing. Maximum model length 32768; other shapes, formats, PCP and multi-token prefill retain LI-v2. |
| `enable_native_gbsa` | bool | `False` | Fixed one-token BF16 GBSA on Ascend910B4: Q[1,8,256], GQA8, 512 sparse groups of four raw tokens, paged128 interleaved K/V with stride0=65536 BF16 elements, FP32 softmax/rescale. Provider metadata, selected IDs, visible lengths and page tables stay dynamic. Requires rebuilt `libqwen4_gbsa.so`; unsupported tensor layouts use the existing CANN provider. One 127075840-byte retained workspace per execution stream; first buffer prepared before capture. |
| `enable_b8_gbsa_fd16` | bool | `False` | Opt-in Ascend910B4 ordinary independent physical-B8 q1 BF16 GBSA scheduling with MTP disabled, TP2 and PCP/DCP/DP/PP=1; no LoRA, connector, quantization, EP/EPLB, flashcomm1 or sparse KV offload. Requires FULL_DECODE_ONLY, Q8/KV1/D256, top2048/compress4, the original `(8,8195)` 1M page-table geometry, and qualified original CANN provider/consumer binary hashes. Replaces only the original once-per-shared-signature persistent metadata copy; retains the original metadata producer identity and original GBSA consumer, without registering trusted provider ownership. Requires rebuilt `libqwen4_batch_fd_schedule.so`, loaded before capture. Every replay validates the original schema/FD-off signature, all eight counts=512, device lengths2048..1048576 and cu_q=[0..8]; short/inactive/padded rows, unknown signatures, B1/B2/B4/M3 and unsupported configurations/layouts retain the original copy/path. Actual length is not host-limited to4K/32K. Uses16 active FD partials (two contiguous slots per request) inside the existing capacity24 workspace; persistent KV/SSM storage, partial O/LSE dtype, stride and allocation remain unchanged. FD reduction order changes; isolated BF16 tolerance passed, but bitwise/token equivalence and whole-model benefit are not promised. |
| `enable_small_query_native_gbsa` | bool | `False` | Requires `enable_native_gbsa` and `enable_provider_owned_gbsa_schedule`. Exact three-row BF16 GBSA on Ascend910B4, Q[3,8,256], sparse[1,3,512], count[1,3], one request, original-provider-owned metadata. Retains original provider preparation, dynamic sparse IDs/counts, lengths/page tables, FP32 softmax/rescale and FD schedule. Unowned/mismatched inputs use original CANN. Requires `libsmall_query_gbsa_provider_owned.so`, loaded before capture; reuses the existing per-stream 127075840-byte workspace. |
| `enable_provider_owned_gbsa_schedule` | bool | `False` | With `enable_native_gbsa`, use header-only schedule validation for the exact original-provider output retained by the ordinary one-request decode adapter. No template bank, selector or Lightning metadata changes. Retains full validation for unowned/mismatched metadata; requires `libqwen4_gbsa_provider_owned.so`. |
| `enable_native_qsa` | bool | `False` | Ascend910B AOT BF16 QSA decode pack (1×512 groups to 1×515 INT32), four-head paged scoring and exact sqrt/div norm+64-wide MRoPE (one token, 128-wide BF16 heads). Requires rebuilt `libqwen4_decode_kernels.so`; model initialization loads and warms it before graph capture and fails clearly if missing. Persistent gather indices are allocated once per device. Unsupported layouts and fused K/V packing retain existing kernels; no quantization or frozen lengths/page tables. Scoring still requires the existing eligible single-token indexer path. |
| `enable_small_query_indexer_prepare` | bool | `False` | Ascend910B4 BF16 three-row indexer preparation from the original contiguous 3×640 projection: query norm/MRoPE, ratio-four compressed-key norm/MRoPE and packed raw K/INT64 xyz store. Requires `libm3_li_prepare.so`, initialized before capture, four query heads, one key head, width128, NeoX interleaved [11,11,10], rotary64, an eight-row packed raw ring and 32-row compressed pages. Only one unpadded three-token request with INT64 positions/logical/slots and INT32 request/starts/table is eligible. Live positions, pages, sequence growth and rollback remain device inputs. Unsupported dtypes/layouts, PCP, saved-topk steps and already-prepared projections retain the original path. The original projection, CANN LI scores/TopK, selection tail and GBSA remain in place; no second weight/KV copy. |
| `enable_native_qsa_main` | bool | `False` | Ascend910B4 one-token BF16 main Q/K Gemma normalization and MRoPE from an existing QKV projection output. Supports local Q8/K1, head256/rotary64, NeoX interleaved [11,11,10] and INT64 strided three-axis positions. Preserves BF16 norm output; requires rebuilt `libqwen4_main_prepare.so`. Other metadata uses the original preparation path. Does not replace the projection GEMV. |
| `enable_single_token_joint_gdn_input_projection` | bool | `False` | Ascend910B4 BF16 no-MTP TP2 B1 GDN input projections share one native launch, retaining the original NZ main weight and ND BA weight owners. Other batches and unsupported owners use their original module calls. Requires libqwen4_gdn_input_pair_21.so. |
| `enable_b8_shared_gate_tail_32tasks` | bool | `False` | Ascend910B4 physical B8 shared-expert gate/tail uses 32 independent 512-column tasks. Requires enable_shared_expert_gate_fusion and enable_small_query_shared_gate_tail. Other batches retain their existing provider. Requires libqwen4_b8_shared_gate_tail_32.so. |
| `enable_small_query_native_indexer_norm` | bool | `False` | Ascend910B4 BF16 ordinary independent B2/B4/B8 indexer RMSNorm+MRoPE uses the retained native M1 arithmetic with per-row input and position strides. Requires enable_native_qsa; speculative and unsupported parallel configurations retain the previous path. Does not change LI scores, TopK or 1M context support. Rare inherited BF16 differences from the Triton reduction remain documented. Requires libqwen4_indexer_norm_rows.so. |
| `enable_small_query_native_qsa_main` | bool | `False` | Ascend910B4 BF16 independent B2/B4/B8 main Q/K preparation using the retained native M1 arithmetic body. Requires Q8/K1, head256/rotary64, NeoX interleaved [11,11,10], equal norm epsilon, dense QKV `[B,4608]`, and live INT64 `[3,B]` positions with positive axis/token strides. Requires no MTP and PCP/DCP/PP/DP sizes of one; B1 and M3 retain their original entries. Requires rebuilt `libqwen4_independent_batch_main_prepare.so`; invalid runtime tensor metadata uses the original CANN preparation. Position values retain the original rotary-cache indexing contract. Exact equality is against the deployed M1 body; rare existing BF16 differences from batched CANN norm remain documented. Does not replace projection, attention, indexer or KV stores. |
| `enable_native_qsa_selection` | bool | `False` | Ascend910B4 M1 QSA TopK512 + compact/tail + ascending GBSA row preparation. Requires `enable_native_qsa`, eligible single-token indexer and `libqwen4_qsa_selection.so` initialized before capture. Current max_seq_len must be32768; visible groups are read dynamically on device, with sort widths512–8192. Only the normal request-layout/non-PCP/non-skip-topk transaction passes prepared sparse/count directly to GBSA; all other cases retain the existing chain. No cache update or QSA score mathematics is reordered. |
| `enable_small_query_selection_tail` | bool | `False` | Opt in to fused integer pack and GBSA row preparation for an Ascend910B4 BF16 three-row QSA selection, retaining the original CANN LI scores/TopK. Only the ordinary single-request layout, 512 groups, compression ratio 4, max sequence length 32768, contiguous INT32 groups/sequence lengths, signed INT32/INT64 positions and request IDs, and wide INT32 output are eligible. Initializes `libsmall_query_selection_tail.so` and immutable labels before capture. Sparse/count outputs belong to the same selection call; PCP, skip-topk, other row counts or unsupported layouts retain existing dispatch. Independent from the M1 selector and metadata/embedding graph flags. |
| `enable_independent_qsa_selection_tail` | bool | `False` | Ascend910B4 ordinary independent q1 B2/B4/B8 integer pack plus request-layout GBSA rows, after unchanged CANN LI/TopK. Requires no MTP, PCP/DCP/PP/DP sizes one, BF16 Q4×128, INT32 groups `[B,512]` and lengths `[B]`, signed INT32/INT64 positions/request IDs, ratio4, and original same-call prepared GBSA metadata/cuQ. Supports original max sequence length through1048576; no8192-score bound. Loads `libqsa_independent_selection_tail.so` and immutable labels before capture. Returns `(1,B,512)` sparse and `(1,B)` counts only to the same invocation. Missing layouts/metadata, PCP, mixed prefill, skip-topk and other row counts retain the original route; M1/M3 guards and cache stores are unchanged. |
| `enable_single_token_dense_gemv` | bool | `False` | Fixed BF16 single-token K=2048, N=6144 dense projection on Ascend910B4; prepare selected weights in NZ during loading and use the measured native GEMV. Other shapes and prefill retain existing paths. Requires rebuilt `libdirect_dense_gemv.so`. |
| `enable_single_token_balanced_dense_gemv` | bool | `False` | Opt in to the balanced 20-Cube K96 BF16 projection for one row with K=2048/N=6144 on Ascend910B4. Reuses the sole loading-time NZ weight without another resident copy; other shapes, layouts, dtypes and prefill keep existing linear paths. Takes precedence over `enable_single_token_dense_gemv` only when eligible. Requires rebuilt `libsingle_token_balanced_dense_gemv.so`. |
| `enable_small_query_dense_gemm` | bool | `False` | Measured BF16 M=3, K=2048/N=6144 projection on Ascend910B4 using the sole loading-time NZ weight. Only contiguous 2D three-row inputs, bias-free BF16 and the validated NZ layout are eligible; M=1/2/4, other shapes, dtypes, layouts and bias retain existing linear dispatch. No per-step weight conversion or second resident copy. Requires `libdense_small_query.so`; independent from the M1 flag. |
| `enable_single_token_metadata_graph` | bool | `False` | Opt-in complete Qwen4 metadata preparation graph for an ordinary unpadded single-request decode suffix. Requires FULL_DECODE_ONLY, no speculation/LoRA/PCP/DCP/DP/KV transfer/RecoverSSM/decoder replay. Original builders rewrite dynamic GPU lengths, pages and slots on every replay; exact input views select capture, other layouts invalidate host classification and retain normal preparation. At most two distinct input layouts are captured. No model arithmetic changes. |
| `enable_small_query_metadata_graph` | bool | `False` | Replay original Qwen4 LI/GBSA metadata preparation for one unpadded uniform decode request with 2–4 query rows, including MTP verification. Keeps dynamic device lengths/positions and the original providers/full validator; exact retained input views and fixed geometry select capture. Replaced storage, prompt/mixed/PCP/idle or unsupported layouts retain normal preparation. Does not capture parent builders or SSM state updates. |
| `enable_speculative_metadata_graph` | bool | `False` | Fixed single-request MTP K=2 target M3 complete parent and QSA metadata preparation. Stages each current request mapping, then replays the original accepted-count gather, aligned state and descriptor updates plus original LI/GBSA providers. Requires FULL decode, no padding/CP/PP/DP/LoRA/connectors/offload/replay SSM; unknown builders, changed source storage, prefill/idle and draft retain ordinary preparation. Does not move state commit/copy or cache accepted values. |
| `enable_greedy_speculative_resampling` | bool | `False` | In speculative resampling, branch on each request's live device temperature. Greedy bonus rows select the existing block argmax; greedy rejection preserves the argmax already written by verification, and both advance the sampled count. Skips categorical RNG and probability scans for those greedy rows. Mixed/random requests retain the original random body, seed/position domains and residual semantics; the vocabulary scan kernel is unchanged. No host temperature read or assumption of an entirely greedy batch. |
| `enable_small_query_gbsa_metadata_templates` | bool | `False` | Requires complete speculative metadata graphs and native/provider-owned/small-query GBSA. Before exact one-request K2 target M3 graph capture, initialize one fixed consumer and a separate joint producer owner. The original provider handles short contexts; a completed CPU prefill prefix of at least 2050 tokens admits four pinned schedules selected from current visible residues. Both producers update the same consumer addresses and key, preserving the original 20 AIC/22 partial attention math. Producer graph keys remain mode specific. Unsupported capture geometry retains the original chain; a changed consumer lease or M3 replay geometry raises before replay. Loads the 16 KiB immutable bank and AOT selector before capture. No LI or M1 changes. |
| `enable_single_token_gbsa_metadata_templates` | bool | `False` | Requires `enable_native_gbsa`. On Ascend910B4 TP2/non-PCP/non-DCP K2 MTP index-sharing, replace only one-request M1 saved-selection GBSA metadata with pinned original-provider templates. Reads the original per-row producer's effective visible length and actual sparse count, retaining full metadata validation and attention math. The immutable 8.016 MiB bank, provider fingerprint, and AOT selector initialize before capture; unsupported provider/layout/context uses the original metadata call. No LI or M3 schedule changes and no trusted original-provider binding for templates. |
| `enable_small_query_draft_gather` | bool | `False` | Exact M1/M3 gather through the official function dispatcher and ordered TorchNPU Tensor queue on Ascend910B4. Supports contiguous token INT32, positions/indices INT64, signed mapping INT32/INT64 and local/prefill INT32 vectors. Reads live slots and positions; preserves placeholder token -1 and original consumer math. Loads and warms the three small-query bridge libraries before capture; unsupported metadata and disabled or uninitialized owners retain the original gather. |
| `enable_native_single_token_qsa_metadata` | bool | `False` | Ascend910B4 exact integer metadata for the existing single-request, single-token, non-PCP QSA builder shortcut. Requires `libsingle_qsa_metadata.so`; builder initialization loads and warms the AOT entry before capture. Rewrites existing raw/compressed buffers from live device query starts, lengths, pages and signed INT32/INT64 common slots using the versioned native ABI; raw/compressed output positions/slots remain INT64, while the no-ring ratio1 path preserves its common-slot alias dtype. Host mapped-token count retains the original graph semantics. Unsupported metadata, empty tables and compiler/fake inputs keep the original path. |
| `enable_embedding_graph` | bool | `False` | Capture Qwen4 MRV2 single-token decode embedding lookup/masking/TP reduction and output copy as one preparation graph. Fixed staging avoids recaptures when input views change; replaced weight storage falls back eagerly. Requires FULL_DECODE_ONLY, no LoRA, fine-grained embedding TP, PCP/DCP, draft tokens or prompt embeddings. Prefill/encoder-input batches retain the existing path. |
| `enable_small_query_embedding_graph` | bool | `False` | Capture Qwen4 MTP target text embedding preparation for one unpadded uniform request with 2–4 query rows. Each width owns fixed staging/output storage and the existing TP collective; token IDs are copied afresh on every replay. Requires FULL_DECODE_ONLY, PP/DP/PCP/DCP=1, no LoRA, fine-grained embedding TP, media inputs or prompt embeddings. Draft embedding stays in its existing draft model graph. Replaced weight storage uses the existing eager fallback without recapture; prompt, idle and other batch layouts use normal preparation. |
| `pa_shape_list`                     | list | `[]`    | The custom shape list of page attention ops.                                                              |
| `enable_kv_nz`                      | bool | `False` | Whether to enable KV cache NZ layout. This option only takes effect on models using MLA (e.g., DeepSeek).                                      |
| `kv_pool_range_debug`               | bool | `False` | Emit JSON audit logs for KV pool whole-key operations, per-layer ranges, and commits. Use instead of the legacy `VLLM_ASCEND_KVPOOL_RANGE_DEBUG` environment variable; keep disabled during normal operation to avoid per-layer logging overhead. |
| `mc2_comm_alg`                      | str  | `""`    | set dispatch/combine op's `comm_alg` param, only supports `""/"fullmesh"/"hierarchy"/"fullmesh_v2"`. `"hierarchy"` is supported by A2/A3/A5, and `"fullmesh_v2"` is only supported by A3 now. For `"hierarchy"`, keep fused MC2 disabled (the default). |
| `enable_prefill_mc2`                | bool | `False` | Whether to reserve mc2_token_capacity for prefill batches. When enabled, `max_num_batched_tokens` is used to calculate the mc2_token_capacity instead of the decode-only capacity. In this scenario, the recommended maximum value of `max_num_batched_tokens` is `tp_size * 512`. This is a temporary switch; once MC2 operators are complete for all scenarios, this switch will be removed and MC2 will be enabled by default. |
| `mega_moe_max_tokens`               | int  | `65536` | Reference per-rank token capacity after dispatch in the fused MC2/MegaMoe path. It is passed as `dispatch_ffn_combine`'s `max_output_size` and CANN MegaMoe buffer's `max_recv_token_num`. If a rank's actual MoE load exceeds this value, precision degradation may occur. The absolute safe upper bound is `num_max_tokens_per_rank * int(self.token_dispatcher.ep_world_size) * min(num_topk, expert_per_rank)`, but using it directly can consume very large device memory. Tune this value based on actual expert load distribution. |
| `msmonitor_use_daemon`              | bool | `False` | Whether to use daemon mode for msmonitor. The legacy `MSMONITOR_USE_DAEMON` environment variable is no longer supported. |
| `enable_mlapo`                      | bool | `True`  | Whether to enable MLAPO (Model Layer-wise Adaptive Parallel Optimization). The legacy `VLLM_ASCEND_ENABLE_MLAPO` environment variable is no longer supported. |
| `mlapo_keep_prefill_weights`        | bool | `False` | When True, keep MLAPO prefill weights on NPU instead of freeing them on kv_consumer (decode-only D) nodes. D nodes have normal local-prefill paths (recompute / fallback / preempt) that crash when the weights are freed (issue #11882). Enable this to trade NPU memory for stability. |
| `weight_nz_mode`                    | int  | `1`     | Weight NZ mode. `0` disables NZ, `1` enables NZ only for quantized weights, and `2` also enables NZ for BF16/FP16 weights when supported. The legacy `VLLM_ASCEND_ENABLE_NZ` environment variable is no longer supported. |
| `fp8_mode`                          | str  | `"mxfp8"` | How a block-wise FP8 checkpoint (`quant_method: "fp8"`) is executed. `"mxfp8"` re-quantizes the weights to MXFP8, one E8M0 scale per 32 elements. `"native"` keeps the checkpoint's float8 weights and their 128x128 block scales for the block-wise FP8 matmul. `"mxfp8"` remains the default because it is currently the faster of the two; both this option and the MXFP8 implementation will be deprecated and removed once the native path is optimized. See [Native FP8 checkpoints](../feature_guide/quantization.md#3-native-fp8-checkpoints-no-quantization-step-needed). |
| `enable_fused_mc2`                  | int  | `0`     | Fused MC2 configuration. `0` disables the fused path, `1` selects dispatch-FFN-combine, and `2` selects CANN MegaMoe when the model and parallel configuration support it. Supported fused modes (`1`, `2`, and `3`) fall back to `0` when the target model or MTP draft uses per-layer SwiGLU limits. On 950 DT&950PR products, SiTU models require a CANN MegaMoe wrapper exposing `activation` and `activation_params`; both SiTU parameters are bound from the MoE configuration during initialization. The legacy `VLLM_ASCEND_ENABLE_FUSED_MC2` environment variable is no longer supported. |
| `enable_transpose_kv_cache_by_block`| bool | `True`  | Whether to enable transpose KV cache by block. The legacy `VLLM_ASCEND_FUSION_OP_TRANSPOSE_KV_CACHE_BY_BLOCK` environment variable is no longer supported. |
| `enable_flashcomm1`                 | bool | `False` | Whether to enable SP MoE. See [Sequence Parallelism](../feature_guide/sequence_parallelism.md). |
| `enable_pcp_o_proj_weight_sharding` | bool | `True` | Whether PCP shards O-projection weights across the PCP group. This option controls SFA-PCP `o_proj` and DSA-PCP two-stage O-projection (`wo_a`/`wo_b`). If the weight method or PCP partition does not support sharding, the option is disabled with a warning. Set it to `false` at server startup to disable sharding. Other attention backends do not use this option. |
| `enable_pcp_embedding_lmhead_weight_sharding` | bool | `True` | Whether PCP shards embedding and LM Head weights across PCP ranks inside each TP shard. This option is enabled by default, takes effect when PCP size is greater than 1, and is incompatible with batch-sharded sampling (`enable_batch_sharded_sampling`) and fine-grained TP for these modules. |
| `rejection_sampler_config`          | dict | `{}`    | Configures entropy verification for speculative decoding. |
| `multistream_dsv4_dsa_overlap`      | bool | `True`  | Whether to enable DSA multi-stream overlap for DeepSeek V4. For PCP batches with global prefill, this option controls overlap of local Q projection with global cache preparation on nonempty query shards. Set it to `false` to run these operations serially.  |
| `rl_config`                        | dict | `{}`    | One-click RL mode configuration. See <a href="#rl_config">rl_config</a> for all fields, the two deployment modes, usage examples, and the migration guide. |
| `combine_quant_mode`                | int  | `0`     | Controls communication quantization for the MC2 combine operation. The default (`0`) lets the runtime select the mode. Set `2`, `3`, or `4` to override the `comm_quant_mode` argument to `torch_npu.npu_moe_distribute_combine_v2`. |
| `expert_offload_config` | dict | `{}` | Single-device MoE expert offload and optional lossy DSpark expert-pool routing. See <a href="#expert_offload_config">expert_offload_config</a>. |
| `npu_op_timeout_seconds`            | int  | `60`    | NPU operator execution timeout in seconds. Must be at least `1`. Derives `HCCL_EXEC_TIMEOUT=T` and `HCCL_EVENT_TIMEOUT=T+1`; only applies with `--enable-fault-tolerance`. See the [HCCL_EVENT_TIMEOUT reference](https://www.hiascend.com/document/detail/zh/Pytorch/latest/apiref/ENV/docs/zh/api/environment_variable/collective_communication/HCCL_EVENT_TIMEOUT.md). |

The details of each configuration option are as follows:

<span id="expert_offload_config"></span>**expert_offload_config**

Single-device expert offload keeps part of the MoE expert weights in CPU memory
and loads selected experts onto the device. It requires ModelRunner V2, compatible
quantized expert layers, and Ascend 950 hardware. Tensor, data, pipeline, expert,
and context parallelism are not supported by this offload path.

| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `enabled` | bool | `false` | Enable expert-weight offload. |
| `num_device_experts` | int or null | `null` | Required when enabled. Resident expert slots per layer; must satisfy `top_k <= num_device_experts < num_experts`. |
| `protected_positions` | int or null | `null` | Leading protected verification positions, including the anchor. Range: `1` through `num_speculative_tokens + 1`. Set together with `suffix_experts` to enable expert-pool routing. |
| `suffix_experts` | int or null | `null` | Candidates contributed by each restricted verification row, from `0` through the supported router's TopK. Each row still selects TopK experts from the shared pool. |

The optional DSpark expert pool is a **lossy optimization**: restricting expert
choices can change generated text and model accuracy. Both routing fields must be
set to enable it; omitting both, or setting both to `null`, keeps native routing.
Setting only one field, setting them with offload disabled, or enabling the pool
without DSpark raises an error.
The pool supports compatible `sqrtsoftplus` routers with the model-specific
TopK, checkpoint-native DSpark, eager drafting, and fixed verification.

```bash
--additional-config '{"expert_offload_config":{"enabled":true,"num_device_experts":84,"protected_positions":2,"suffix_experts":2}}'
```

For P2E2, the anchor and first draft position each contribute TopK experts, while
each later position contributes two candidates. Every verification row selects
TopK experts. In a batch without prefill, real one-token decode requests with no
scheduled drafts also contribute their TopK experts and use the pool computation.
Padding rows never contribute. Any batch containing prefill uses native routing
for the whole batch, since offload already loads all experts for prefill.
Mixed or short verification retains the eager fallback; supported uniform
verification batches can replay a full decode graph. Draft-model execution,
profiling, and incompatible routers use native routing.

For the algorithm, input constraints, and tests, see the
[expert-pool operator document](https://github.com/vllm-project/vllm-ascend/blob/159767fb7d15bdc21002737c459fe35d1fb4535c/vllm_ascend/ops/triton/docs/deepseek_expert_pool.md).

<span id="runtime_guard"></span>**runtime_guard**

Runtime Guard provides online anomaly detection, structured incident reports, and optional native KV cache dump. See the [Runtime Guard](../feature_guide/runtime_guard.md) for usage and the [runtime_config reference](./runtime_config.md) for JSON fields.

| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `runtime_config_path` | str | `None` | Path to `runtime_config.json`. When omitted, vLLM Ascend uses `<cwd>/runtime/config/runtime_config.json` (created with defaults on first start). |
| `runtime_config_hot_reload` | bool | `False` | Enable hot-reload (startup-only; not a JSON field). `false` = static config after startup. |
| `runtime_config` | dict | `None` | Startup overlay: `defaults ← runtime_config`. Bootstrap overwrites the JSON file with this effective config. Hot-reload re-reads the JSON file only. |
| `runtime_report_dir` | str | `None` | Report and KV dump root. Default `<cwd>/runtime/report`. |
| `runtime_dump_dir` | str | `None` | Seed `dump.dump_dir` at startup; JSON hot-reload of `dump.dump_dir` wins afterwards. |

Example (online):

```bash
vllm serve Qwen/Qwen3-8B --additional-config '{
  "runtime_config_path": "/data/runtime/config/runtime_config.json",
  "runtime_config_hot_reload": true,
  "runtime_config": {
    "detector": {
      "token_repeat": { "enabled": true, "on_trigger": ["report", "dump_kv"] }
    },
    "dump": { "auto_max_times": 3 }
  }
}'
```

Design / ops (analysis branch): `docs/source/developer_guide/Design_Documents/runtime_guard_{design,ops}.md`.

**xlite_graph_config**

| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `enabled` | bool | `False` | Whether to enable Xlite graph mode. See [Using XliteGraph](../feature_guide/graph_mode.md#using-xlitegraph) for the supported models, the decode-only vs. full-mode distinction, and examples. |
| `full_mode` | bool | `False` | Token budget sizing for the xlite runtime. Batches are routed by token count: those within the budget run on the xlite runtime, larger ones fall back to the runnable under ACLGraph. By default (`False`), the budget is sized for decode steps (`max_num_seqs × (1 + num_speculative_tokens)`), so prefill and large mixed batches typically fall back. When `True`, the budget is `max_num_batched_tokens`, so xlite handles prefill and decode alike, ACLGraph capture is not used, and `--enforce-eager` is recommended (unless speculative decoding is configured, etc.). Since v0.28.0, routing is by token count instead of the batch attention state. |

**finegrained_tp_config**

| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `oproj_tensor_parallel_size`     | int  | `1` | The custom tensor parallel size of `o_proj`.     |
| `mlp_tensor_parallel_size`       | int  | `1` | The custom tensor parallel size of `mlp`.       |
| `lmhead_tensor_parallel_size`    | int  | `1` | The custom tensor parallel size of `lm_head`.    |
| `embedding_tensor_parallel_size` | int  | `1` | The custom tensor parallel size of `embedding`. |
| `shared_expert_tensor_parallel_size` | int | `1` | Independent shared-expert TP along DP. Requires graph-dispatched PD decode with global TP=PCP=DCP=PP=1. See [shared-expert TP](../feature_guide/Fine_grained_TP.md#shared-expert-fine-grained-tp). |
| `qkv_iproj_tensor_parallel_size`  | int  | `1` | The custom tensor parallel size of QKV input projections. See [QKV IProj preconditions](../feature_guide/Fine_grained_TP.md#preconditions-for-qkv-iproj-tp). |
| `gproj_tensor_parallel_size` | int | `1` | Independent Kimi full-rank output-gate projection TP. Requires the Kimi graph-decode conditions in [QKV IProj preconditions](../feature_guide/Fine_grained_TP.md#preconditions-for-qkv-iproj-tp). |

**ascend_compilation_config**

| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `enable_npugraph_ex`               | bool | `True` | Whether to enable npugraph_ex backend.                                                 |
| `enable_static_kernel` | bool | `False` | Whether to enable static kernel. Suitable for scenarios where shape changes are minimal and some time is available for static kernel compilation. Works under both full-graph and piecewise cudagraph modes. |
| `enable_super_kernel` | bool | Inherits `enable_static_kernel` | Whether to enable Super Kernel optimization. When omitted, it follows `enable_static_kernel`; set it explicitly to override that behavior. Super Kernel requires static kernel. |
| `fuse_norm_quant`  | bool | `True` | Whether to enable fuse_norm_quant pass. |
| `fuse_qknorm_rope` | bool | `True` | Whether to enable fuse_qknorm_rope pass. If Triton is not in the environment, set it to False. |
| `fuse_muls_add` | bool | `True` | Whether to enable fuse_muls_add pass.|
| `enable_prefix_copy_reinplace` | bool | `False` | Opt in to a precise post-AOT prefix publication rewrite in npugraph_ex. Only BF16 contiguous 2048×8192 input buffers with a proven fresh HC source, prefix-only scatter and no other graph users or aliased inputs qualify. Writes only the current prefix into the original buffer, preserving its tail and external aliases; unsupported patterns and backends keep the original graph. Global inplace optimization remains disabled. |

**ascend_warmup_config**

Both warmups run on a background thread during weight loading. The worker waits for them at the end of model loading, before memory profiling and KV cache allocation.

| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `enable_early_kernel_warmup` | bool | `False` | Compile the rejection sampler, penalty, and RMS norm Triton warmup kernels while weights load, so the regular kernel warmup hits the Triton cache. |
| `enable_early_nz_warmup` | bool | `False` | Pay the one-time lazy initialization of the first NZ format cast while weights load. Independent of the quantization scheme. |

**eplb_config**

Accepts `load_collection_phase`, `mode`, `expert_placement_path`, and `stair_config`.
Configure upstream EPLB through `--enable-eplb` and `--eplb-config`. Ascend uses the STAIR policy by
default and moves expert weights asynchronously over HIXL when it is available
on every EPLB rank, falling back to Gloo CPU staging otherwise. Select
`default` or `stair` only through the upstream `--eplb-config.policy` option.
See the
[EPLB tuning suggestions table](../feature_guide/expert_parallelism_load_balancer.md#tuning-suggestions)
for the advanced STAIR fields and their defaults.

| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `load_collection_phase` | str | `"all"` | Select `"all"`, `"prefill"`, or `"decode"` load submission. Only effective with the STAIR policy; a value other than `"all"` requires `--enable-eplb`. Any batch containing a prefill request is classified entirely as prefill. |
| `mode` | str | `"dynamic"` | Select `"dynamic"` or `"static"`. `"dynamic"` runs runtime load collection and asynchronous expert rearrangement; `"static"` loads expert weights directly according to a `version: 1` placement snapshot from `expert_placement_path` without expert rearrangement, skipping runtime load recording unless `log_balancedness=true` (requires `--enable-eplb` and `expert_placement_path`). |
| `expert_placement_path` | str | `None` | JSON file path on global rank 0's host for expert placement snapshots. When `mode="dynamic"`, committed placements are atomically exported whenever a rearranged layout achieves a new lowest observed whole-model peak-to-mean rank-load ratio before the next rearrangement (requires one EP group per PP stage covering all worker ranks). When `mode="static"`, required input snapshot path. Requires `--enable-eplb` and elastic EP disabled. |
| `stair_config` | dict | `{}` | Advanced STAIR policy tuning. See the [EPLB tuning suggestions table](../feature_guide/expert_parallelism_load_balancer.md#tuning-suggestions) for all fields, defaults, and ranges. |

<span id="scheduler_config"></span>**scheduler_config**

The legacy top-level `enable_balance_scheduling`, `recompute_scheduler_enable`, `short_request_first_config` keys remain supported during the migration period, but are deprecated. If both formats provide the same field, the value in `scheduler_config` takes precedence.

!!! warning "Balance scheduling deprecated in v0.33.0"

    Balance scheduling is deprecated as of v0.33.0 and is planned for removal in a future release. Enabling it through either configuration format still activates the feature and emits a startup warning. Moving an enabled value from the legacy key to `scheduler_config` does not remove the feature deprecation. See [RFC #23229](https://github.com/vllm-project/vllm-ascend/issues/23229).

To migrate, merge the following setting into your existing `--additional-config`
object and remove the legacy top-level `enable_balance_scheduling` key:

```json
{"scheduler_config": {"enable_balance_scheduling": false}}
```

This uses the normal scheduler path without the global admission gate. You can
also remove both forms of the option, since the default is `false`.

| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `enable_balance_scheduling` | bool | `False` | **Deprecated as of v0.33.0**; planned for removal in a future release. Enabling balance scheduling emits a startup warning; keep `false` to use the normal scheduler path. See [RFC #23229](https://github.com/vllm-project/vllm-ascend/issues/23229). The legacy `VLLM_ASCEND_BALANCE_SCHEDULING` environment variable is no longer supported. |
| `recompute_scheduler_enable` | bool | `False` | Whether to enable the recompute scheduler. **Only valid on PD-disaggregated D nodes** (`kv_role` is `kv_consumer`). **Do not enable on P nodes or in PD-mixed mode** (no `kv_transfer_config`, `kv_role` is `kv_producer`, or `kv_role` is `kv_both`); startup will fail with a clear error. |
| `short_request_first_config` | dict | `{}` | Configuration options for ShortRequestFirst prefill scheduling on FCFS synchronous or asynchronous, PD-prefill (P), or PD-mixed nodes. |
| `batch_job_sched_config` | dict | `{}` | Configuration options for the batch-job-aware scheduler. See [Batch-Job-Aware Scheduler](../feature_guide/batch_job_aware_scheduler.md) for details. |
| `dyntra_lb_config` | dict | `{}` | Configuration options for DyntraLB load balancing on PD-disaggregated decode nodes. |

**scheduler_config.dyntra_lb_config**

DyntraLB balances decode requests across data-parallel ranks. It is supported only on
PD-disaggregated decode nodes (`kv_role="kv_consumer"`) with `data_parallel_size > 1`.
`dyntra_lb_config.enabled` and `recompute_scheduler_enable` are independent sibling
settings; enabling both selects the combined DyntraLB recompute scheduler.
For deployment requirements, tuning, and diagnostics, see the
[DyntraLB guide](../feature_guide/dyntra_lb.md).

| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `enabled` | bool | `False` | Enable DyntraLB and select a DyntraLB-aware scheduler. |
| `mode` | str | `"dynamic"` | Use `"static"` or `"dynamic"` activation. |
| `start_step` | int | `250` | First completed engine-step snapshot allowed to generate a plan. |
| `end_step` | int | `-1` | Exclusive final snapshot step; `-1` means no upper bound. |
| `bubble_threshold` | float | `5.0` | Minimum maximum-to-average rank-load difference required to modify scheduling. Values greater than or equal to `1` are KV-cache blocks; values below `1` are normalized ratios. |
| `long_req_block_threshold` | int | `700` | In dynamic mode, a newly added request above this block count activates balancing. The default threshold corresponds to approximately 89,600 tokens when `block_size=128`. |
| `dynamic_max_step` | int | `256` | Stop dynamic balancing after this many active steps without another newly added long request. |
| `enable_diagnostics` | bool | `False` | Enable verbose logs for feature validation and debugging only. It is disabled by default and should remain disabled in production. |

**rejection_sampler_config**

Enable Entropy Verify with `enable_entropy_verify=true` and `speculative_config.rejection_sample_method="standard"`. Entropy Verify and upstream `"block"` verification are mutually exclusive. See [Block Verify and Entropy Verify](../feature_guide/speculative_decoding.md#entropy-verify) for usage and sampling semantics.

> **Note**: Entropy verify improves speculative decoding performance (higher acceptance rate, lower latency) at the cost of reduced sampling precision. A larger `posterior_alpha` makes the adjustment more aggressive — it further lowers the acceptance threshold for high-entropy tokens, improving throughput but degrading output quality. Users should tune these parameters based on their specific model weights and application scenario to find the right trade-off between performance and precision.

Setting the legacy `enable_block_verify` flag to `true` fails at startup. To use block verification, set `speculative_config.rejection_sample_method="block"` and leave entropy verification disabled.

| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `enable_entropy_verify` | bool  | `False` | Whether to enable entropy verify mode. Entropy verify adjusts the acceptance threshold based on the entropy of the target distribution — higher entropy (uncertain) tokens get a lower threshold (easier to accept), while lower entropy (confident) tokens get a stricter threshold. |
| `posterior_threshold`   | float | `0.95`  | Upper bound for the entropy-adjusted acceptance threshold. Must be in (0, 1]. The effective threshold is `min(exp(-entropy * posterior_alpha), posterior_threshold)`. |
| `posterior_alpha`       | float | `0.4`   | Scaling factor for entropy in the threshold computation. Must be >= 0. Higher values make the threshold more sensitive to entropy — high-entropy tokens become much easier to accept, improving performance but reducing precision. |

**scheduler_config.short_request_first_config**

ShortRequestFirst is a waiting-queue policy for FCFS synchronous or asynchronous scheduling on prefill and PD-mixed paths. It can be combined with profiling-chunk scheduling, but it does not support batch-job-aware or PD-disaggregated D-node scheduling. See [ShortRequestFirst Prefill Scheduling](../feature_guide/short_request_first.md) for usage, behavior, and tuning guidance.

| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `enabled`                | bool  | `False` | Whether to enable ShortRequestFirst scheduling. |
| `threshold`              | int   | `256`   | Prompt-length threshold (tokens). Requests with `num_prompt_tokens <= threshold` are treated as short prefills and prioritized over long prefills. |
| `long_max_wait_ms`       | float | `0.0`   | Maximum time a long prefill may wait behind short prefills before it can be promoted ahead of them. `0` disables long-request promotion and keeps strict short-request priority. |

**scheduler_config.batch_job_sched_config**

| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `enabled` | bool | `False` | Enable the batch-job-aware scheduler. |
| `max_jobs` | int | `20` | Maximum number of tracked jobs. `0` means unlimited. |
| `reserve_margin_blocks` | int | `2` | Extra block margin added to the KV cache reserve as safety buffer. |
| `reserve_max_blocks` | int | `8` | Maximum number of blocks that can be reserved. |
| `low_available_tokens_threshold` | int | `4096` | Threshold for prioritising long vs short decode jobs. When available tokens > threshold, long decode jobs are prioritised; when ≤ threshold, short decode jobs are prioritised. |
| `short_decode_token_threshold` | int | `32` | Threshold for classifying a job as "short decode". |

<span id="rl_config"></span>**rl_config**

`rl_config` is a one-click RL mode switch. When `enabled` is `true`, it refreshes the global Ascend configuration on every initialization, forces `AscendConfig.weight_nz_mode=0`, sets `VLLM_SERVER_DEV_MODE=1`, and removes the `expandable_segments` entry from `PYTORCH_NPU_ALLOC_CONF` with an informational log. These fixed RL behaviors are not configurable as `rl_config` sub-fields. When `enabled` is `false`, all other sub-fields are ignored.

When RL mode is enabled, its fixed NZ setting takes precedence over the top-level `weight_nz_mode` configuration. `VLLM_BATCH_INVARIANT=1` remains enabled when `rl_config.enable_batch_invariant` is false.

| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `enabled` | bool | `False` | Master switch for RL mode. When `true`, all RL best-practice defaults below are applied. |
| `sleep_mode_extra_cleanup` | bool | `False` | Same-device mode. Enables HCCL process-group release + ACL graph workspace cleanup during sleep, returning more NPU memory to the trainer at the cost of increased wakeup latency. This option is available only under `rl_config`; the former top-level `enable_sleep_mode_extra_cleanup` key has been removed. |
| `enable_training_consistency` | bool | `False` | Both modes. Enables the FA3 attention backend used for training-inference consistency. Requires the `flash_attn_npu_v3` package and does not implicitly enable batch invariance. |
| `enable_batch_invariant` | bool | `False` | Both modes. Provides an additional way to enable batch-invariant deterministic computation: when `true`, sets `VLLM_BATCH_INVARIANT=1` before workers are started. Worker-side batch-invariant initialization then sets `HCCL_DETERMINISTIC=strict` and `LCCL_DETERMINISTIC=1`. When `false`, an existing `VLLM_BATCH_INVARIANT` environment setting is preserved. Requires building vllm-ascend from source with `COMPILE_CUSTOM_KERNELS=1`; RL mode already forces `weight_nz_mode=0`. |

**Deployment modes**

- **Same-device mode** (sleep/wake + IPC weight transfer): the inference engine and trainer share the same NPU card. Use `enable_sleep_mode=True` and optionally `sleep_mode_extra_cleanup=True` for extra memory.
- **Cross-device mode** (pause/resume + HCCL weight transfer): the inference engine and trainer use different NPU cards. Use `--weight-transfer-config '{"backend": "nccl"}'`.

**Example (online, same-device):**

```bash
vllm serve DeepSeek-V4 \
    --enable-sleep-mode \
    --enable-return-routed-experts \
    --weight-transfer-config '{"backend": "ipc"}' \
    --additional-config '{"rl_config": {"enabled": true, "enable_training_consistency": true, "enable_batch_invariant": true, "sleep_mode_extra_cleanup": true}}'
```

**Example (online, cross-device):**

```bash
vllm serve DeepSeek-V4 \
    --weight-transfer-config '{"backend": "nccl"}' \
    --additional-config '{"rl_config": {"enabled": true}}'
```

**Example (offline):**

```python
from vllm import LLM

llm = LLM(
    model="DeepSeek-V4",
    enable_sleep_mode=True,  # same-device mode only
    additional_config={
        "rl_config": {
            "enabled": True,
            "enable_training_consistency": True,
            "enable_batch_invariant": True,
        },
    },
)
```

**Migration guide**

| Before | After |
| ------ | ----- |
| `export VLLM_ASCEND_ENABLE_NZ=0` | `"rl_config": {"enabled": true}` |
| `export VLLM_SERVER_DEV_MODE=1` | `"rl_config": {"enabled": true}` |
| `export VLLM_BATCH_INVARIANT=1` | `"rl_config": {"enabled": true, "enable_batch_invariant": true}` |
| `--attention-backend FLASH_ATTN` for FA3 consistency mode | `"rl_config": {"enabled": true, "enable_training_consistency": true}` |
| top-level `"weight_nz_mode": 0` for RL | `"rl_config": {"enabled": true}` |
| top-level `"enable_sleep_mode_extra_cleanup": true` | `"rl_config": {"enabled": true, "sleep_mode_extra_cleanup": true}` |

### Example

An example of additional configuration is as follows:

```python
{
    "finegrained_tp_config": {
        "oproj_tensor_parallel_size": 8,
        "mlp_tensor_parallel_size": 8,
        "lmhead_tensor_parallel_size": 8,
        "embedding_tensor_parallel_size": 8,
    },
    "enable_kv_nz": False,
    "multistream_overlap_shared_expert": True,
    "rejection_sampler_config": {
        "enable_entropy_verify": True,
        "posterior_threshold": 0.95,
        "posterior_alpha": 0.4,
    },
    "refresh": False
}
```

### KV pipeline parallelism (KVPP)

Set `enable_kvpp: true` in `--additional-config` to distribute persistent KV-cache layers across TP and PCP ranks within the same DP replica and PP stage. The group size is TP × PCP: TP4 + PCP2 uses eight ranks, and TP1 + PCP2 also enables KVPP. DP replicas and PP stages use separate groups.

KVPP supports non-hybrid MLA/SFA models with eager execution or `PIECEWISE` graphs. Full graph modes and DCP are not supported. For `PIECEWISE`, set `--compilation-config '{"cudagraph_mode":"PIECEWISE"}'`; for eager execution, use `--enforce-eager` instead.

KVPP can be combined with `MooncakeConnectorV2` for P/D disaggregation and `AscendStoreConnector` for KV pooling under the connector-specific restrictions in the [KVPP guide](../feature_guide/kvpp.md#kv-transfer-configuration). Enable KVPP only on the prefill node for P/D disaggregation. `MultiConnector` can combine these connectors; each child must satisfy its own type and role requirements.

PCP gathers prefill KV before cache writes. KVPP layer broadcasts restore prior-forward cache contents before attention; the broadcast decision uses the global scheduled batch rather than PCP-local segment offsets.

### Quantized all-reduce

Quantized communication is lossy and may reduce model accuracy; it is not a lossless speedup. The feature is disabled by default. If accuracy degradation is unacceptable, explicitly set `quantized_all_reduce_config.enable=false` or omit `quantized_all_reduce_config` from `--additional-config` on every worker.

Configure `quantized_all_reduce_config` to enable quantized communication for large BF16 inputs. A2 supports INT8; 950DT Products support INT8 and MXFP8. A3 is unsupported.

#### Recommended parameter values

| Parameter | Valid values and default | Recommendation |
| --- | --- | --- |
| `enable` | `true` or `false`; default `false` | Set `true` to enable quantized all-reduce. |
| `quant_dtype` | `"int8"` or `"mxfp8"`; defaults to `"int8"` on A2 and `"mxfp8"` on 950DT Products | Use INT8 on A2 and MXFP8 on 950DT Products. Users of 950DT Products can explicitly select `"int8"`. |
| `min_numel` | Positive integer; default `16777216` | Start with `16777216` (32 MiB BF16) for both INT8 and MXFP8. If enabling quantized communication degrades performance, raise it to `41943040` (80 MiB) or `83886080` (160 MiB) and compare again. |

The threshold counts elements in each rank's original full BF16 tensor. Quantized communication requires `numel >= min_numel`. Use the same configuration on every worker.

#### Supported configurations

- INT8: TP=2 to 8; BF16 inputs with at least two dimensions and a last dimension of at least 64.
- MXFP8: TP=2/4/8; BF16 inputs with at least two dimensions, a last dimension divisible by 64, and a flattened row count divisible by the communication group size.
- TP=1 bypasses communication. Inputs outside the supported tensor conditions use ordinary all-reduce.
- MXFP8 requires matching `torch_npu`/CANN versions providing `torch_npu.npu_dynamic_mx_quant` and `torch_npu.npu_anti_mx_quant`.

#### INT8 example

```json
{
    "quantized_all_reduce_config": {
        "enable": true,
        "quant_dtype": "int8",
        "min_numel": 16777216
    }
}
```

#### MXFP8 example (950DT Products)

Omitting `quant_dtype` selects MXFP8 on 950DT Products:

```json
{
    "quantized_all_reduce_config": {
        "enable": true,
        "min_numel": 16777216
    }
}
```

## GDN internal prefill checkpoints

Enable with `--additional-config '{"gdn_internal_prefill_checkpoints": true}'`.
The option remains disabled by default pending numerical and performance
qualification of the alternate prefill recurrence on supported NPUs.
Requires prefix caching in align mode and vLLM with #60050. The optimization is
experimental. Eligible GDN layers require BF16,
K=V=128, PCP=1 and no ubatching. The upstream all-layer capability check preserves split
prefill when another recurrent layer cannot export checkpoints.
KV transfer configurations and legacy EAGLE/MTP block dropping without
lookahead hashes fall back to existing prefill scheduling: the scheduler and
worker cannot safely assume the same internal checkpoint boundary in these modes.

Checkpoint-bearing prefill uses the existing Triton recurrence instead of the
AscendC FwdH implementation to export only selected FP32 chunk-start states.
Convolution history and recurrent state are written through the shared upstream
checkpoint exporter. Enabled layers use the same Triton recurrence for cold
prefills and cache-hit tails, including tails without a new checkpoint. At an
exported boundary, the cold FP32 accumulator is rounded to the configured SSM
cache dtype before continuing, matching the state restored by a cache hit.
Decode is unchanged. This backend change needs numerical
and performance qualification; skipping a model forward does not guarantee a
net speedup. A persistent FP32 scratch buffer is allocated during profiling, of size
`max_num_seqs * local_value_heads * 128 * 128 * 4` bytes. Eligible layers
with the same VllmConfig, device and state shape share it; ubatching is excluded.
Checkpoint export retains a view of the pre-convolution input; the pinned FLA
convolution allocates its output separately.
Small prefix match units can increase checkpoint traffic.

Validate correctness, quality and performance on the deployment hardware before deploying in production.
