// Build as a separate one-entry image; retain the existing M1 images.
#define QWEN4_GBSA_PROVIDER_OWNED 1
#define R45_BATCH_COMBINE 1
#include "kernel_operator.h"
#include "../qwen4_gbsa/candidate-source/generic_block_sparse_attention_tilingkey.h"
#include "fixed_tiling.h"
namespace NpuArch {}
#include "../qwen4_gbsa/candidate-source/generic_block_sparse_attention_kernel_interface.cpp"
extern "C" __global__ __aicore__ void small_query_gbsa_owned(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR idx, GM_ADDR count, GM_ADDR meta,
    GM_ADDR cu, GM_ADDR lengths, GM_ADDR table, GM_ADDR out, GM_ADDR workspace,
    GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GbsaInferIntfRegularArch22Impl<bfloat16_t, float, float,
        NpuArch::Epilogue::LseMode::NONE, true, true, true>(
        q, k, v, idx, count, meta, cu, nullptr, nullptr, lengths, table,
        out, nullptr, workspace, tiling);
}
