// SPDX-License-Identifier: Apache-2.0
// One fixed extra independent BA task; all original20 main tasks unchanged.
#include "main_body.h"
namespace qwen4_ba_only {
__aicore__ inline void run(GM_ADDR input, GM_ADDR weight, GM_ADDR output) {
    constexpr uint32_t K = 2048, N = 32, BK = 1024;
    LocalTensor<bfloat16_t> a1(TPosition::A1, 0, K);
    LocalTensor<bfloat16_t> b1(TPosition::B1, K * 2, K * N);
    LocalTensor<bfloat16_t> a0(TPosition::A2, 0, BK);
    LocalTensor<bfloat16_t> b0(TPosition::B2, 0, BK * N);
    LocalTensor<float> c0(TPosition::CO1, 0, 16 * N);
    GlobalTensor<bfloat16_t> x, w, y;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input));
    w.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    DataCopyEnhancedParams vector;
    vector.blockMode = BlockMode::BLOCK_MODE_VECTOR;
    DataCopy(a1, x, DataCopyParams{1, K / 16, 0, 0}, vector);
    Nd2NzParams nz;
    nz.ndNum = 1; nz.nValue = N; nz.dValue = K; nz.srcDValue = K;
    nz.dstNzC0Stride = N; nz.dstNzNStride = 1; nz.dstNzMatrixStride = 1;
    DataCopy(b1, w, nz);
    SetFlag<HardEvent::MTE2_MTE1>(0);
    WaitFlag<HardEvent::MTE2_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(0);
#pragma unroll
    for (uint32_t stage = 0; stage < 2; ++stage) {
        WaitFlag<HardEvent::M_MTE1>(0);
        LoadData2DParams ap;
        ap.repeatTimes = BK / 256; ap.srcStride = 1;
        LoadData(a0, a1[stage * BK], ap);
        LoadData2DParams bp;
        bp.repeatTimes = BK * N / 256; bp.srcStride = 1;
        LoadData(b0, b1[stage * BK * N], bp);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        MmadParams mm;
        mm.m = 1; mm.n = N; mm.k = BK; mm.cmatrixInitVal = stage == 0;
        Mmad(c0, a0, b0, mm);
        PipeBarrier<PIPE_M>();
        SetFlag<HardEvent::M_MTE1>(0);
    }
    WaitFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    FixpipeParamsV220 fp(N, 1, 16, N, false);
    fp.quantPre = QuantMode_t::F322BF16;
    Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(y, c0, fp);
    PipeBarrier<PIPE_ALL>();
}
}
extern "C" __global__ __aicore__ void qwen4_gdn_input_pair_21(
    GM_ADDR x, GM_ADDR main_weight, GM_ADDR ba_weight, GM_ADDR main_out, GM_ADDR ba_out) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    const uint32_t block = GetBlockIdx();
    if (block < 20) qwen4_original_main::run(x, main_weight, main_out);
    else if (block == 20) qwen4_ba_only::run(x, ba_weight, ba_out);
}
