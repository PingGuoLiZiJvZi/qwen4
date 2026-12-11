// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
using namespace AscendC;

__aicore__ inline void prefetch_task(
    LocalTensor<bfloat16_t> a1, LocalTensor<bfloat16_t> b1,
    GM_ADDR source, GM_ADDR weight, GM_ADDR shared, GM_ADDR ids,
    uint32_t task, uint32_t ids64)
{
    constexpr uint32_t K = 256, N = 2048, NT = 128;
    const uint32_t row = task / (N / NT);
    const uint32_t column = task % (N / NT) * NT;
    const int64_t expert = row == 8 ? 0 : (ids64 ? ((__gm__ int64_t*)ids)[row] : ((__gm__ int32_t*)ids)[row]);
    GlobalTensor<bfloat16_t> a, b;
    a.SetGlobalBuffer((__gm__ bfloat16_t*)source + row * K);
    DataCopyEnhancedParams vector;
    vector.blockMode = BlockMode::BLOCK_MODE_VECTOR;
    DataCopy(a1, a, DataCopyParams{1, K / 16, 0, 0}, vector);
    if (row == 8) {
        b.SetGlobalBuffer((__gm__ bfloat16_t*)shared + column * K);
        Nd2NzParams nd;
        nd.ndNum = 1;
        nd.nValue = NT;
        nd.dValue = K;
        nd.srcNdMatrixStride = 0;
        nd.srcDValue = K;
        nd.dstNzC0Stride = NT;
        nd.dstNzNStride = 1;
        nd.dstNzMatrixStride = 1;
        DataCopy(b1, b, nd);
    } else {
        b.SetGlobalBuffer((__gm__ bfloat16_t*)weight + expert * N * K + column * 16);
        DataCopy(b1, b, DataCopyParams{K / 16, NT, N - NT, 0});
    }
}

extern "C" __global__ __aicore__ void r113_joint_expert_down_nz(
    GM_ADDR source, GM_ADDR weight, GM_ADDR shared, GM_ADDR ids,
    GM_ADDR output, uint32_t ids64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    constexpr uint32_t K = 256, N = 2048, NT = 128;
    constexpr uint32_t TASKS = 9 * (N / NT), B_ELEMS = K * NT;
    LocalTensor<bfloat16_t> a1(TPosition::A1, 0, 2 * K);
    LocalTensor<bfloat16_t> b1(TPosition::B1, 1024, 2 * B_ELEMS);
    LocalTensor<bfloat16_t> a0(TPosition::A2, 0, K);
    LocalTensor<bfloat16_t> b0(TPosition::B2, 0, B_ELEMS);
    LocalTensor<float> c0(TPosition::CO1, 0, 16 * NT);
    const uint32_t core = GetBlockIdx(), cores = GetBlockNum();
    if (core >= TASKS) return;
    for (uint32_t slot = 0; slot < 2; ++slot) {
        const uint32_t task = core + slot * cores;
        if (task < TASKS) {
            prefetch_task(a1[slot * K], b1[slot * B_ELEMS], source, weight, shared, ids, task, ids64);
            SetFlag<HardEvent::MTE2_MTE1>(slot);
        }
    }
    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
    bool first = true;
    uint32_t step = 0;
    for (uint32_t task = core; task < TASKS; task += cores, ++step) {
        const uint32_t slot = step % 2;
        WaitFlag<HardEvent::MTE2_MTE1>(slot);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        LoadData2DParams ap;
        ap.repeatTimes = 1;
        ap.srcStride = 1;
        LoadData(a0, a1[slot * K], ap);
        LoadData2DParams bp;
        bp.repeatTimes = B_ELEMS / 256;
        bp.srcStride = 1;
        LoadData(b0, b1[slot * B_ELEMS], bp);
        SetFlag<HardEvent::MTE1_MTE2>(slot);
        WaitFlag<HardEvent::MTE1_MTE2>(slot);
        if (task + 2 * cores < TASKS) {
            prefetch_task(a1[slot * K], b1[slot * B_ELEMS], source, weight, shared, ids, task + 2 * cores, ids64);
            SetFlag<HardEvent::MTE2_MTE1>(slot);
        }
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
        if (!first) WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        MmadParams mm;
        mm.m = 1;
        mm.n = NT;
        mm.k = K;
        mm.cmatrixInitVal = true;
        Mmad(c0, a0, b0, mm);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        GlobalTensor<bfloat16_t> destination;
        destination.SetGlobalBuffer((__gm__ bfloat16_t*)output + task * NT);
        FixpipeParamsV220 fix(NT, 1, 16, NT, false);
        fix.quantPre = QuantMode_t::F322BF16;
        Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(destination, c0, fix);
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        first = false;
    }
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
    PipeBarrier<PIPE_ALL>();
}
