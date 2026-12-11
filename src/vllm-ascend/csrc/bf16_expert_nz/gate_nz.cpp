// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
using namespace AscendC;
namespace {
constexpr uint32_t K = 2048, N = 512, NT = 48, BK = 256;
constexpr uint32_t ROW_TASKS = (N + NT - 1) / NT, TASKS = 9 * ROW_TASKS;
constexpr uint32_t B_ELEMS = K * NT, L0_B_ELEMS = BK * NT;

__aicore__ inline uint32_t task_width(uint32_t task)
{
    return task % ROW_TASKS == ROW_TASKS - 1 ? N - (ROW_TASKS - 1) * NT : NT;
}

__aicore__ inline void prefetch_b(LocalTensor<bfloat16_t> target,
    GM_ADDR weight, GM_ADDR shared, GM_ADDR ids, uint32_t task, uint32_t ids64)
{
    const uint32_t row = task / ROW_TASKS;
    const uint32_t column = task % ROW_TASKS * NT;
    const int64_t expert = row == 8 ? 0 :
        (ids64 ? ((__gm__ int64_t*)ids)[row] : ((__gm__ int32_t*)ids)[row]);
    GlobalTensor<bfloat16_t> b;
    if (row == 8) {
        // The independent shared owner retains its original physical ND layout.
        b.SetGlobalBuffer((__gm__ bfloat16_t*)shared + column * K);
        Nd2NzParams nd;
        nd.ndNum = 1;
        nd.nValue = task_width(task);
        nd.dValue = K;
        nd.srcNdMatrixStride = 0;
        nd.srcDValue = K;
        nd.dstNzC0Stride = task_width(task);
        nd.dstNzNStride = 1;
        nd.dstNzMatrixStride = 1;
        DataCopy(target, b, nd);
    } else {
        // Sole NZ owner is packed from physical [E,N,K].  Each K16 block
        // contains N*16 contiguous elements.  Slice N with the SDK's same
        // NZ2NZ block-copy equation; this produces the old ND2NZ L1 bytes.
        const uint32_t width = task_width(task);
        b.SetGlobalBuffer((__gm__ bfloat16_t*)weight + expert * N * K + column * 16);
        DataCopy(target, b, DataCopyParams{K / 16,
            static_cast<uint16_t>(width), static_cast<uint16_t>(N - width), 0});
    }
}
} // namespace

extern "C" __global__ __aicore__ void r113_joint_expert_gate_nz(
    GM_ADDR source, GM_ADDR weight, GM_ADDR shared, GM_ADDR ids,
    GM_ADDR output, uint32_t ids64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    LocalTensor<bfloat16_t> a1(TPosition::A1, 0, K);
    LocalTensor<bfloat16_t> b1(TPosition::B1, K * 2, 2 * B_ELEMS);
    LocalTensor<bfloat16_t> a0(TPosition::A2, 0, 2 * BK);
    LocalTensor<bfloat16_t> b0(TPosition::B2, 0, 2 * L0_B_ELEMS);
    LocalTensor<float> c0(TPosition::CO1, 0, 16 * NT);
    const uint32_t core = GetBlockIdx(), cores = GetBlockNum();
    if (core >= TASKS) return;
    GlobalTensor<bfloat16_t> a;
    a.SetGlobalBuffer((__gm__ bfloat16_t*)source);
    DataCopyEnhancedParams vector;
    vector.blockMode = BlockMode::BLOCK_MODE_VECTOR;
    DataCopy(a1, a, DataCopyParams{1, K / 16, 0, 0}, vector);
    for (uint32_t slot = 0; slot < 2; ++slot) {
        if (core + slot * cores < TASKS) {
            prefetch_b(b1[slot * B_ELEMS], weight, shared, ids,
                core + slot * cores, ids64);
            SetFlag<HardEvent::MTE2_MTE1>(slot);
        }
    }
    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
    bool first = true;
    uint32_t step = 0;
    for (uint32_t task = core; task < TASKS; task += cores, ++step) {
        const uint32_t slot = step % 2, width = task_width(task);
        WaitFlag<HardEvent::MTE2_MTE1>(slot);
        if (!first) WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        for (uint32_t kt = 0; kt < K / BK; ++kt) {
            const uint32_t l0slot = kt % 2;
            WaitFlag<HardEvent::M_MTE1>(l0slot);
            LoadData2DParams ap;
            ap.repeatTimes = 1;
            ap.srcStride = 1;
            LoadData(a0[l0slot * BK], a1[kt * BK], ap);
            LoadData2DParams bp;
            bp.repeatTimes = width * BK / 256;
            bp.srcStride = 1;
            LoadData(b0[l0slot * L0_B_ELEMS], b1[slot * B_ELEMS + kt * BK * width], bp);
            SetFlag<HardEvent::MTE1_M>(l0slot);
            WaitFlag<HardEvent::MTE1_M>(l0slot);
            if (kt == K / BK - 1 && task + 2 * cores < TASKS) {
                // Protect the L1 reader against the independent MTE2 writer;
                // the MTE1->M dependency above only blocks the M pipeline.
                SetFlag<HardEvent::MTE1_MTE2>(slot);
                WaitFlag<HardEvent::MTE1_MTE2>(slot);
                prefetch_b(b1[slot * B_ELEMS], weight, shared, ids,
                    task + 2 * cores, ids64);
                SetFlag<HardEvent::MTE2_MTE1>(slot);
            }
            MmadParams mm;
            mm.m = 1;
            mm.n = width;
            mm.k = BK;
            mm.cmatrixInitVal = kt == 0;
            Mmad(c0, a0[l0slot * BK], b0[l0slot * L0_B_ELEMS], mm);
            // SDK matmul/stage/compute/mmad_compute.h requires this for
            // (M/16)*(N/16)<10: consecutive K tiles reuse the same L0C.
            PipeBarrier<PIPE_M>();
            SetFlag<HardEvent::M_MTE1>(l0slot);
        }
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        GlobalTensor<bfloat16_t> destination;
        destination.SetGlobalBuffer((__gm__ bfloat16_t*)output +
            task / ROW_TASKS * N + task % ROW_TASKS * NT);
        FixpipeParamsV220 fix(width, 1, 16, width, false);
        fix.quantPre = QuantMode_t::F322BF16;
        Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(destination, c0, fix);
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        first = false;
    }
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
    PipeBarrier<PIPE_ALL>();
}
