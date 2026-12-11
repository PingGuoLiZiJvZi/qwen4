#include "kernel_operator.h"
using namespace AscendC;
namespace small_query {
constexpr uint32_t K = 2048;
constexpr uint32_t N = 6144;
constexpr uint32_t CORE_COUNT = 20;
constexpr uint32_t STAGE_K = 96;
constexpr uint32_t STAGES = 22;
constexpr uint32_t L1_SLOTS = 7;
constexpr uint32_t A1_BYTES = 65536;
constexpr uint32_t B_SLOT_BYTES = 61440;
constexpr uint32_t B_SLOT_ELEMENTS = B_SLOT_BYTES / sizeof(bfloat16_t);

__aicore__ inline void prefetch(LocalTensor<bfloat16_t> destination,
                               GlobalTensor<bfloat16_t> weight,
                               uint32_t first_column, uint32_t width,
                               uint32_t stage) {
    const uint32_t k = stage == STAGES - 1 ? 32 : STAGE_K;
    const uint32_t offset = first_column * 16 + stage * STAGE_K * N;
    DataCopy(destination, weight[offset],
             DataCopyParams{static_cast<uint16_t>(k / 16),
                            static_cast<uint16_t>(width),
                            static_cast<uint16_t>(N - width), 0});
}

__aicore__ inline void run(GM_ADDR input, GM_ADDR weight, GM_ADDR output, uint32_t rows) {
    const uint32_t core = GetBlockIdx();
    if (core >= CORE_COUNT || rows < 2 || rows > 4) return;
    const uint32_t width = core < 4 ? 320 : 304;
    const uint32_t first_column = core < 4 ? core * 320 : 1280 + (core - 4) * 304;
    LocalTensor<bfloat16_t> a1(TPosition::A1, 0, A1_BYTES / 2);
    LocalTensor<bfloat16_t> b1(TPosition::B1, A1_BYTES, L1_SLOTS * B_SLOT_ELEMENTS);
    LocalTensor<bfloat16_t> a0(TPosition::A2, 0, 3072);
    LocalTensor<bfloat16_t> b0(TPosition::B2, 0, B_SLOT_ELEMENTS);
    LocalTensor<float> c0(TPosition::CO1, 0, 16 * 320);
    GlobalTensor<bfloat16_t> x, w, y;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input));
    w.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output) + first_column);

    // Ordinary NZ A represents real rows2..4 in a full M16 fractal block.
    // Initialize every padding row before ND2NZ overwrites only the live rows.
    InitConstValue(a1, InitConstValueParams<bfloat16_t>{1, 2048, 0, (bfloat16_t)0});
    PipeBarrier<PIPE_MTE2>();
    Nd2NzParams nz;
    nz.ndNum = 1;
    nz.nValue = rows;
    nz.dValue = K;
    nz.srcDValue = K;
    nz.dstNzC0Stride = 16;
    nz.dstNzNStride = 1;
    nz.dstNzMatrixStride = 1;
    DataCopy(a1, x, nz);
    // One initialization barrier, not a substitute for any per-stage dependency.
    PipeBarrier<PIPE_ALL>();

#pragma unroll
    for (uint32_t stage = 0; stage < L1_SLOTS; ++stage) {
        prefetch(b1[stage * B_SLOT_ELEMENTS], w, first_column, width, stage);
        SetFlag<HardEvent::MTE2_MTE1>(stage);
    }
    SetFlag<HardEvent::M_MTE1>(0);
#pragma unroll
    for (uint32_t stage = 0; stage < STAGES; ++stage) {
        const uint32_t slot = stage % L1_SLOTS;
        const uint32_t k = stage == STAGES - 1 ? 32 : STAGE_K;
        // One L0B: the previous MAC must finish before MTE1 can overwrite it.
        WaitFlag<HardEvent::M_MTE1>(0);
        WaitFlag<HardEvent::MTE2_MTE1>(slot);
        LoadData2DParams ap;
        ap.repeatTimes = k / 16;
        ap.srcStride = 1;
        LoadData(a0[(stage % 2) * 1536], a1[stage * STAGE_K * 16], ap);
        LoadData2DParams bp;
        bp.repeatTimes = static_cast<uint8_t>(width * k / 256);
        bp.srcStride = 1;
        LoadData(b0, b1[slot * B_SLOT_ELEMENTS], bp);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        MmadParams mm;
        mm.m = rows;
        mm.n = width;
        mm.k = k;
        mm.cmatrixInitVal = stage == 0;
        Mmad(c0, a0[(stage % 2) * 1536], b0, mm);
        // SDK condition uses logical rows2..4 (<16); the mandatory PIPE_M remains.
        PipeBarrier<PIPE_M>();
        SetFlag<HardEvent::M_MTE1>(0);
        if (stage + L1_SLOTS < STAGES) {
            // Release the exact L1 slot before its next GM writer; not scalar ordering.
            SetFlag<HardEvent::MTE1_MTE2>(slot);
            WaitFlag<HardEvent::MTE1_MTE2>(slot);
            prefetch(b1[slot * B_SLOT_ELEMENTS], w, first_column, width,
                     stage + L1_SLOTS);
            SetFlag<HardEvent::MTE2_MTE1>(slot);
        }
    }
    WaitFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    // Output rows have global leading stride6144, not this core's width.
    FixpipeParamsV220 fp(width, rows, 16, N, false);
    fp.quantPre = QuantMode_t::F322BF16;
    Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(y, c0, fp);
    PipeBarrier<PIPE_ALL>();
}
}
extern "C" __global__ __aicore__ void small_query_dense(GM_ADDR x, GM_ADDR w, GM_ADDR y, uint32_t rows) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    small_query::run(x, w, y, rows);
}
