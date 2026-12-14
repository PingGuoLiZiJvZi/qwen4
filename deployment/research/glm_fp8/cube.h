#pragma once
#include "kernel_operator.h"

namespace bf {
using namespace AscendC;
using Element = bfloat16_t;
constexpr uint32_t cores = 20, experts = 8, columns = 64, depth = 256;
constexpr uint32_t slots = 8, tile_size = columns * depth;

// W[expert, N/64, K/16, 64, 16]. Each transfer covers sixteen K16 blocks.
template <uint32_t chunks>
__aicore__ inline void fetch(LocalTensor<Element> bank, GlobalTensor<Element> weights,
                            uint32_t core, uint32_t i) {
    const uint32_t panel = core + (i / chunks) * cores;
    const uint32_t slot = i % slots;
    DataCopy(bank[slot * tile_size], weights[(panel * chunks + i % chunks) * tile_size],
             tile_size);
    SetFlag<HardEvent::MTE2_MTE1>(slot);
}

// Called on the AIC side only. x is one shared K4096 row or eight K512 rows.
// y[expert, N] receives FP32 accumulators without activation or a TP reduction.
template <uint32_t K, uint32_t N>
__aicore__ inline void project(GM_ADDR x, GM_ADDR w, GM_ADDR y) {
    static_assert((K == 4096 && N == 1024) || (K == 512 && N == 4096),
                  "unsupported GLM expert projection");
    constexpr uint32_t chunks = K / depth, per_expert = N / columns;
    constexpr uint32_t panels = experts * per_expert, input_size = 4096;
    const uint32_t core = GetBlockIdx();
    if (core >= cores) return;
    const uint32_t count = ((panels - core + cores - 1) / cores) * chunks;

    LocalTensor<Element> a1(TPosition::A1, 0, input_size);
    LocalTensor<Element> b1(TPosition::B1, 2 * input_size, slots * tile_size);
    LocalTensor<Element> a0(TPosition::A2, 0, input_size);
    LocalTensor<Element> b0(TPosition::B2, 0, 2 * tile_size);
    LocalTensor<float> c0(TPosition::CO1, 0, 16 * columns);
    GlobalTensor<Element> input, weights;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(x));
    weights.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(w));

    // M=1 uses vector layout. The first weight-ready event also covers x.
    DataCopyEnhancedParams vector{};
    vector.blockMode = BlockMode::BLOCK_MODE_VECTOR;
    DataCopy(a1, input, DataCopyParams{1, input_size / 16, 0, 0}, vector);
    static_assert((panels / cores) * chunks >= slots, "insufficient work for prefetch");
    for (uint32_t i = 0; i < slots; ++i) fetch<chunks>(b1, weights, core, i);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::FIX_M>(0);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t slot = i % slots, half = i % 2, k = i % chunks;
        const uint32_t panel = core + (i / chunks) * cores;
        const uint32_t row = K == 4096 ? 0 : panel / per_expert;
        WaitFlag<HardEvent::M_MTE1>(half);
        WaitFlag<HardEvent::MTE2_MTE1>(slot);
        if (i == 0) {
            LoadData2DParams ap{};
            ap.repeatTimes = input_size / 256;
            ap.srcStride = 1;
            LoadData(a0, a1, ap);
        }
        LoadData2DParams bp{};
        bp.repeatTimes = tile_size / 256;
        bp.srcStride = 1;
        LoadData(b0[half * tile_size], b1[slot * tile_size], bp);
        SetFlag<HardEvent::MTE1_M>(half);
        if (i + slots < count) {
            // Refill this exact L1 slot only after the L0B reader is finished.
            SetFlag<HardEvent::MTE1_MTE2>(slot);
            WaitFlag<HardEvent::MTE1_MTE2>(slot);
            fetch<chunks>(b1, weights, core, i + slots);
        }
        WaitFlag<HardEvent::MTE1_M>(half);
        if (k == 0) WaitFlag<HardEvent::FIX_M>(0);
        MmadParams mm;
        mm.m = 1;
        mm.n = columns;
        mm.k = depth;
        mm.cmatrixInitVal = k == 0;
        Mmad(c0, a0[row * K + k * depth], b0[half * tile_size], mm);
        PipeBarrier<PIPE_M>();
        SetFlag<HardEvent::M_MTE1>(half);
        if (k + 1 == chunks) {
            SetFlag<HardEvent::M_FIX>(0);
            WaitFlag<HardEvent::M_FIX>(0);
            GlobalTensor<float> output;
            output.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y) + panel * columns);
            FixpipeParamsV220 fix(columns, 1, 16, columns, false);
            Fixpipe<float, float, CFG_ROW_MAJOR>(output, c0, fix);
            SetFlag<HardEvent::FIX_M>(0);
        }
    }
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
    WaitFlag<HardEvent::FIX_M>(0);
}
}  // namespace bf
