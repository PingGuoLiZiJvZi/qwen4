// SPDX-License-Identifier: Apache-2.0
// Fixed independent B2/B4/B8 unpermute. Semantic reference retained at
// ../moe-unpermute-shared-tail-model/source/moe_token_unpermute.h (CANN OSL2).
// This is an original fixed-layout implementation, not a copied SDK body.
#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr uint32_t kHidden = 2048;
constexpr uint32_t kTopK = 8;
constexpr uint32_t kWidth = 512;
constexpr uint32_t kTasksPerRow = kHidden / kWidth;
}

extern "C" __global__ __aicore__ void independent_rows_unpermute(
    GM_ADDR tokens, GM_ADDR indices, GM_ADDR probabilities, GM_ADDR output,
    uint32_t rows, uint32_t permutedRows)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t task = GetBlockIdx();
    const uint32_t row = task / kTasksPerRow;
    const uint32_t column = (task % kTasksPerRow) * kWidth;
    if ((rows != 2 && rows != 4 && rows != 8) || row >= rows ||
        permutedRows == 0 || permutedRows > rows * kTopK) return;

    // Explicit byte intervals: no unused bank is read, output reuses BF16 bank0
    // only after all expert products and sequential sums are complete.
    LocalTensor<bfloat16_t> raw(TPosition::VECCALC, 0, kTopK * kWidth);
    LocalTensor<float> routed(TPosition::VECCALC, 8192, kTopK * kWidth);
    LocalTensor<int32_t> localIndices(TPosition::VECCALC, 24576, kTopK);
    LocalTensor<float> rawProbs(TPosition::VECCALC, 24608, kTopK);
    LocalTensor<bfloat16_t> bf16Probs(TPosition::VECCALC, 24640, 16);
    LocalTensor<float> roundedProbs(TPosition::VECCALC, 24672, kTopK);
    GlobalTensor<int32_t> indexGm;
    GlobalTensor<float> probabilityGm;
    GlobalTensor<bfloat16_t> tokenGm, outGm;
    indexGm.SetGlobalBuffer((__gm__ int32_t*)indices + row * kTopK);
    probabilityGm.SetGlobalBuffer((__gm__ float*)probabilities + row * kTopK);
    tokenGm.SetGlobalBuffer((__gm__ bfloat16_t*)tokens);
    outGm.SetGlobalBuffer((__gm__ bfloat16_t*)output + row * kHidden + column);
    DataCopy(localIndices, indexGm, kTopK);
    DataCopy(rawProbs, probabilityGm, kTopK);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    // The caller's native chain casts FP32 probabilities to BF16 first.
    Cast(bf16Probs, rawProbs, RoundMode::CAST_RINT, kTopK);
    PipeBarrier<PIPE_V>();
    Cast(roundedProbs, bf16Probs, RoundMode::CAST_NONE, kTopK);
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);

    uint32_t active = 0;
    for (uint32_t expert = 0; expert < kTopK; ++expert) {
        const int32_t signedIndex = localIndices.GetValue(expert);
        // INT32_MIN is not a valid producer value; original abs would still be
        // negative. Skip defensively without claiming equivalence for that UB.
        if (signedIndex == (-2147483647 - 1)) continue;
        const uint32_t index = static_cast<uint32_t>(signedIndex < 0 ? -signedIndex : signedIndex);
        const float probability = roundedProbs.GetValue(expert);
        // Test the rounded probability before loading tokens, preserving the
        // native zero-weight NaN skip (including FP32->BF16 underflow).
        if (index < permutedRows && probability != 0.0f) {
            DataCopy(raw[expert * kWidth], tokenGm[index * kHidden + column], kWidth);
            active |= 1U << expert;
        }
    }
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);

    LocalTensor<float> accumulator = routed;
    if ((active & 1U) != 0) {
        Cast(accumulator, raw, RoundMode::CAST_NONE, kWidth);
        PipeBarrier<PIPE_V>();
        Muls(accumulator, accumulator, roundedProbs.GetValue(0), kWidth);
    } else {
        Duplicate(accumulator, 0.0f, kWidth);
    }
    // Expert0 assigns its product; every later expert is an ordered Add to the
    // accumulator, even when expert0 was skipped. No FMA or tree reduction.
    for (uint32_t expert = 1; expert < kTopK; ++expert) {
        if ((active & (1U << expert)) != 0) {
            LocalTensor<float> product = routed[expert * kWidth];
            Cast(product, raw[expert * kWidth], RoundMode::CAST_NONE, kWidth);
            PipeBarrier<PIPE_V>();
            Muls(product, product, roundedProbs.GetValue(expert), kWidth);
            PipeBarrier<PIPE_V>();
            Add(accumulator, accumulator, product, kWidth);
        }
    }
    PipeBarrier<PIPE_V>();
    Cast(raw, accumulator, RoundMode::CAST_RINT, kWidth);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(outGm, raw, kWidth);
    PipeBarrier<PIPE_ALL>();
}
