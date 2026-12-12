#pragma once
// SPDX-License-Identifier: Apache-2.0
// Fixed two independent decode requests; packed M1 arithmetic is inherited.
#define TORCH_MODE
#include "recurrent_stage.h"
#include "conv.h"
using namespace AscendC;
using namespace RecurrentGatedDeltaRule;

namespace {
constexpr uint32_t kHeads = 16;
constexpr uint32_t kBlocks = 32;
constexpr uint32_t kPackedQkvzStride = 6144;
constexpr uint32_t kPackedBaStride = 32;
constexpr uint32_t kOutputStride = 2048;

__aicore__ inline void zero_head(GM_ADDR out, uint32_t head) {
    LocalTensor<bfloat16_t> zeros(TPosition::VECCALC, 0, 128);
    GlobalTensor<bfloat16_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));
    Duplicate(zeros, static_cast<bfloat16_t>(0.0f), 128);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(output[head * 128], zeros, 128);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

template<bool PREFETCH>
__aicore__ inline void run_batch(
    GM_ADDR x, GM_ADDR history, GM_ADDR cw, GM_ADDR b, GM_ADDR g,
    GM_ADDR s, GM_ADDR ix, GM_ADDR a, GM_ADDR bias, GM_ADDR z, GM_ADDR nw,
    GM_ADDR recur, GM_ADDR out, GM_ADDR lengths,
    uint64_t stateStride, uint64_t historyStride, uint64_t slots) {
    SetMaskNorm();
    const uint32_t block = GetBlockIdx();
    if (block >= kBlocks) return;
    const uint32_t row = block / kHeads;
    const uint32_t head = block % kHeads;
    GlobalTensor<int32_t> length, index;
    length.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lengths));
    index.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ix));
    const int32_t firstCount = length.GetValue(1);
    const int32_t secondCount = length.GetValue(2);
    const int32_t tokenCount = row == 0 ? firstCount : secondCount;
    // Request rows can have holes; projection rows are packed by query_start_loc.
    // The fixed B2 owner proves lengths[0]==0 and each count in {0,1}.
    const uint32_t tokenRow = length.GetValue(0) + (row == 0 ? 0 : firstCount);
    const uint32_t totalTokens = firstCount + secondCount;
    // Only physical tail owners zero padding. An interior idle request must not
    // overwrite the packed row subsequently written by the other live request.
    if (row >= totalTokens) {
        zero_head(out + row * kOutputStride * sizeof(bfloat16_t), head);
    }
    const int32_t candidateSlot = tokenCount == 1 ? index.GetValue(row) : 0;
    const bool live = tokenCount == 1 && candidateSlot > 0 && static_cast<uint64_t>(candidateSlot) < slots;
    const uint64_t slot = live ? static_cast<uint64_t>(candidateSlot) : 0;
    auto xRow = x + tokenRow * kPackedQkvzStride * sizeof(bfloat16_t);
    auto bRow = b + tokenRow * kPackedBaStride * sizeof(bfloat16_t);
    auto gRow = g + tokenRow * kPackedBaStride * sizeof(bfloat16_t);
    auto zRow = z + tokenRow * kPackedQkvzStride * sizeof(bfloat16_t);
    auto recurrentRow = recur + tokenRow * kOutputStride * sizeof(bfloat16_t);
    auto outputRow = out + tokenRow * kOutputStride * sizeof(bfloat16_t);
    auto indexRow = ix + row * sizeof(int32_t);

    RecurrentGatedDeltaRuleTilingData td{};
    td.vectorCoreNum = kHeads;
    td.scale = 0.08838834764831845f;
    td.hasGama = 1; td.hasDtBias = 1; td.hasALog = 1;
    td.stateStrides[0] = stateStride; td.stateStrides[1] = 16384;
    td.stateStrides[2] = 128; td.stateStrides[3] = 1;
    td.taskCount = kHeads; td.totalTokens = 1; td.keyHeads = 8;
    td.valueHeads = kHeads; td.stateSlots = slots; td.batchSize = 1;
    TPipe pipe;
    RGDR<bfloat16_t, bfloat16_t, bfloat16_t, true, true, true, false> op(&td);
    TEventID convReady = EVENT_ID0, historyDrained = EVENT_ID0;
    if (live) {
        RGDRInitParams params{nullptr, nullptr, nullptr, bRow, s, nullptr,
                             indexRow, gRow, nullptr, a, bias, recurrentRow};
        op.Init(params, &pipe);
        convReady = pipe.AllocEventID<HardEvent::MTE2_V>();
        historyDrained = pipe.AllocEventID<HardEvent::MTE3_V>();
    }
    // Inactive rows still participate in the one read-before-write barrier.
    auto conv = prepare_conv_batch(xRow, history, cw, slot, historyStride,
        head, live, convReady, historyDrained,
        [&]() __aicore__ { if constexpr(PREFETCH) op.PrefetchState(slot, head); });
    if (!live) {
        if (tokenCount == 1) zero_head(outputRow, head);
        return;
    }
    pipe.ReleaseEventID<HardEvent::MTE2_V>(convReady);
    pipe.ReleaseEventID<HardEvent::MTE3_V>(historyDrained);
    op.Calibrate<false, PREFETCH>(zRow, nw, outputRow, nullptr, slot, conv, head);
}
}  // namespace

