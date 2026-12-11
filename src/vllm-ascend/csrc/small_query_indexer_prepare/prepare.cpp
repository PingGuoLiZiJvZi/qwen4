// SPDX-License-Identifier: Apache-2.0
// Private CPU-build prototype: q3, Hq=4, D=128, ratio=4, state ring=8.
// Fifteen independent AIV blocks: 12 query heads and 3 compression/raw writers.
// The projected [3,640] and existing state/cache allocations remain provider-owned.
#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr uint32_t kRows = 3;
constexpr uint32_t kHeads = 4;
constexpr uint32_t kDim = 128;
constexpr uint32_t kProjectedWidth = 640;
constexpr uint32_t kStateSize = 8;
constexpr uint32_t kRawRecordBf16 = 140;
constexpr uint32_t kCompressedPage = 32;
// All UB regions are disjoint. Highest byte is raw record 8192+288 = 8480.
constexpr uint32_t kFloatOffset = 2048;
constexpr uint32_t kIndexOffset = 7168;
constexpr uint32_t kRawOffset = 8192;

__aicore__ inline void LoadRotary(LocalTensor<bfloat16_t> h,
                                 GlobalTensor<bfloat16_t> rotary,
                                 int64_t p0, int64_t p1, int64_t p2, uint32_t rows)
{
    const int64_t maximum = static_cast<int64_t>(rows) - 1;
    int64_t p[3] = {p0, p1, p2};
    for (uint32_t axis = 0; axis < 3; ++axis) {
        int64_t row = p[axis];
        if (row < 0) row = 0;
        if (row > maximum) row = maximum;
        DataCopy(h[256 + axis * 64], rotary[row * 64], 64);
    }
}

__aicore__ inline void NormalizeRotate(LocalTensor<bfloat16_t> h,
                                      LocalTensor<float> f,
                                      LocalTensor<uint32_t> indices,
                                      float eps, bool segmented)
{
    // f[0:128] is either the query or the BF16-rounded average of four keys.
    Cast(f[128], h[128], RoundMode::CAST_NONE, 128);
    Cast(f[256], h[256], RoundMode::CAST_NONE, 192);
    PipeBarrier<PIPE_V>();
    Adds(f[128], f[128], 1.0f, 128);
    Mul(f[512], f, f, 128);
    Gather(f[448], f[256], indices, 0, 64);
    PipeBarrier<PIPE_V>();
    if (segmented) {
        // Original compression: (sum32(lo^2)+sum32(hi^2))+sum64(tail^2).
        WholeReduceSum<float>(f[640], f[512], 32, 1, 1, 1, 8);
        WholeReduceSum<float>(f[648], f[544], 32, 1, 1, 1, 8);
        WholeReduceSum<float>(f[656], f[576], 64, 1, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Add(f[664], f[640], f[648], 1);
        PipeBarrier<PIPE_V>();
        Add(f[664], f[664], f[656], 1);
        Duplicate(f[1056], eps, 8);
        Duplicate(f[1064], 1.0f / 128.0f, 8);
        PipeBarrier<PIPE_V>();
        // Retained original ISA contracts mean+eps into MADD.f32.
        MulAddDst(f[1056], f[664], f[1064], 1);
        PipeBarrier<PIPE_V>();
        Sqrt(f[664], f[1056], 1);
    } else {
        // Retained query ISA adds corresponding halves before its VCADD64.
        Add(f[512], f[512], f[576], 64);
        PipeBarrier<PIPE_V>();
        WholeReduceSum<float>(f[664], f[512], 64, 1, 1, 1, 8);
        Duplicate(f[1056], 128.0f, 8);
        PipeBarrier<PIPE_V>();
        Div(f[664], f[664], f[1056], 1);
        PipeBarrier<PIPE_V>();
        Adds(f[664], f[664], eps, 1);
        PipeBarrier<PIPE_V>();
        Sqrt(f[664], f[664], 1);
    }
    // Both original rsqrt lowerings are sqrt then divide, not VRSQRT.
    PipeBarrier<PIPE_V>();
    Duplicate(f[1056], 1.0f, 8);
    PipeBarrier<PIPE_V>();
    Div(f[664], f[1056], f[664], 1);
    PipeBarrier<PIPE_V>();
    Brcb(f[672], f[664], 1, {1, 8});
    PipeBarrier<PIPE_V>();
    Mul(f, f, f[672], 64, 2, {1, 1, 0, 8, 8, 0});
    PipeBarrier<PIPE_V>();
    Mul(f, f, f[128], 128);
    PipeBarrier<PIPE_V>();
    Cast(h, f, RoundMode::CAST_RINT, 128);
    PipeBarrier<PIPE_V>();
    Cast(f, h, RoundMode::CAST_NONE, 64);
    PipeBarrier<PIPE_V>();
    // Four independent BF16 products, followed by BF16-rounded add/subtract.
    Mul(f[800], f, f[448], 32);
    Mul(f[832], f[32], f[480], 32);
    Mul(f[864], f[32], f[448], 32);
    Mul(f[896], f, f[480], 32);
    PipeBarrier<PIPE_V>();
    Cast(h[448], f[800], RoundMode::CAST_RINT, 128);
    PipeBarrier<PIPE_V>();
    Cast(f[800], h[448], RoundMode::CAST_NONE, 128);
    PipeBarrier<PIPE_V>();
    Sub(f, f[800], f[832], 32);
    Add(f[32], f[864], f[896], 32);
    PipeBarrier<PIPE_V>();
    Cast(h, f, RoundMode::CAST_RINT, 64);
}
} // namespace

extern "C" __global__ __aicore__ void m3_li_prepare(
    GM_ADDR projected, GM_ADDR queryGamma, GM_ADDR keyGamma, GM_ADDR rotaryCache,
    GM_ADDR positions, GM_ADDR logicalPositions, GM_ADDR requests, GM_ADDR queryStarts,
    GM_ADDR stateTable, GM_ADDR rawSlots, GM_ADDR compressedSlots, GM_ADDR rawStorage,
    GM_ADDR compressedStorage, GM_ADDR queryOutput, GM_ADDR gatherIndices,
    uint32_t rawBlocks, uint32_t compressedBlocks, uint32_t stateTableStride,
    uint32_t rotaryRows, uint32_t positionsAxisStride, uint32_t positionsTokenStride,
    float queryEps, float keyEps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    LocalTensor<bfloat16_t> h(TPosition::VECCALC, 0, 1024);
    LocalTensor<float> f(TPosition::VECCALC, kFloatOffset, 1280);
    LocalTensor<uint32_t> indices(TPosition::VECCALC, kIndexOffset, 64);
    LocalTensor<bfloat16_t> rawRecord(TPosition::VECCALC, kRawOffset, 144);
    auto rawPositionRecord = rawRecord[128].ReinterpretCast<int64_t>();
    GlobalTensor<bfloat16_t> qk, qg, kg, rotary, raw, compressed, output;
    GlobalTensor<uint32_t> idx;
    qk.SetGlobalBuffer((__gm__ bfloat16_t*)projected);
    qg.SetGlobalBuffer((__gm__ bfloat16_t*)queryGamma);
    kg.SetGlobalBuffer((__gm__ bfloat16_t*)keyGamma);
    rotary.SetGlobalBuffer((__gm__ bfloat16_t*)rotaryCache);
    raw.SetGlobalBuffer((__gm__ bfloat16_t*)rawStorage);
    compressed.SetGlobalBuffer((__gm__ bfloat16_t*)compressedStorage);
    output.SetGlobalBuffer((__gm__ bfloat16_t*)queryOutput);
    idx.SetGlobalBuffer((__gm__ uint32_t*)gatherIndices);
    const uint32_t block = GetBlockIdx();
    const uint32_t row = block < kRows * kHeads ? block / kHeads : block - kRows * kHeads;
    // Actual provider ABI is positions/logical/slots INT64, requests/starts/table INT32.
    const int64_t p0 = ((__gm__ int64_t*)positions)[static_cast<int64_t>(row) * positionsTokenStride];
    const int64_t p1 = ((__gm__ int64_t*)positions)[positionsAxisStride + static_cast<int64_t>(row) * positionsTokenStride];
    const int64_t p2 = ((__gm__ int64_t*)positions)[2LL * positionsAxisStride + static_cast<int64_t>(row) * positionsTokenStride];
    if (block < kRows * kHeads) {
        DataCopy(h, qk[row * kProjectedWidth + (block % kHeads) * kDim], kDim);
        DataCopy(h[128], qg, kDim);
        DataCopy(indices, idx, 64);
        LoadRotary(h, rotary, p0, p1, p2, rotaryRows);
        SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
        Cast(f, h, RoundMode::CAST_NONE, kDim);
        PipeBarrier<PIPE_V>();
        NormalizeRotate(h, f, indices, queryEps, false);
        SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(output[block * kDim], h, kDim);
        PipeBarrier<PIPE_ALL>();
        return;
    }

    const int64_t rawSlot = ((__gm__ int64_t*)rawSlots)[row];
    const bool rawValid = rawSlot >= 0 && rawSlot < static_cast<int64_t>(rawBlocks) * kStateSize;
    DataCopy(rawRecord, qk[row * kProjectedWidth + kHeads * kDim], kDim);
    rawPositionRecord.SetValue(0, p0);
    rawPositionRecord.SetValue(1, p1);
    rawPositionRecord.SetValue(2, p2);
    const int64_t slot = ((__gm__ int64_t*)compressedSlots)[row];
    if (slot >= 0 && slot < static_cast<int64_t>(compressedBlocks) * kCompressedPage) {
        const int32_t request = ((__gm__ int32_t*)requests)[row];
        const int64_t end = ((__gm__ int64_t*)logicalPositions)[row];
        // Fixed one-request guard; graph padding still preserves zero-on-valid-slot behavior.
        const bool requestValid = request == 0;
        const int32_t start = requestValid ? ((__gm__ int32_t*)queryStarts)[0] : 0;
        const int32_t stop = requestValid ? ((__gm__ int32_t*)queryStarts)[1] : 0;
        const bool valid = requestValid && row >= start && row < stop && end >= 3;
        if (valid) {
            const int64_t chunkStart = end - (static_cast<int64_t>(row) - start);
            const int64_t first = end - 3;
            const int32_t stateBlock = first < chunkStart ? ((__gm__ int32_t*)stateTable)[0 * stateTableStride] : -1;
            const bool stateValid = stateBlock >= 0 && static_cast<uint32_t>(stateBlock) < rawBlocks;
            Duplicate(f, 0.0f, kDim);
            PipeBarrier<PIPE_V>();
            for (uint32_t tap = 0; tap < 4; ++tap) {
                const int64_t position = first + tap;
                const int64_t sourceRow = start + position - chunkStart;
                bool loaded = false;
                // No block consumes a just-written state row: all current suffix keys
                // come from projected. Ring8 old/new slots are disjoint (distance <=5).
                if (position >= chunkStart) {
                    if (sourceRow >= start && sourceRow < stop && sourceRow < kRows) {
                        DataCopy(h, qk[sourceRow * kProjectedWidth + kHeads * kDim], kDim);
                        loaded = true;
                    }
                } else if (stateValid) {
                    // Packed 280B rows are generally not 32B aligned in GM.
                    DataCopyPad(h, raw[(static_cast<int64_t>(stateBlock) * kStateSize + position % kStateSize) * kRawRecordBf16],
                                DataCopyExtParams{1, kDim * 2, 0, 0, 0},
                                DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
                    loaded = true;
                }
                if (loaded) {
                    SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
                    Cast(f[928], h, RoundMode::CAST_NONE, kDim);
                    PipeBarrier<PIPE_V>();
                    Add(f, f, f[928], kDim);
                    SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
                }
            }
            PipeBarrier<PIPE_V>();
            Duplicate(f[1056], 4.0f, kDim);
            PipeBarrier<PIPE_V>();
            Div(f, f, f[1056], kDim);
            PipeBarrier<PIPE_V>();
            Cast(h, f, RoundMode::CAST_RINT, kDim);
            PipeBarrier<PIPE_V>();
            Cast(f, h, RoundMode::CAST_NONE, kDim);
            PipeBarrier<PIPE_V>();
            int64_t c0 = 0, c1 = 0, c2 = 0;
            if (first >= chunkStart) {
                const int64_t sourceRow = start + first - chunkStart;
                if (sourceRow >= start && sourceRow < stop && sourceRow < kRows) {
                    c0 = ((__gm__ int64_t*)positions)[sourceRow * positionsTokenStride];
                    c1 = ((__gm__ int64_t*)positions)[positionsAxisStride + sourceRow * positionsTokenStride];
                    c2 = ((__gm__ int64_t*)positions)[2LL * positionsAxisStride + sourceRow * positionsTokenStride];
                }
            } else if (stateValid) {
                const int64_t stateByte = (static_cast<int64_t>(stateBlock) * kStateSize + first % kStateSize) * kRawRecordBf16 * 2;
                auto source = (__gm__ int64_t*)((__gm__ uint8_t*)rawStorage + stateByte + kDim * 2);
                c0 = source[0]; c1 = source[1]; c2 = source[2];
            }
            DataCopy(h[128], kg, kDim);
            DataCopy(indices, idx, 64);
            LoadRotary(h, rotary, c0, c1, c2, rotaryRows);
            SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
            NormalizeRotate(h, f, indices, keyEps, true);
        } else {
            Duplicate(h, static_cast<bfloat16_t>(0.0f), kDim);
        }
        SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(compressed[slot * kDim], h, kDim);
    }
    // Raw K and exact INT64 xyz are one contiguous 280-byte record. Their
    // provider views share storage; combining the write avoids an internal WAW.
    PipeBarrier<PIPE_ALL>();
    if (rawValid) {
        DataCopyPad(raw[rawSlot * kRawRecordBf16], rawRecord,
                    DataCopyExtParams{1, kRawRecordBf16 * 2, 0, 0, 0});
    }
    PipeBarrier<PIPE_ALL>();
}
