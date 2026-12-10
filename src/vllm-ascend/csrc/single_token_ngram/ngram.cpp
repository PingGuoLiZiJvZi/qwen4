// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void ngram_context_native(
    GM_ADDR output, GM_ADDR mapping, GM_ADDR lengths, GM_ADDR history,
    uint32_t capacity, uint32_t live, uint32_t historyRows,
    uint32_t historyColumns, uint64_t historyStride, int32_t eos)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    LocalTensor<int32_t> values(TPosition::VECCALC, 0, 8);
    for (uint32_t i = 0; i < 8; ++i) values.SetValue(i, eos);
    if (live) {
        int64_t request = ((__gm__ int64_t*)mapping)[0];
        if (request < 0) request += historyRows;
        const int64_t end = ((__gm__ int32_t*)lengths)[request];
        for (uint32_t column = 0; column < 2; ++column) {
            const int64_t position = end + column - 2;
            if (position >= 0 && position < historyColumns)
                values.SetValue(column, ((__gm__ int32_t*)history)[request * historyStride + position]);
        }
    }
    GlobalTensor<int32_t> destination;
    destination.SetGlobalBuffer((__gm__ int32_t*)output);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopyPad(destination, values, DataCopyExtParams{1, capacity * 8, 0, 0, 0});
    PipeBarrier<PIPE_ALL>();
}

extern "C" __global__ __aicore__ void ngram_ids_native(
    GM_ADDR input, GM_ADDR starts, GM_ADDR context, GM_ADDR multipliers,
    GM_ADDR sizes, GM_ADDR offsets, GM_ADDR output, uint32_t requests, int32_t eos)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t head = GetBlockIdx();
    // The only token is offset zero. Keep boundary selection dynamic, including
    // zero-length requests before the first nonempty request.
    uint32_t request = 0;
    for (uint32_t r = 1; r < requests; ++r)
        if (((__gm__ int32_t*)starts)[r] <= 0) request = r;
    const int64_t token = ((__gm__ int32_t*)input)[0];
    const int64_t multiplier0 = ((__gm__ int64_t*)multipliers)[0];
    const int64_t multiplier1 = ((__gm__ int64_t*)multipliers)[1];
    const int64_t multiplier2 = ((__gm__ int64_t*)multipliers)[2];
    const int64_t previous = ((__gm__ int32_t*)context)[request * 2 + 1];
    const int64_t oldest = previous == eos ? eos : ((__gm__ int32_t*)context)[request * 2];
    uint64_t bits = static_cast<uint64_t>(token) * static_cast<uint64_t>(multiplier0);
    bits ^= static_cast<uint64_t>(previous) * static_cast<uint64_t>(multiplier1);
    if (head >= 8) bits ^= static_cast<uint64_t>(oldest) * static_cast<uint64_t>(multiplier2);
    const int64_t size = ((__gm__ int64_t*)sizes)[head];
    int64_t remainder = static_cast<int64_t>(bits) % size;
    if (remainder < 0) remainder += size;
    const int64_t id = remainder + ((__gm__ int64_t*)offsets)[head];
    LocalTensor<int64_t> value(TPosition::VECCALC, 0, 4);
    value.SetValue(0, id);
    GlobalTensor<int64_t> destination;
    destination.SetGlobalBuffer((__gm__ int64_t*)output);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopyPad(destination[head], value, DataCopyExtParams{1, 8, 0, 0, 0});
    PipeBarrier<PIPE_ALL>();
}
