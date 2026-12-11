// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void prepare_rope_positions_native(
    GM_ADDR output, GM_ADDR prefill, GM_ADDR delta, GM_ADDR mapping,
    GM_ADDR starts, GM_ADDR lengths, GM_ADDR input, uint64_t outputStride,
    uint64_t prefillStrideReq, uint64_t prefillStrideAxis, uint32_t mapping64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int64_t req = mapping64 ? ((__gm__ int64_t*)mapping)[0] : ((__gm__ int32_t*)mapping)[0];
    const int32_t lo = ((__gm__ int32_t*)starts)[0];
    const int32_t hi = ((__gm__ int32_t*)starts)[1];
    // The owner proves one scheduled token, no padding and one request.
    // An empty dummy batch writes nothing, matching the generic kernel.
    if (hi == lo) return;
    const int64_t position = ((__gm__ int64_t*)input)[lo];
    const int32_t prefillLen = ((__gm__ int32_t*)lengths)[req];
    const int32_t offset = ((__gm__ int32_t*)delta)[req];
    LocalTensor<int64_t> values(TPosition::VECCALC, 0, 12);
    GlobalTensor<int64_t> destination;
    destination.SetGlobalBuffer((__gm__ int64_t*)output);
    #pragma unroll
    for (uint32_t axis=0; axis<3; ++axis) {
        int64_t value = position + offset;
        if (position < prefillLen) {
            value = ((__gm__ int32_t*)prefill)[req*prefillStrideReq + axis*prefillStrideAxis + position];
        }
        values.SetValue(axis*4,value);
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    #pragma unroll
    for (uint32_t axis=0; axis<3; ++axis)
        DataCopyPad(destination[axis*outputStride + lo], values[axis*4], DataCopyExtParams{1,8,0,0,0});
    PipeBarrier<PIPE_ALL>();
}

extern "C" __global__ __aicore__ void prepare_small_query_rope_positions_native(
    GM_ADDR output, GM_ADDR prefill, GM_ADDR delta, GM_ADDR mapping,
    GM_ADDR starts, GM_ADDR lengths, GM_ADDR input, uint64_t outputStride,
    uint64_t prefillStrideReq, uint64_t prefillStrideAxis, uint32_t mapping64,
    uint32_t rows)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int64_t req = mapping64 ? ((__gm__ int64_t*)mapping)[0] : ((__gm__ int32_t*)mapping)[0];
    const int32_t lo = ((__gm__ int32_t*)starts)[0];
    const int32_t hi = ((__gm__ int32_t*)starts)[1];
    const int32_t count = hi - lo;
    if (count <= 0 || count > static_cast<int32_t>(rows) || rows > 3) return;
    const int64_t first = ((__gm__ int64_t*)input)[lo];
    const int32_t prefillLen = ((__gm__ int32_t*)lengths)[req];
    const int32_t offset = ((__gm__ int32_t*)delta)[req];
    const bool isPrefill = first < prefillLen;
    LocalTensor<int64_t> values(TPosition::VECCALC, 0, 12);
    GlobalTensor<int64_t> destination;
    destination.SetGlobalBuffer((__gm__ int64_t*)output);
    #pragma unroll
    for (uint32_t axis=0; axis<3; ++axis) {
        for (int32_t row=0; row<count; ++row) {
            const int64_t position = ((__gm__ int64_t*)input)[lo+row];
            int64_t value = position + offset;
            if (isPrefill) {
                value = ((__gm__ int32_t*)prefill)[req*prefillStrideReq + axis*prefillStrideAxis + position];
            }
            values.SetValue(axis*4+row, value);
        }
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    #pragma unroll
    for (uint32_t axis=0; axis<3; ++axis)
        DataCopyPad(destination[axis*outputStride+lo], values[axis*4],
                    DataCopyExtParams{1, static_cast<uint32_t>(count*8), 0, 0, 0});
    PipeBarrier<PIPE_ALL>();
}
