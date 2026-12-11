// SPDX-License-Identifier: Apache-2.0
// Fixed small-query gather only. All six input tensors remain live device inputs.
#include "kernel_operator.h"
using namespace AscendC;
namespace {
__aicore__ inline int64_t ReadMapping(GM_ADDR mapping, uint32_t row, uint32_t mappingBytes)
{
    return mappingBytes == 4 ? static_cast<int64_t>(((__gm__ int32_t*)mapping)[row])
                             : ((__gm__ int64_t*)mapping)[row];
}
__aicore__ inline int64_t SubSigned64(int64_t position, int32_t local)
{
    // Triton integer subtraction wraps in the promoted INT64 domain.
    return static_cast<int64_t>(static_cast<uint64_t>(position) -
                               static_cast<uint64_t>(static_cast<int64_t>(local)));
}
}
extern "C" __global__ __aicore__ void small_query_draft_gather(
    GM_ADDR inputIds, GM_ADDR positions, GM_ADDR logitsIndices, GM_ADDR mapping,
    GM_ADDR localPositions, GM_ADDR prefillLengths, GM_ADDR draftSampled, GM_ADDR gatheredPositions,
    uint32_t rows, uint32_t mappingBytes)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<int32_t> input, tokenOut;
    GlobalTensor<int64_t> posOut;
    input.SetGlobalBuffer((__gm__ int32_t*)inputIds);
    tokenOut.SetGlobalBuffer((__gm__ int32_t*)draftSampled);
    posOut.SetGlobalBuffer((__gm__ int64_t*)gatheredPositions);
    // Inputs are updated at the same addresses on graph replay. Invalidate scalar GM cache.
    DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(input);
    LocalTensor<int32_t> token(TPosition::VECCALC, 0, 8);
    LocalTensor<int64_t> pos(TPosition::VECCALC, 32, 4);
    for (uint32_t row = 0; row < rows; ++row) {
        const int64_t index = ((__gm__ int64_t*)logitsIndices)[row];
        const int32_t tokenId = ((__gm__ int32_t*)inputIds)[index];
        const int64_t position = ((__gm__ int64_t*)positions)[index];
        const int64_t request = ReadMapping(mapping, row, mappingBytes);
        const int32_t local = ((__gm__ int32_t*)localPositions)[row];
        const int32_t prefill = ((__gm__ int32_t*)prefillLengths)[request];
        const bool placeholder = local > 0 && SubSigned64(position, local) < static_cast<int64_t>(prefill);
        token.SetValue(row, placeholder ? -1 : tokenId);
        pos.SetValue(row, position);
    }
    // Scalar UB stores must be visible to MTE3. Output DMAs write only the live elements.
    DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_UB>(token);
    SetFlag<HardEvent::S_MTE3>(0); WaitFlag<HardEvent::S_MTE3>(0);
    DataCopyPad(tokenOut, token, DataCopyExtParams{1, rows * 4, 0, 0, 0});
    DataCopyPad(posOut, pos, DataCopyExtParams{1, rows * 8, 0, 0, 0});
    PipeBarrier<PIPE_ALL>();
}
