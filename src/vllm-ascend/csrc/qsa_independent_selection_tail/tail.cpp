// SPDX-License-Identifier: Apache-2.0
// Independent B2/B4/B8 integer pack and request-layout GBSA preparation.
// The validated M3 vector/sort/synchronization body is unchanged. Each row
// resolves its own dynamic request and sequence; no score buffer is consumed.
// CANN LightningIndexerV2 owns score arithmetic, selected groups and tie order.
#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr uint32_t kGroups = 512;
constexpr uint32_t kPackedWidth = 515;
constexpr uint32_t kOutputWidth = 2051;

__aicore__ inline int64_t LoadSigned(GM_ADDR pointer, uint32_t index, uint32_t bytes)
{
    return bytes == 4 ? static_cast<int64_t>(((__gm__ int32_t*)pointer)[index])
                      : ((__gm__ int64_t*)pointer)[index];
}

__aicore__ inline int32_t Wrap32(int64_t value)
{
    return static_cast<int32_t>(static_cast<uint32_t>(value));
}

__aicore__ inline int64_t AddOne(int64_t value, uint32_t bytes)
{
    // Triton performs +1 in the loaded position dtype before integer division.
    return bytes == 4 ? static_cast<int64_t>(Wrap32(value + 1))
                      : static_cast<int64_t>(static_cast<uint64_t>(value) + 1ULL);
}

__aicore__ inline int64_t Floor4(int64_t value)
{
    return value / 4 - (value % 4 < 0);
}

__aicore__ inline int64_t Subtract(int64_t lhs, int64_t rhs, bool narrow)
{
    const int64_t result = static_cast<int64_t>(static_cast<uint64_t>(lhs) - static_cast<uint64_t>(rhs));
    return narrow ? static_cast<int64_t>(Wrap32(result)) : result;
}

__aicore__ inline void MergeFour(LocalTensor<float> destination, LocalTensor<float> source,
                               uint16_t width, uint16_t repeat)
{
    uint16_t lengths[4] = {width, width, width, width};
    MrgSort4Info info(lengths, false, 15, repeat);
    // In CANN 9.3 the constructor does not retain repeatTimesIn.
    info.repeatTimes = repeat;
    MrgSort(destination, MrgSortSrcList<float>(source, source[width * 2], source[width * 4],
                                             source[width * 6]), info);
    PipeBarrier<PIPE_V>();
}
}  // namespace

extern "C" __global__ __aicore__ void qsa_independent_rows_tail(
    GM_ADDR groups, GM_ADDR indexTable, GM_ADDR positions, GM_ADDR lengths, GM_ADDR requests,
    GM_ADDR compact, GM_ADDR sparse, GM_ADDR count, uint32_t rows, uint32_t groupBytes,
    uint32_t positionBytes, uint32_t lengthBytes, uint32_t requestBytes,
    uint32_t groupStride, uint32_t outputStride, uint32_t requestsCount)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t row = GetBlockIdx();
    if ((rows != 2 && rows != 4 && rows != 8) || row >= rows || requestsCount == 0) return;
    const int64_t position = LoadSigned(positions, row, positionBytes);
    const int64_t request = LoadSigned(requests, row, requestBytes);
    const bool validPackRequest = request >= 0 && request < requestsCount;
    // pack masks invalid/negative request IDs, while GBSA matches Torch's
    // valid negative-index domain. Keep both original interpretations.
    const int64_t preparedRequest = request < 0 ? request + requestsCount : request;
    const bool validPreparedRequest = preparedRequest >= 0 && preparedRequest < requestsCount;
    const int64_t sequence = validPreparedRequest
        ? LoadSigned(lengths, static_cast<uint32_t>(preparedRequest), lengthBytes) : 0;
    const int64_t packLength = validPackRequest ? sequence : 0;
    const int64_t plus = AddOne(position, positionBytes);
    const int64_t start = Floor4(plus) * 4;
    int64_t retained = Floor4(plus);
    if (retained > packLength / 4) retained = packLength / 4;
    if (retained > kGroups) retained = kGroups;
    if (retained < 0) retained = 0;
    int64_t tails = plus - start;
    const int64_t available = Subtract(packLength, start, positionBytes == 4 && lengthBytes == 4);
    if (tails > 3) tails = 3;
    if (tails > available) tails = available;
    if (tails < 0) tails = 0;

    LocalTensor<int32_t> raw(TPosition::VECCALC, 0, 1024);
    LocalTensor<int32_t> ids(TPosition::VECCALC, 4096, kGroups);
    // Full-wide fill is dead after the first PIPE_ALL. Its overlapping ranges
    // are then reused by the row-preparation vectors below.
    LocalTensor<int32_t> fill(TPosition::VECCALC, 6144, 2056);
    GlobalTensor<int32_t> source;
    source.SetGlobalBuffer((__gm__ int32_t*)groups + static_cast<uint64_t>(row) * groupStride * (groupBytes / 4));
    DataCopy(raw, source, groupBytes == 8 ? 1024 : kGroups);
    Duplicate(fill, -1, 2056);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    if (groupBytes == 8) {
        // Packing narrows signed INT64 group IDs to INT32: gather their low words.
        uint64_t gathered = 0;
        GatherMask(ids, raw, static_cast<uint8_t>(1), false, 0, {1, 16, 8, 0}, gathered);
    } else {
        DataCopy(ids, raw, kGroups);
    }
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    const int32_t rowLength = Wrap32(sequence);
    int32_t tailEnd = 0;
    bool hasTail = false;
    for (uint32_t index = 0; index < 3; ++index) {
        const int32_t token = index < static_cast<uint32_t>(tails) ? Wrap32(start + index) : -1;
        fill.SetValue(kGroups + index, token);
        if (token >= 0 && token < rowLength) {
            hasTail = true;
            if (token + 1 > tailEnd) tailEnd = token + 1;
        }
    }
    GlobalTensor<int32_t> compactGm;
    compactGm.SetGlobalBuffer((__gm__ int32_t*)compact + static_cast<uint64_t>(row) * outputStride);
    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    DataCopyPad(compactGm, fill, DataCopyExtParams{1, kOutputWidth * 4, 0, 0, 0});
    if (retained) {
        // The fill and prefix overlap in GM. MTE3 write completion is not
        // ordered by issue order for overlapping destinations (CANN contract).
        PipeBarrier<PIPE_MTE3>();
        DataCopyPad(compactGm, ids, DataCopyExtParams{1, static_cast<uint32_t>(retained) * 4, 0, 0, 0});
    }
    // Complete both output DMAs before overlapping/reusing the fill storage.
    PipeBarrier<PIPE_ALL>();

    // GBSA rows explicitly narrow both position and sequence length to INT32.
    // A valid saved tail controls visibility; an empty tail uses complete groups.
    int32_t current = Wrap32(static_cast<int64_t>(Wrap32(position)) + 1);
    if (current < 0) current = 0;
    if (current > rowLength) current = rowLength;
    const int32_t visible = hasTail ? tailEnd : (current / 4) * 4;
    LocalTensor<float> values(TPosition::VECCALC, 8192, kGroups);
    LocalTensor<float> ramp(TPosition::VECCALC, 10240, kGroups);
    LocalTensor<float> ones(TPosition::VECCALC, 12288, kGroups);
    LocalTensor<float> valid(TPosition::VECCALC, 14336, kGroups);
    LocalTensor<float> sum(TPosition::VECCALC, 16384, 64);
    LocalTensor<uint32_t> labels(TPosition::VECCALC, 16640, kGroups);
    LocalTensor<uint8_t> mask(TPosition::VECCALC, 18688, 64);
    LocalTensor<uint8_t> prefix(TPosition::VECCALC, 18752, 64);
    LocalTensor<uint8_t> nonnegative(TPosition::VECCALC, 18816, 64);
    LocalTensor<float> sorted(TPosition::VECCALC, 18944, 1024);
    LocalTensor<float> temporary(TPosition::VECCALC, 23040, 1024);
    // Immutable 0..511 labels, created once before graph capture. Avoid the
    // unsigned Adds and TPipe dependency in CANN's advanced ArithProgression.
    GlobalTensor<uint32_t> labelGm;
    labelGm.SetGlobalBuffer((__gm__ uint32_t*)indexTable);
    DataCopy(labels, labelGm, kGroups);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    Cast(values, ids, RoundMode::CAST_NONE, kGroups);
    Cast(ramp, labels.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, kGroups);
    Duplicate(ones, 1.f, kGroups);
    PipeBarrier<PIPE_V>();
    CompareScalar(mask, values, static_cast<float>(visible / 4), CMPMODE::LT, kGroups);
    CompareScalar(prefix, ramp, static_cast<float>(retained), CMPMODE::LT, kGroups);
    CompareScalar(nonnegative, values, 0.f, CMPMODE::GE, kGroups);
    PipeBarrier<PIPE_V>();
    And(mask.ReinterpretCast<uint16_t>(), mask.ReinterpretCast<uint16_t>(), prefix.ReinterpretCast<uint16_t>(), 32);
    PipeBarrier<PIPE_V>();
    And(mask.ReinterpretCast<uint16_t>(), mask.ReinterpretCast<uint16_t>(), nonnegative.ReinterpretCast<uint16_t>(), 32);
    PipeBarrier<PIPE_V>();
    Select(valid, mask, ones, 0.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, kGroups);
    Muls(values, values, -1.f, kGroups);
    PipeBarrier<PIPE_V>();
    Select(values, mask, values, -1000000000.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, kGroups);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(sum, valid, 64, 8, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(sum, sum, 8, 1, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    const uint32_t kept = static_cast<uint32_t>(sum.GetValue(0));
    Sort32(sorted, values, labels, 16);
    PipeBarrier<PIPE_V>();
    MergeFour(temporary, sorted, 32, 4);
    MergeFour(sorted, temporary, 128, 1);
    Extract(values, labels, sorted, 16);
    PipeBarrier<PIPE_V>();
    Muls(values, values, -1.f, kGroups);
    PipeBarrier<PIPE_V>();
    Cast(ids, values, RoundMode::CAST_RINT, kGroups);
    Duplicate(fill, -1, kGroups);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    GlobalTensor<int32_t> sparseGm, countGm;
    sparseGm.SetGlobalBuffer((__gm__ int32_t*)sparse + row * kGroups);
    countGm.SetGlobalBuffer((__gm__ int32_t*)count + row);
    DataCopy(sparseGm, fill, kGroups);
    if (kept) {
        // DataCopy and DataCopyPad target the same GM prefix. Serialize the
        // earlier -1 fill before issuing the selected IDs, as for compact.
        PipeBarrier<PIPE_MTE3>();
        DataCopyPad(sparseGm, ids, DataCopyExtParams{1, kept * 4, 0, 0, 0});
    }
    sum.ReinterpretCast<int32_t>().SetValue(0, static_cast<int32_t>(kept));
    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    DataCopyPad(countGm, sum.ReinterpretCast<int32_t>(), DataCopyExtParams{1, 4, 0, 0, 0});
    PipeBarrier<PIPE_ALL>();
}
