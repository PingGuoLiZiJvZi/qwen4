// SPDX-License-Identifier: Apache-2.0
#include <cstddef>
#include "acl/acl.h"

// Same CANN-generated registered entry used by aclrtlaunch_qsa_independent_rows_tail.
// Supply the worker-owned overflow storage instead of the generated stub's
// per-call AllocAscendMemDevice/FreeAscendMemDevice pair.
uint32_t launch_and_profiling_qsa_independent_rows_tail(
    uint64_t key, uint32_t blocks, void* stream, void** arguments, uint32_t size);

namespace {
struct TailKernelArguments {
    void* groups;
    void* indexTable;
    void* positions;
    void* lengths;
    void* requests;
    void* compact;
    void* sparse;
    void* count;
    uint32_t rows;
    uint32_t groupBytes;
    uint32_t positionBytes;
    uint32_t lengthBytes;
    uint32_t requestBytes;
    uint32_t groupStride;
    uint32_t outputStride;
    uint32_t requestsCount;
    void* overflow;
};
static_assert(sizeof(TailKernelArguments) == 104, "CANN 9.3 argument ABI changed");
static_assert(offsetof(TailKernelArguments, rows) == 64, "CANN scalar ABI changed");
static_assert(offsetof(TailKernelArguments, requestsCount) == 92, "CANN request-count ABI changed");
static_assert(offsetof(TailKernelArguments, overflow) == 96, "CANN overflow ABI changed");
}  // namespace

extern "C" int qsa_independent_selection_tail_launch(
    void* stream, void* groups, void* indexTable, void* positions, void* lengths, void* requests,
    void* compact, void* sparse, void* count, void* overflow, uint32_t rows, uint32_t groupBytes,
    uint32_t positionBytes, uint32_t lengthBytes, uint32_t requestBytes,
    uint32_t groupStride, uint32_t outputStride, uint32_t requestsCount)
{
    if ((rows != 2 && rows != 4 && rows != 8) || requestsCount != rows ||
        groupStride != 512 || outputStride != 2051 || groupBytes != 4 || lengthBytes != 4 ||
        (positionBytes != 4 && positionBytes != 8) || (requestBytes != 4 && requestBytes != 8) ||
        !groups || !indexTable || !positions || !lengths || !requests || !compact || !sparse || !count || !overflow) {
        return ACL_ERROR_INVALID_PARAM;
    }
    TailKernelArguments arguments{groups, indexTable, positions, lengths, requests, compact, sparse,
                                 count, rows, groupBytes, positionBytes, lengthBytes, requestBytes,
                                 groupStride, outputStride, requestsCount, overflow};
    return launch_and_profiling_qsa_independent_rows_tail(
        0, rows, stream, reinterpret_cast<void**>(&arguments), sizeof(arguments));
}
