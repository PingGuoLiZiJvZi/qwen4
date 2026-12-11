// SPDX-License-Identifier: Apache-2.0
#include <cstddef>
#include "acl/acl.h"
uint32_t launch_and_profiling_m3_li_prepare(uint64_t, uint32_t, void*, void**, uint32_t);
struct PrepareArguments {
    void *projected, *queryGamma, *keyGamma, *rotaryCache, *positions, *logicalPositions;
    void *requests, *queryStarts, *stateTable, *rawSlots, *compressedSlots, *rawStorage;
    void *compressedStorage, *queryOutput, *gatherIndices;
    uint32_t rawBlocks, compressedBlocks, stateTableStride, rotaryRows;
    uint32_t positionsAxisStride, positionsTokenStride;
    float queryEps, keyEps;
    void* overflow;
};
static_assert(sizeof(PrepareArguments) == 160, "CANN argument ABI changed");
static_assert(offsetof(PrepareArguments, overflow) == 152, "CANN overflow ABI changed");
extern "C" int m3_li_prepare_launch(
    void* stream, void* projected, void* queryGamma, void* keyGamma, void* rotaryCache,
    void* positions, void* logicalPositions, void* requests, void* queryStarts,
    void* stateTable, void* rawSlots, void* compressedSlots, void* rawStorage,
    void* compressedStorage, void* queryOutput, void* gatherIndices, void* overflow,
    uint32_t rawBlocks, uint32_t compressedBlocks, uint32_t stateTableStride,
    uint32_t rotaryRows, uint32_t positionsAxisStride, uint32_t positionsTokenStride,
    float queryEps, float keyEps)
{
    if (!projected || !queryGamma || !keyGamma || !rotaryCache || !positions ||
        !logicalPositions || !requests || !queryStarts || !stateTable || !rawSlots ||
        !compressedSlots || !rawStorage || !compressedStorage || !queryOutput ||
        !gatherIndices || !overflow || !rawBlocks || !compressedBlocks ||
        !stateTableStride || !rotaryRows || !positionsAxisStride || !positionsTokenStride || !(queryEps > 0) || !(keyEps > 0)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    PrepareArguments arguments{projected, queryGamma, keyGamma, rotaryCache, positions,
        logicalPositions, requests, queryStarts, stateTable, rawSlots, compressedSlots,
        rawStorage, compressedStorage, queryOutput, gatherIndices, rawBlocks,
        compressedBlocks, stateTableStride, rotaryRows, positionsAxisStride,
        positionsTokenStride, queryEps, keyEps, overflow};
    return launch_and_profiling_m3_li_prepare(0, 15, stream,
        reinterpret_cast<void**>(&arguments), sizeof(arguments));
}
