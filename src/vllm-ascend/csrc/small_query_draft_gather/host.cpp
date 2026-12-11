// SPDX-License-Identifier: Apache-2.0
#include <cstddef>
#include <cstdint>
#include "acl/acl.h"
#include "aclrtlaunch_small_query_draft_gather.h"
namespace {
bool aligned(const void* p, uint32_t bytes) { return p && reinterpret_cast<uintptr_t>(p) % bytes == 0; }
struct Span { const void* p; uint64_t bytes; };
bool intersects(Span a, Span b) {
    if (!a.p || !b.p || !a.bytes || !b.bytes) return false;
    const auto x=reinterpret_cast<uintptr_t>(a.p), y=reinterpret_cast<uintptr_t>(b.p);
    return x < y+b.bytes && y < x+a.bytes;
}
}
extern "C" uint32_t small_query_draft_gather_abi_version() { return 1; }
extern "C" const char* small_query_draft_gather_contract() {
    return "M1/M3; token INT32; positions/logits_indices INT64; mapping signed INT32/INT64; local/prefill INT32; oneAIV; exact integer placeholder; output token INT32/position INT64; no input mutation";
}
extern "C" int small_query_draft_gather_launch(void* stream, void* inputIds, void* positions,
    void* logitsIndices, void* mapping, void* localPositions, void* prefillLengths,
    void* draftSampled, void* gatheredPositions, uint64_t inputElements, uint64_t requestElements,
    uint32_t rows, uint32_t mappingBytes)
{
    if ((rows!=1 && rows!=3) || (mappingBytes!=4 && mappingBytes!=8) ||
        !inputElements || !requestElements || inputElements>UINT64_MAX/8 || requestElements>UINT64_MAX/4 ||
        !aligned(inputIds,4) || !aligned(positions,8) || !aligned(logitsIndices,8) ||
        !aligned(mapping,mappingBytes) || !aligned(localPositions,4) || !aligned(prefillLengths,4) ||
        !aligned(draftSampled,32) || !aligned(gatheredPositions,32)) return ACL_ERROR_INVALID_PARAM;
    const Span reads[]={{inputIds,inputElements*4},{positions,inputElements*8},{logitsIndices,rows*8U},
        {mapping,rows*mappingBytes},{localPositions,rows*4U},{prefillLengths,requestElements*4}};
    const Span writes[]={{draftSampled,rows*4U},{gatheredPositions,rows*8U}};
    for (auto w:writes) for (auto r:reads) if (intersects(w,r)) return ACL_ERROR_INVALID_PARAM;
    if (intersects(writes[0],writes[1])) return ACL_ERROR_INVALID_PARAM;
    return ACLRT_LAUNCH_KERNEL(small_query_draft_gather)(1,stream,(uint8_t*)inputIds,(uint8_t*)positions,
        (uint8_t*)logitsIndices,(uint8_t*)mapping,(uint8_t*)localPositions,(uint8_t*)prefillLengths,
        (uint8_t*)draftSampled,(uint8_t*)gatheredPositions,rows,mappingBytes);
}
