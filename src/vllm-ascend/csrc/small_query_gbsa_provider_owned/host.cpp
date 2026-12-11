#include "acl/acl.h"
#include "aclrtlaunch_small_query_gbsa_owned.h"
extern "C" int small_query_gbsa_owned_launch(void* stream, void* q, void* k, void* v, void* idx, void* count,
    void* meta, void* cu, void* lengths, void* table, void* out, void* workspace, void* tiling) {
    return ACLRT_LAUNCH_KERNEL(small_query_gbsa_owned)(20, stream, (uint8_t*)q, (uint8_t*)k, (uint8_t*)v,
        (uint8_t*)idx, (uint8_t*)count, (uint8_t*)meta, (uint8_t*)cu, (uint8_t*)lengths,
        (uint8_t*)table, (uint8_t*)out, (uint8_t*)workspace, (uint8_t*)tiling);
}
