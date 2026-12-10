#include <cstdint>
#include "acl/acl.h"
#include "aclrtlaunch_prepare_rope_positions_native.h"
extern "C" int single_token_rope_v2_launch(void* stream,void* output,void* prefill,void* delta,
                          void* mapping,void* starts,void* lengths,void* input,
                          uint64_t outStride,uint64_t reqStride,uint64_t axisStride,uint32_t mapping64) {
    return ACLRT_LAUNCH_KERNEL(prepare_rope_positions_native)(1,stream,(uint8_t*)output,(uint8_t*)prefill,
        (uint8_t*)delta,(uint8_t*)mapping,(uint8_t*)starts,(uint8_t*)lengths,
        (uint8_t*)input,outStride,reqStride,axisStride,mapping64);
}
