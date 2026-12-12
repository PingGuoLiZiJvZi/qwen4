// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "acl/acl.h"
#include "aclrtlaunch_qwen4_decode_indexer_norm_rows.h"
extern "C" int qwen4_indexer_norm_rows_launch(
    void* stream,void* x,void* weight,void* cache,void* positions,void* indices,void* output,
    float eps,uint32_t maximum,uint32_t rows,uint32_t mrope,uint32_t pos64,
    uint64_t axisStride,uint64_t inputTokenStride,uint64_t positionTokenStride) {
 if((rows!=2&&rows!=4&&rows!=8)||(inputTokenStride!=512&&inputTokenStride!=640)||!positionTokenStride)return 1;
 return ACLRT_LAUNCH_KERNEL(qwen4_decode_indexer_norm_rows)(
     rows*4,stream,(uint8_t*)x,(uint8_t*)weight,(uint8_t*)cache,(uint8_t*)positions,
     (uint8_t*)indices,(uint8_t*)output,eps,maximum,mrope,pos64,axisStride,
     inputTokenStride,positionTokenStride,rows);
}
