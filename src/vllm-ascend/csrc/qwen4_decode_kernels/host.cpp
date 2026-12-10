#include <cstdint>
#include "acl/acl.h"
#include "aclrtlaunch_qwen4_decode_pack.h"
#include "aclrtlaunch_qwen4_decode_scores.h"
#include "aclrtlaunch_qwen4_decode_norm.h"
extern "C" int qwen4_decode_pack_launch(void* stream,void* ids,void* pos,void* seq,void* req,void* out,uint32_t p64,uint32_t r64,uint32_t requests){
 return ACLRT_LAUNCH_KERNEL(qwen4_decode_pack)(1,stream,(uint8_t*)ids,(uint8_t*)pos,(uint8_t*)seq,(uint8_t*)req,(uint8_t*)out,p64,r64,requests);
}
extern "C" int qwen4_decode_scores_launch(void* stream,void* q,void* cache,void* weights,void* table,void* lengths,void* out,uint64_t pageStride,uint32_t groups){
 return ACLRT_LAUNCH_KERNEL(qwen4_decode_scores)(groups<1024?groups/32:32,stream,(uint8_t*)q,(uint8_t*)cache,(uint8_t*)weights,(uint8_t*)table,(uint8_t*)lengths,(uint8_t*)out,pageStride,groups);
}
extern "C" int qwen4_decode_norm_strided_launch(void* stream,void* x,void* w,void* cache,void* pos,void* indices,void* out,float eps,uint32_t maximum,uint32_t heads,uint32_t mrope,uint32_t pos64,uint64_t axisStride){
 return ACLRT_LAUNCH_KERNEL(qwen4_decode_norm)(heads,stream,(uint8_t*)x,(uint8_t*)w,(uint8_t*)cache,(uint8_t*)pos,(uint8_t*)indices,(uint8_t*)out,eps,maximum,mrope,pos64,axisStride);
}
