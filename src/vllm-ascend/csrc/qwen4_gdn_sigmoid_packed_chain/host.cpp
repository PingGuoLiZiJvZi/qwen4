#include "acl/acl.h"
#include "aclrtlaunch_qwen4_gdn_sigmoid_packed_chain_v1.h"
extern "C" int qwen4_gdn_sigmoid_chain_v1_launch(void* stream,void* x,void* h,void* cw,void* b,void* g,void* s,void* ix,
 void* a,void* bias,void* z,void* nw,void* recur,void* out,void* lengths,uint64_t stride,uint64_t history_stride,uint64_t slots){
 return ACLRT_LAUNCH_KERNEL(qwen4_gdn_sigmoid_packed_chain_v1)(16,stream,(uint8_t*)x,(uint8_t*)h,(uint8_t*)cw,(uint8_t*)b,(uint8_t*)g,(uint8_t*)s,(uint8_t*)ix,(uint8_t*)a,(uint8_t*)bias,(uint8_t*)z,(uint8_t*)nw,(uint8_t*)recur,(uint8_t*)out,(uint8_t*)lengths,stride,history_stride,slots);
}
