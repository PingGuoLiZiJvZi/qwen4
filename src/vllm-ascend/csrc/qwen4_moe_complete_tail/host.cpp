#include "acl/acl.h"
#include "aclrtlaunch_qwen4_moe_complete_tail_v1.h"
extern "C" int qwen4_moe_complete_tail_v1_launch(void* stream,void* x,void* weight,void* projected,void* probabilities,void* output){
 return ACLRT_LAUNCH_KERNEL(qwen4_moe_complete_tail_v1)(8,stream,(uint8_t*)x,(uint8_t*)weight,(uint8_t*)projected,(uint8_t*)probabilities,(uint8_t*)output);
}
