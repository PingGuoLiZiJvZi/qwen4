#include "acl/acl.h"
#include "aclrtlaunch_qsa_selection_native.h"
extern "C" int qwen4_qsa_selection_launch(void* stream,void* scores,void* indices,void* position,void* lengths,void* requests,void* compact,void* sparse,void* count){return ACLRT_LAUNCH_KERNEL(qsa_selection_native)(1,stream,(uint8_t*)scores,(uint8_t*)indices,(uint8_t*)position,(uint8_t*)lengths,(uint8_t*)requests,(uint8_t*)compact,(uint8_t*)sparse,(uint8_t*)count);}
