// SPDX-License-Identifier: Apache-2.0
#include "acl/acl.h"
#include "aclrtlaunch_single_token_balanced_dense_gemv.h"
extern "C" int single_token_balanced_dense_gemv_launch(void* stream,void* x,void* w,void* y){
    return ACLRT_LAUNCH_KERNEL(single_token_balanced_dense_gemv)(20,stream,(uint8_t*)x,(uint8_t*)w,(uint8_t*)y);
}
