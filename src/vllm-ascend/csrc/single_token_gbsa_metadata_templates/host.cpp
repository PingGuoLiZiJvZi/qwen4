// SPDX-License-Identifier: Apache-2.0
#include "acl/acl.h"
#include "aclrtlaunch_single_token_gbsa_metadata_select.h"
extern "C" int single_token_gbsa_metadata_select_launch(void* stream,void* effective,void* count,void* bank,void* output) {
 return ACLRT_LAUNCH_KERNEL(single_token_gbsa_metadata_select)(1,stream,(uint8_t*)effective,(uint8_t*)count,(uint8_t*)bank,(uint8_t*)output);
}
