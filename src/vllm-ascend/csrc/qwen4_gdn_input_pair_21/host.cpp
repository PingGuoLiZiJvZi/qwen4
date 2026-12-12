// SPDX-License-Identifier: Apache-2.0
#include "acl/acl.h"
#include "aclrtlaunch_qwen4_gdn_input_pair_21.h"
extern "C" int qwen4_gdn_input_pair_21_launch(
    void* stream, void* x, void* main_weight, void* ba_weight, void* main_out, void* ba_out) {
    if (!stream || !x || !main_weight || !ba_weight || !main_out || !ba_out) return 100000;
    return ACLRT_LAUNCH_KERNEL(qwen4_gdn_input_pair_21)(21, stream,
        (uint8_t*)x, (uint8_t*)main_weight, (uint8_t*)ba_weight, (uint8_t*)main_out, (uint8_t*)ba_out);
}
