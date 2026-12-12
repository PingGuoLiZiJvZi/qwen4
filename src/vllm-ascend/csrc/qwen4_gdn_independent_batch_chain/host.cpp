// SPDX-License-Identifier: Apache-2.0
#include "acl/acl.h"
#include "aclrtlaunch_qwen4_gdn_independent_batch_chain_v1.h"
#include "aclrtlaunch_qwen4_gdn_independent_batch_prefetch_v1.h"

extern "C" int qwen4_gdn_independent_batch_v1_launch(
    void* stream, void* x, void* history, void* cw, void* b, void* g,
    void* s, void* ix, void* a, void* bias, void* z, void* nw,
    void* recur, void* out, void* lengths,
    uint64_t stateStride, uint64_t historyStride, uint64_t slots, uint32_t prefetch) {
    if (prefetch > 1) return -1;
    if (prefetch) {
        return ACLRT_LAUNCH_KERNEL(qwen4_gdn_independent_batch_prefetch_v1)(32, stream,
            (uint8_t*)x, (uint8_t*)history, (uint8_t*)cw, (uint8_t*)b, (uint8_t*)g,
            (uint8_t*)s, (uint8_t*)ix, (uint8_t*)a, (uint8_t*)bias, (uint8_t*)z,
            (uint8_t*)nw, (uint8_t*)recur, (uint8_t*)out, (uint8_t*)lengths,
            stateStride, historyStride, slots);
    }
    return ACLRT_LAUNCH_KERNEL(qwen4_gdn_independent_batch_chain_v1)(32, stream,
        (uint8_t*)x, (uint8_t*)history, (uint8_t*)cw, (uint8_t*)b, (uint8_t*)g,
        (uint8_t*)s, (uint8_t*)ix, (uint8_t*)a, (uint8_t*)bias, (uint8_t*)z,
        (uint8_t*)nw, (uint8_t*)recur, (uint8_t*)out, (uint8_t*)lengths,
        stateStride, historyStride, slots);
}
