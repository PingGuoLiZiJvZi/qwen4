// SPDX-License-Identifier: Apache-2.0
#include "acl/acl.h"
#include "aclrtlaunch_qwen4_independent_batch_main_prepare.h"
extern "C" int qwen4_independent_batch_main_prepare_launch(
    void* stream, void* projection, void* qw, void* kw, void* cache,
    void* pos, void* indices, void* q, void* k, void* gate,
    float eps, uint64_t axisStride, uint64_t tokenStride,
    uint32_t cacheRows, uint32_t rows) {
    if (rows != 1 && rows != 2 && rows != 4 && rows != 8) return 1;
    return ACLRT_LAUNCH_KERNEL(qwen4_independent_batch_main_prepare)(
        9 * rows, stream, (uint8_t*)projection, (uint8_t*)qw,
        (uint8_t*)kw, (uint8_t*)cache, (uint8_t*)pos,
        (uint8_t*)indices, (uint8_t*)q, (uint8_t*)k, (uint8_t*)gate,
        eps, axisStride, tokenStride, cacheRows);
}
