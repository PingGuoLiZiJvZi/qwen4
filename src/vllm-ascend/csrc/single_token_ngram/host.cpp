// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "acl/acl.h"
#include "aclrtlaunch_ngram_context_native.h"
#include "aclrtlaunch_ngram_ids_native.h"

extern "C" int single_token_ngram_context_launch(void* stream, void* output, void* mapping,
    void* lengths, void* history, uint32_t capacity, uint32_t live,
    uint32_t rows, uint32_t columns, uint64_t stride, int32_t eos)
{
    return ACLRT_LAUNCH_KERNEL(ngram_context_native)(1, stream,
        (uint8_t*)output, (uint8_t*)mapping, (uint8_t*)lengths, (uint8_t*)history,
        capacity, live, rows, columns, stride, eos);
}

extern "C" int single_token_ngram_ids_launch(void* stream, void* input, void* starts, void* context,
    void* multipliers, void* sizes, void* offsets, void* output,
    uint32_t requests, int32_t eos)
{
    return ACLRT_LAUNCH_KERNEL(ngram_ids_native)(16, stream,
        (uint8_t*)input, (uint8_t*)starts, (uint8_t*)context, (uint8_t*)multipliers,
        (uint8_t*)sizes, (uint8_t*)offsets, (uint8_t*)output, requests, eos);
}
