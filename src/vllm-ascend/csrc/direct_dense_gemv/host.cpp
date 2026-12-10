// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "acl/acl.h"
#include "aclrtlaunch_direct_dense_gemv.h"

extern "C" int direct_dense_gemv_launch(void* stream, void* x, void* weight, void* output)
{
    return ACLRT_LAUNCH_KERNEL(direct_dense_gemv)(20, stream,
        static_cast<uint8_t*>(x), static_cast<uint8_t*>(weight), static_cast<uint8_t*>(output));
}
