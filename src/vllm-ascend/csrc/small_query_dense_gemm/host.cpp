#include "acl/acl.h"
#include "aclrtlaunch_small_query_dense.h"
extern "C" int small_query_dense_launch(void* stream, void* x, void* w, void* y, uint32_t rows) {
    if (rows < 2 || rows > 4) return ACL_ERROR_INVALID_PARAM;
    return ACLRT_LAUNCH_KERNEL(small_query_dense)(20, stream, (uint8_t*)x, (uint8_t*)w, (uint8_t*)y, rows);
}
