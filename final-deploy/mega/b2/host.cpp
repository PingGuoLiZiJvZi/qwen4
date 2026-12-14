#include "acl/acl.h"
#include "aclrtlaunch_qwen4_mega_b2.h"

extern "C" int launch(void* stream, uint8_t* ops, uint32_t size, uint8_t* trace, uint32_t epoch) {
    return ACLRT_LAUNCH_KERNEL(qwen4_mega_b2)(20, stream, ops, size, trace, epoch);
}
