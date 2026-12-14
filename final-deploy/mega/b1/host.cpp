#include "acl/acl.h"
#include "aclrtlaunch_qwen4_mega_b1.h"

extern "C" int launch(void* stream, uint8_t* ops, uint32_t size, uint8_t* trace) {
    return ACLRT_LAUNCH_KERNEL(qwen4_mega_b1)(20, stream, ops, size, trace);
}
