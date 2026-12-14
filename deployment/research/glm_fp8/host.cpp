#include "acl/acl.h"
#include "aclrtlaunch_glm_moe.h"

extern "C" int launch(void* stream, uint8_t* args, uint32_t mode) {
    return ACLRT_LAUNCH_KERNEL(glm_moe)(20, stream, args, mode);
}
