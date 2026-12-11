#include <cstdint>
#include "acl/acl.h"
#include "aclrtlaunch_r113_joint_expert_gate_nz.h"
#include "aclrtlaunch_r113_joint_expert_down_nz.h"
extern "C" int r113_joint_gate_nz_launch(void* stream, void* source, void* routed,
    void* shared, void* ids, void* output, uint32_t ids64) {
    return ACLRT_LAUNCH_KERNEL(r113_joint_expert_gate_nz)(20,stream,
      (uint8_t*)source,(uint8_t*)routed,(uint8_t*)shared,(uint8_t*)ids,
      (uint8_t*)output,ids64);
}
extern "C" int r113_joint_down_nz_launch(void* stream, void* source, void* routed,
    void* shared, void* ids, void* output, uint32_t ids64) {
    return ACLRT_LAUNCH_KERNEL(r113_joint_expert_down_nz)(20,stream,
      (uint8_t*)source,(uint8_t*)routed,(uint8_t*)shared,(uint8_t*)ids,
      (uint8_t*)output,ids64);
}
