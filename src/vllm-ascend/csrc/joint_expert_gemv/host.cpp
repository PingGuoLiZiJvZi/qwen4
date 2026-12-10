#include <cstdint>
#include <cstdio>
#include <cstring>
#include "acl/acl.h"
#include "aclrtlaunch_joint_expert_gemv.h"
#include "aclrtlaunch_joint_expert_down_raw.h"
#include "aclrtlaunch_joint_expert_gate_raw.h"
#include "tiling/matmul/matmul_tiling.h"
#include "tiling/platform/platform_ascendc.h"

extern "C" int joint_expert_make_tiling(int reduction, int output_tile, int base_k,
                               void* destination, int capacity)
{
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance("Ascend910B4-1");
    if (!platform) return -2;
    matmul_tiling::MatmulApiTiling builder(*platform);
    builder.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::VECTOR,
                     matmul_tiling::DataType::DT_BF16);
    builder.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                     matmul_tiling::DataType::DT_BF16, true);
    builder.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                     matmul_tiling::DataType::DT_BF16);
    builder.SetShape(1, output_tile, reduction);
    builder.SetOrgShape(1, output_tile, reduction);
    builder.SetBias(false);
    builder.SetBufferSpace(-1, -1, -1);
    if (base_k > 0) {
        const int preferred_n = 16384 / base_k;
        const int code = builder.SetFixSplit(16, output_tile < preferred_n ? output_tile : preferred_n, base_k);
        if (code != 0) return -5;
    }
    AscendC::tiling::TCubeTiling tiling{};
    if (builder.GetTiling(tiling) != 0) return -3;
    if (capacity < static_cast<int>(sizeof(tiling))) return -4;
    std::memcpy(destination, &tiling, sizeof(tiling));
    std::printf("Joint expert GEMV tiling K=%d N=%d baseM=%d baseN=%d baseK=%d bytes=%zu\n",
                reduction, output_tile, tiling.baseM, tiling.baseN, tiling.baseK, sizeof(tiling));
    std::fflush(stdout);
    return sizeof(tiling);
}

extern "C" uint64_t joint_expert_workspace_bytes()
{
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance("Ascend910B4-1");
    return platform ? platform->GetLibApiWorkSpaceSize() : 0;
}

extern "C" int joint_expert_launch(void* stream,void* source,void* weight,void* shared_weight,void* ids,void* output,
                            uint32_t reduction,uint32_t width,uint32_t shared_input,uint32_t ids_are_int64,
                            void* workspace,void* tiling)
{
 const uint32_t tasks=9*(width/256);
 return ACLRT_LAUNCH_KERNEL(joint_expert_gemv)(tasks<20?tasks:20,stream,
  (uint8_t*)source,(uint8_t*)weight,(uint8_t*)ids,(uint8_t*)output,
  reduction,width,256,shared_input,ids_are_int64,(uint8_t*)workspace,(uint8_t*)tiling,(uint8_t*)shared_weight);
}

// Fixed BF16 [9,256] @ selected ND weights -> [9,2048], dynamic IDs.
extern "C" int joint_expert_down_raw_launch(
    void* stream, void* source, void* weight, void* shared_weight,
    void* ids, void* output, uint32_t ids_are_int64)
{
    constexpr uint32_t cube_blocks = 20;
    return ACLRT_LAUNCH_KERNEL(joint_expert_down_raw)(cube_blocks, stream,
        static_cast<uint8_t*>(source), static_cast<uint8_t*>(weight),
        static_cast<uint8_t*>(shared_weight), static_cast<uint8_t*>(ids),
        static_cast<uint8_t*>(output), ids_are_int64);
}

// Fixed BF16 [1,2048] @ selected ND weights -> [9,512], dynamic IDs.
extern "C" int joint_expert_gate_raw_launch(
    void* stream, void* source, void* weight, void* shared_weight,
    void* ids, void* output, uint32_t ids_are_int64)
{
    constexpr uint32_t cube_blocks = 20;
    return ACLRT_LAUNCH_KERNEL(joint_expert_gate_raw)(cube_blocks, stream,
        static_cast<uint8_t*>(source), static_cast<uint8_t*>(weight),
        static_cast<uint8_t*>(shared_weight), static_cast<uint8_t*>(ids),
        static_cast<uint8_t*>(output), ids_are_int64);
}
