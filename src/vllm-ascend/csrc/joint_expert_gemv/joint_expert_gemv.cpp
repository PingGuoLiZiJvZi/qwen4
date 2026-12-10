// Direct local expert BF16 GEMV with contiguous K, no permutation.
#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void joint_expert_gemv(
    GM_ADDR source, GM_ADDR weight, GM_ADDR expert_ids, GM_ADDR output,
    uint32_t reduction, uint32_t width, uint32_t output_tile, uint32_t shared_input, uint32_t ids_are_int64,
    GM_ADDR workspace, GM_ADDR tiling_ptr, GM_ADDR shared_weight)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    using Input = matmul::MatmulType<TPosition::GM, CubeFormat::VECTOR, bfloat16_t>;
    using Weight = matmul::MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, true>;
    using Output = matmul::MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
    const uint32_t tiles = width / output_tile;
    GlobalTensor<int32_t> ids32;
    GlobalTensor<int64_t> ids64;
    ids32.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(expert_ids));
    ids64.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(expert_ids));
    GlobalTensor<bfloat16_t> a, b, c;
    AscendC::tiling::TCubeTiling tiling;
    auto words = reinterpret_cast<uint32_t*>(&tiling);
    auto gm_words = reinterpret_cast<__gm__ uint32_t*>(tiling_ptr);
    for (uint32_t i = 0; i < sizeof(tiling)/sizeof(uint32_t); ++i) {
        words[i] = gm_words[i];
    }
    TPipe pipe;
    matmul::Matmul<Input, Weight, Output> mm;
    SetSysWorkspace(workspace);
    REGIST_MATMUL_OBJ(&pipe, workspace, mm);
    mm.Init(&tiling);
    for (uint32_t task = GetBlockIdx(); task < 9 * tiles; task += GetBlockNum()) {
        const uint32_t row = task / tiles;
        const uint32_t column = (task % tiles) * output_tile;
        const int32_t expert = row == 8 ? 0 : (ids_are_int64 ? static_cast<int32_t>(ids64.GetValue(row)) : ids32.GetValue(row));
        a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(source)
                          + (shared_input ? 0 : row * reduction));
        b.SetGlobalBuffer((row == 8 ? reinterpret_cast<__gm__ bfloat16_t*>(shared_weight)
                          : reinterpret_cast<__gm__ bfloat16_t*>(weight) + static_cast<int64_t>(expert) * reduction * width)
                          + column * reduction);
        c.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output) + row * width + column);
        mm.SetTensorA(a);
        mm.SetTensorB(b, true);
        mm.IterateAll(c);
        mm.End();
    }
}
