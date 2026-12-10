#include "kernel_operator.h"
#include "../candidate-source/generic_block_sparse_attention_tilingkey.h"
#include "fixed_tiling.h"
namespace NpuArch {}
#include "../candidate-source/generic_block_sparse_attention_kernel_interface.cpp"
extern "C" __global__ __aicore__ void r45_gbsa(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR idx,GM_ADDR count,GM_ADDR meta,GM_ADDR cu,GM_ADDR lengths,GM_ADDR table,GM_ADDR out,GM_ADDR workspace,GM_ADDR tiling) {
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
 GbsaInferIntfRegularArch22Impl<bfloat16_t,float,float,NpuArch::Epilogue::LseMode::NONE,true,true,true>(q,k,v,idx,count,meta,cu,nullptr,nullptr,lengths,table,out,nullptr,workspace,tiling);
}
