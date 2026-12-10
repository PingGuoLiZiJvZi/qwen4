#define TORCH_MODE
#include "recurrent_stage.h"
#include "conv.h"
using namespace AscendC;using namespace RecurrentGatedDeltaRule;
extern "C" __global__ __aicore__ void qwen4_gdn_sigmoid_chain_v1(
 GM_ADDR x,GM_ADDR history,GM_ADDR cw,GM_ADDR b,GM_ADDR g,GM_ADDR s,GM_ADDR ix,GM_ADDR a,GM_ADDR bias,
 GM_ADDR z,GM_ADDR nw,GM_ADDR recur,GM_ADDR out,GM_ADDR lengths,uint64_t stride,uint64_t history_stride,uint64_t slots){
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
 if ASCEND_IS_AIV {
  SetMaskNorm();
  GlobalTensor<int32_t> length;length.SetGlobalBuffer((__gm__ int32_t*)lengths);
  // The owner materializes zero-length idle graph rows; vendor Process skips them.
  if(length.GetValue(1)==0)return;
  GlobalTensor<int32_t> index;index.SetGlobalBuffer((__gm__ int32_t*)ix);
  const uint64_t slot=index.GetValue(0);
  // Live-request contract: 0 < slot < slots. Padding stays on original path.
  auto conv=prepare_conv(x,history,cw,slot,history_stride);
  if(GetBlockIdx()>=16)return;
  RecurrentGatedDeltaRuleTilingData td{};
  td.vectorCoreNum=16;td.scale=0.08838834764831845f;td.hasGama=1;td.hasDtBias=1;td.hasALog=1;
  td.stateStrides[0]=stride;td.stateStrides[1]=16384;td.stateStrides[2]=128;td.stateStrides[3]=1;
  td.taskCount=16;td.totalTokens=1;td.keyHeads=8;td.valueHeads=16;td.stateSlots=slots;td.batchSize=1;
  TPipe pipe;RGDR<bfloat16_t,bfloat16_t,bfloat16_t,true,true,true,false> op(&td);
  RGDRInitParams params{nullptr,nullptr,nullptr,b,s,nullptr,ix,g,nullptr,a,bias,recur};
  op.Init(params,&pipe);
  op.Calibrate<false>(z,nw,out,nullptr,slot,conv);
 }
}
