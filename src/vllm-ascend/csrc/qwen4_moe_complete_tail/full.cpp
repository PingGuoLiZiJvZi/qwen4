#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void qwen4_moe_complete_tail_v1(
 GM_ADDR source,GM_ADDR gate_weight,GM_ADDR projected,GM_ADDR probabilities,GM_ADDR output){
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 SetMaskNorm();SetVectorMask<float>(64);
 const uint32_t col=GetBlockIdx()*256;
 LocalTensor<bfloat16_t> sh(TPosition::VECCALC,0,2048),wh(TPosition::VECCALC,4096,2048);
 LocalTensor<bfloat16_t> rh(TPosition::VECCALC,8192,2048);
 LocalTensor<float> sf(TPosition::VECCALC,16384,2048),wf(TPosition::VECCALC,24576,2048);
 LocalTensor<float> rf(TPosition::VECCALC,32768,2048),pf(TPosition::VECCALC,40960,80);
 LocalTensor<bfloat16_t> ph(TPosition::VECCALC,41280,16),hh(TPosition::VECCALC,41312,256);
 LocalTensor<bfloat16_t> mid(TPosition::VECCALC,41824,256);
 LocalTensor<float> of(TPosition::VECCALC,42336,256),scratch(TPosition::VECCALC,43360,128);
 GlobalTensor<bfloat16_t> x,w,r,shared,y;GlobalTensor<float> p;
 x.SetGlobalBuffer((__gm__ bfloat16_t*)source);w.SetGlobalBuffer((__gm__ bfloat16_t*)gate_weight);
 r.SetGlobalBuffer((__gm__ bfloat16_t*)projected+col);
 shared.SetGlobalBuffer((__gm__ bfloat16_t*)projected+8*2048+col);
 p.SetGlobalBuffer((__gm__ float*)probabilities);y.SetGlobalBuffer((__gm__ bfloat16_t*)output+col);
 DataCopy(sh,x,2048);DataCopy(wh,w,2048);
 DataCopy(rh,r,DataCopyParams{8,16,112,0});DataCopy(hh,shared,256);DataCopy(pf,p,8);
 SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
 Cast<float,bfloat16_t,false>(sf,sh,RoundMode::CAST_NONE,MASK_PLACEHOLDER,32,{1,1,8,4});
 Cast<float,bfloat16_t,false>(wf,wh,RoundMode::CAST_NONE,MASK_PLACEHOLDER,32,{1,1,8,4});
 PipeBarrier<PIPE_V>();
 Mul<float,false>(sf,sf,wf,MASK_PLACEHOLDER,32,{1,1,1,8,8,8});PipeBarrier<PIPE_V>();
 // Match cached Triton gate: half folds 2048->1024->...->64, then VCADD.
 #pragma unroll
 for(uint32_t half=1024;half>=64;half>>=1){
  Add<float,false>(sf,sf,sf[half],MASK_PLACEHOLDER,half/64,{1,1,1,8,8,8});PipeBarrier<PIPE_V>();
 }
 WholeReduceSum<float,false>(scratch,sf,MASK_PLACEHOLDER,1,1,1,8);PipeBarrier<PIPE_V>();
 SetVectorMask<float>(1);
 Cast<bfloat16_t,float,false>(ph,scratch,RoundMode::CAST_RINT,MASK_PLACEHOLDER,1,{1,1,4,8});PipeBarrier<PIPE_V>();
 Cast<float,bfloat16_t,false>(scratch,ph,RoundMode::CAST_NONE,MASK_PLACEHOLDER,1,{1,1,8,4});PipeBarrier<PIPE_V>();
 Muls<float,false>(scratch,scratch,-1.f,MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();
 Exp<float,false>(scratch,scratch,MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();
 Adds<float,false>(scratch,scratch,1.f,MASK_PLACEHOLDER,1,{1,1,8,8});PipeBarrier<PIPE_V>();
 SetVectorMask<float>(64);Duplicate<float,false>(scratch[64],1.f,MASK_PLACEHOLDER,1,1,8);PipeBarrier<PIPE_V>();
 SetVectorMask<float>(1);
 Div<float,false>(scratch,scratch[64],scratch,MASK_PLACEHOLDER,1,{1,1,1,8,8,8});PipeBarrier<PIPE_V>();
 Cast<bfloat16_t,float,false>(ph,scratch,RoundMode::CAST_RINT,MASK_PLACEHOLDER,1,{1,1,4,8});PipeBarrier<PIPE_V>();
 Cast<float,bfloat16_t,false>(scratch,ph,RoundMode::CAST_NONE,MASK_PLACEHOLDER,1,{1,1,8,4});PipeBarrier<PIPE_V>();
 // Brcb's first block replicates scale to eight lanes, reused for every block.
 Brcb(scratch[64],scratch,1,{1,8});PipeBarrier<PIPE_V>();
 SetMaskNorm();SetVectorMask<float>(64);
 Cast<float,bfloat16_t,false>(rf,rh,RoundMode::CAST_NONE,MASK_PLACEHOLDER,32,{1,1,8,4});
 Cast(ph,pf,RoundMode::CAST_RINT,8);PipeBarrier<PIPE_V>();
 Cast(pf,ph,RoundMode::CAST_NONE,8);PipeBarrier<PIPE_V>();
 Brcb(pf[8],pf,1,{1,8});PipeBarrier<PIPE_V>();
 SetMaskNorm();SetVectorMask<float>(64);
 #pragma unroll
 for(uint32_t offset=0;offset<256;offset+=64)
  Mul<float,false>(rf[offset],rf[offset],pf[8],MASK_PLACEHOLDER,8,{1,1,0,32,32,1});
 PipeBarrier<PIPE_V>();
 // Match the existing eight-expert half-fold tree, not sequential accumulation.
 Add<float,false>(rf,rf,rf[1024],MASK_PLACEHOLDER,16,{1,1,1,8,8,8});PipeBarrier<PIPE_V>();
 Add<float,false>(rf,rf,rf[512],MASK_PLACEHOLDER,8,{1,1,1,8,8,8});PipeBarrier<PIPE_V>();
 Add<float,false>(rf,rf,rf[256],MASK_PLACEHOLDER,4,{1,1,1,8,8,8});PipeBarrier<PIPE_V>();
 Cast<bfloat16_t,float,false>(mid,rf,RoundMode::CAST_RINT,MASK_PLACEHOLDER,4,{1,1,4,8});PipeBarrier<PIPE_V>();
 Cast<float,bfloat16_t,false>(of,mid,RoundMode::CAST_NONE,MASK_PLACEHOLDER,4,{1,1,8,4});
 Cast<float,bfloat16_t,false>(wf,hh,RoundMode::CAST_NONE,MASK_PLACEHOLDER,4,{1,1,8,4});PipeBarrier<PIPE_V>();
 Mul<float,false>(wf,wf,scratch[64],MASK_PLACEHOLDER,4,{1,1,0,8,8,0});PipeBarrier<PIPE_V>();
 Cast<bfloat16_t,float,false>(mid,wf,RoundMode::CAST_RINT,MASK_PLACEHOLDER,4,{1,1,4,8});PipeBarrier<PIPE_V>();
 Cast<float,bfloat16_t,false>(wf,mid,RoundMode::CAST_NONE,MASK_PLACEHOLDER,4,{1,1,8,4});PipeBarrier<PIPE_V>();
 Add<float,false>(of,of,wf,MASK_PLACEHOLDER,4,{1,1,1,8,8,8});PipeBarrier<PIPE_V>();
 Cast<bfloat16_t,float,false>(mid,of,RoundMode::CAST_RINT,MASK_PLACEHOLDER,4,{1,1,4,8});
 SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
 DataCopy(y,mid,256);PipeBarrier<PIPE_ALL>();
}
