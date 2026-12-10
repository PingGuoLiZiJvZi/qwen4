// Fixed-shape opt-in Qwen4 decode kernel. Other layouts use the original path.
#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void qwen4_decode_scores(GM_ADDR query,GM_ADDR cache,GM_ADDR weights,GM_ADDR table,GM_ADDR lengths,GM_ADDR scores,uint64_t pageStride,uint32_t groups){
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 const uint32_t core=GetBlockIdx(), cores=GetBlockNum();
 int32_t visible=*(__gm__ int32_t*)lengths/4;if(visible>(int32_t)groups)visible=groups;if(visible<0)visible=0;
 LocalTensor<float> out(TPosition::VECCALC,45056,32),init(TPosition::VECCALC,45184,256);
 GlobalTensor<float> all;all.SetGlobalBuffer((__gm__ float*)scores+core*32);
 Duplicate(init,-__builtin_inff(),256);
 SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
 DataCopyPad(all,init,DataCopyExtParams{(uint16_t)(groups/32/cores),128,0,(cores-1)*128,0});
 for(uint32_t block=core;block*32<(uint32_t)visible;block+=cores){
 GlobalTensor<float> dest;dest.SetGlobalBuffer((__gm__ float*)scores+block*32);
 LocalTensor<bfloat16_t> kh(TPosition::VECCALC,0,4096),qh(TPosition::VECCALC,8192,512);
 LocalTensor<float> k(TPosition::VECCALC,9216,4096),q(TPosition::VECCALC,25600,512),tmp(TPosition::VECCALC,27648,4096),dot(TPosition::VECCALC,44032,32),pad(TPosition::VECCALC,45184,32);
 int32_t page=((__gm__ int32_t*)table)[block];
 GlobalTensor<bfloat16_t> kg,qg;kg.SetGlobalBuffer((__gm__ bfloat16_t*)cache+(uint64_t)page*pageStride);qg.SetGlobalBuffer((__gm__ bfloat16_t*)query);
 DataCopy(kh,kg,4096);DataCopy(qh,qg,512);
 SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
 Cast(k,kh,RoundMode::CAST_NONE,4096);Cast(q,qh,RoundMode::CAST_NONE,512);Duplicate(out,0.f,32);
 PipeBarrier<PIPE_V>();
 #pragma unroll
 for(uint32_t head=0;head<4;head++){
  SetVectorMask<float>(64);
  Mul<float,false>(tmp,k,q[head*128],MASK_PLACEHOLDER,32,{1,1,1,16,16,0});
  Mul<float,false>(tmp[64],k[64],q[head*128+64],MASK_PLACEHOLDER,32,{1,1,1,16,16,0});
  PipeBarrier<PIPE_V>();
  Add<float,false>(tmp,tmp,tmp[64],MASK_PLACEHOLDER,32,{1,1,1,16,16,16});
  PipeBarrier<PIPE_V>();
  WholeReduceSum<float,false>(dot,tmp,MASK_PLACEHOLDER,32,1,1,16);
  PipeBarrier<PIPE_V>();Maxs(dot,dot,0.f,32);
  PipeBarrier<PIPE_V>();float weight=((__gm__ float*)weights)[head];Muls(dot,dot,weight,32);
  PipeBarrier<PIPE_V>();Add(out,out,dot,32);PipeBarrier<PIPE_V>();
 }
 uint32_t count=visible-block*32;if(count>32)count=32;
 if(count<32){SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);DataCopyPad(dest,out,DataCopyExtParams{1,count*4,0,0,0});}
 else{SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);DataCopy(dest,out,32);}
 PipeBarrier<PIPE_ALL>();
 }
 PipeBarrier<PIPE_ALL>();
}
