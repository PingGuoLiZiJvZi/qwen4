// Independent-request4-head rows. Original M1 norm math/rounding is unchanged.
#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void qwen4_decode_indexer_norm_rows(GM_ADDR x,GM_ADDR weight,GM_ADDR cache,GM_ADDR pos,GM_ADDR indices,GM_ADDR out,float eps,uint32_t maximum,uint32_t mrope,uint32_t pos64,uint64_t axisStride,uint64_t inputTokenStride,uint64_t positionTokenStride,uint32_t rows) {
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 const uint32_t row=GetBlockIdx()/4,head=GetBlockIdx()%4;
 if((rows!=2&&rows!=4&&rows!=8)||row>=rows)return;
 LocalTensor<bfloat16_t> h(TPosition::VECCALC,0,512);
 LocalTensor<float> f(TPosition::VECCALC,1024,1024);
 LocalTensor<uint32_t> idx(TPosition::VECCALC,5120,64);
 LocalTensor<int64_t> positions(TPosition::VECCALC,5376,12);
 LocalTensor<int32_t> positions32(TPosition::VECCALC,5376,24);
 GlobalTensor<bfloat16_t> xx,ww,cc,yy;GlobalTensor<int64_t> pp;GlobalTensor<uint32_t> ii;
 xx.SetGlobalBuffer((__gm__ bfloat16_t*)x+(uint64_t)row*inputTokenStride+head*128);ww.SetGlobalBuffer((__gm__ bfloat16_t*)weight);cc.SetGlobalBuffer((__gm__ bfloat16_t*)cache);yy.SetGlobalBuffer((__gm__ bfloat16_t*)out+GetBlockIdx()*128);pp.SetGlobalBuffer((__gm__ int64_t*)pos+(uint64_t)row*positionTokenStride);ii.SetGlobalBuffer((__gm__ uint32_t*)indices);
 // Three independent scalar metadata elements, each in its own 32B UB
 // block. Caller supplies element stride; preserve INT64 before clamping.
 for(uint32_t axis=0;axis<(mrope?3:1);++axis){
  if(pos64) DataCopyPad(positions[axis*4],pp[axis*axisStride],DataCopyExtParams{1,8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
  else {GlobalTensor<int32_t> p32;p32.SetGlobalBuffer((__gm__ int32_t*)pos+(uint64_t)row*positionTokenStride);DataCopyPad(positions32[axis*8],p32[axis*axisStride],DataCopyExtParams{1,4,0,0,0},DataCopyPadExtParams<int32_t>{false,0,0,0});}
 }
 DataCopy(h,xx,128);DataCopy(h[128],ww,128);DataCopy(idx,ii,64);
 SetFlag<HardEvent::MTE2_S>(0);WaitFlag<HardEvent::MTE2_S>(0);
 for(uint32_t axis=0;axis<3;++axis) {
  int64_t row=pos64?positions.GetValue(mrope?axis*4:0):(int64_t)positions32.GetValue(mrope?axis*8:0);if(row<0)row=0;if(row>maximum)row=maximum;
  DataCopy(h[256+axis*64],cc[row*64],64);
 }
 SetFlag<HardEvent::MTE2_V>(0);WaitFlag<HardEvent::MTE2_V>(0);
 Cast(f,h,RoundMode::CAST_NONE,256);Cast(f[256],h[256],RoundMode::CAST_NONE,192);
 PipeBarrier<PIPE_V>();
 Adds(f[128],f[128],1.f,128);Mul(f[512],f,f,128);Gather(f[448],f[256],idx,0,64);
 PipeBarrier<PIPE_V>();
 WholeReduceSum<float>(f[640],f[512],64,2,1,1,8);
 PipeBarrier<PIPE_V>();WholeReduceSum<float>(f[648],f[640],2,1,1,1,8);
 PipeBarrier<PIPE_V>();Muls(f[648],f[648],1.f/128,1);
 PipeBarrier<PIPE_V>();Adds(f[648],f[648],eps,1);
 PipeBarrier<PIPE_V>();Sqrt(f[648],f[648],1);
 PipeBarrier<PIPE_V>();Duplicate(f[656],1.f,8);
 PipeBarrier<PIPE_V>();Div(f[648],f[656],f[648],1);
 PipeBarrier<PIPE_V>();Brcb(f[704],f[648],1,{1,8});
 PipeBarrier<PIPE_V>();Mul(f,f,f[704],64,2,{1,1,0,8,8,0});
 PipeBarrier<PIPE_V>();Mul(f,f,f[128],128);
 PipeBarrier<PIPE_V>();Cast(h,f,RoundMode::CAST_RINT,128);
 PipeBarrier<PIPE_V>();Cast(f,h,RoundMode::CAST_NONE,64);
 PipeBarrier<PIPE_V>();
 Mul(f[512],f,f[448],32);Mul(f[544],f[32],f[480],32);
 Mul(f[576],f[32],f[448],32);Mul(f[608],f,f[480],32);
 PipeBarrier<PIPE_V>();Cast(h[256],f[512],RoundMode::CAST_RINT,128);
 PipeBarrier<PIPE_V>();Cast(f[512],h[256],RoundMode::CAST_NONE,128);
 PipeBarrier<PIPE_V>();Sub(f,f[512],f[544],32);Add(f[32],f[576],f[608],32);
 PipeBarrier<PIPE_V>();Cast(h,f,RoundMode::CAST_RINT,64);
 SetFlag<HardEvent::V_MTE3>(0);WaitFlag<HardEvent::V_MTE3>(0);
 DataCopy(yy,h,128);PipeBarrier<PIPE_ALL>();
}
