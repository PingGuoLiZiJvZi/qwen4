// Independent requests: nine unchanged per-head tasks per row.
#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void qwen4_independent_batch_main_prepare(GM_ADDR projection,GM_ADDR qw,GM_ADDR kw,GM_ADDR cache,GM_ADDR pos,GM_ADDR indices,GM_ADDR q,GM_ADDR k,GM_ADDR gate,float eps,uint64_t axisStride,uint64_t tokenStride,uint32_t cacheRows){
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 const uint32_t row=GetBlockIdx()/9;const uint32_t head=GetBlockIdx()%9;const bool isQuery=head<8;
 LocalTensor<bfloat16_t> h(TPosition::VECCALC,0,1280);
 LocalTensor<float> f(TPosition::VECCALC,2560,1536);
 LocalTensor<uint32_t> ix(TPosition::VECCALC,8704,64);
 LocalTensor<int64_t> pp(TPosition::VECCALC,8960,12);
 GlobalTensor<bfloat16_t> xg,wg,cg,yg,gg;GlobalTensor<int64_t> pg;GlobalTensor<uint32_t> ig;
 xg.SetGlobalBuffer((__gm__ bfloat16_t*)projection+row*4608+(isQuery?head*512:4096));
 wg.SetGlobalBuffer((__gm__ bfloat16_t*)(isQuery?qw:kw));cg.SetGlobalBuffer((__gm__ bfloat16_t*)cache);
 yg.SetGlobalBuffer((__gm__ bfloat16_t*)(isQuery?q:k)+row*(isQuery?2048:256)+(isQuery?head*256:0));gg.SetGlobalBuffer((__gm__ bfloat16_t*)gate+row*2048+head*256);
 pg.SetGlobalBuffer((__gm__ int64_t*)pos);ig.SetGlobalBuffer((__gm__ uint32_t*)indices);
 for(uint32_t axis=0;axis<3;axis++)DataCopyPad(pp[axis*4],pg[axis*axisStride+row*tokenStride],DataCopyExtParams{1,8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
 DataCopy(h,xg,256);DataCopy(h[256],wg,256);DataCopy(ix,ig,64);
 if(isQuery)DataCopy(h[512],xg[256],256);
 SetFlag<HardEvent::MTE2_S>(0);WaitFlag<HardEvent::MTE2_S>(0);
 for(uint32_t axis=0;axis<3;axis++){
  int64_t row=pp.GetValue(axis*4);if(row<0)row+=cacheRows;
  // Owner proves the same valid Torch indexing domain as cache[positions].
  DataCopy(h[768+axis*64],cg[row*64],64);
 }
 SetFlag<HardEvent::MTE2_V>(0);WaitFlag<HardEvent::MTE2_V>(0);
 Cast(f,h,RoundMode::CAST_NONE,512);Cast(f[512],h[768],RoundMode::CAST_NONE,192);
 PipeBarrier<PIPE_V>();
 Adds(f[256],f[256],1.f,256);Mul(f[768],f,f,256);Gather(f[704],f[512],ix,0,64);
 PipeBarrier<PIPE_V>();Add(f[768],f[768],f[896],128);
 PipeBarrier<PIPE_V>();Add(f[768],f[768],f[832],64);
 PipeBarrier<PIPE_V>();WholeReduceSum(f[1024],f[768],64,1,1,1,8);
 PipeBarrier<PIPE_V>();Muls(f[1024],f[1024],1.f/256,1);
 PipeBarrier<PIPE_V>();Adds(f[1024],f[1024],eps,1);
 PipeBarrier<PIPE_V>();Sqrt(f[1024],f[1024],1);
 PipeBarrier<PIPE_V>();Duplicate(f[1088],1.f,8);
 PipeBarrier<PIPE_V>();Div(f[1024],f[1088],f[1024],1);
 PipeBarrier<PIPE_V>();Brcb(f[1152],f[1024],1,{1,8});
 PipeBarrier<PIPE_V>();Mul(f,f,f[1152],64,4,{1,1,0,8,8,0});
 PipeBarrier<PIPE_V>();Mul(f,f,f[256],256);
 PipeBarrier<PIPE_V>();Cast(h,f,RoundMode::CAST_RINT,256);
 PipeBarrier<PIPE_V>();Cast(f,h,RoundMode::CAST_NONE,64);
 PipeBarrier<PIPE_V>();Mul(f[1216],f,f[704],32);Mul(f[1248],f[32],f[736],32);Mul(f[1280],f[32],f[704],32);Mul(f[1312],f,f[736],32);
 PipeBarrier<PIPE_V>();Sub(f,f[1216],f[1248],32);Add(f[32],f[1280],f[1312],32);
 PipeBarrier<PIPE_V>();Cast(h,f,RoundMode::CAST_RINT,64);
 SetFlag<HardEvent::V_MTE3>(0);WaitFlag<HardEvent::V_MTE3>(0);
 DataCopy(yg,h,256);if(isQuery)DataCopy(gg,h[512],256);
 PipeBarrier<PIPE_ALL>();
}
