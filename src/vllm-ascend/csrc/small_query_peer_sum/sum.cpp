// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void m3_peer_sum(GM_ADDR left,GM_ADDR right,GM_ADDR output) {
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 const uint32_t offset=GetBlockIdx()*2048;
 GlobalTensor<bfloat16_t> a,b,y;
 a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(left)+offset);
 b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(right)+offset);
 y.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output)+offset);
 LocalTensor<bfloat16_t> h(TPosition::VECCALC,0,4096);
 LocalTensor<float> f(TPosition::VECCALC,8192,4096);
 DataCopy(h,a,2048);DataCopy(h[2048],b,2048);
 SetFlag<HardEvent::MTE2_V>(0);WaitFlag<HardEvent::MTE2_V>(0);
 Cast(f,h,RoundMode::CAST_NONE,4096);PipeBarrier<PIPE_V>();
 Add(f,f,f[2048],2048);PipeBarrier<PIPE_V>();
 Cast(h,f,RoundMode::CAST_RINT,2048);
 SetFlag<HardEvent::V_MTE3>(0);WaitFlag<HardEvent::V_MTE3>(0);
 DataCopy(y,h,2048);PipeBarrier<PIPE_ALL>();
}
