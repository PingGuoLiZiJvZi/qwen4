// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void small_query_embedding(
 GM_ADDR ids,GM_ADDR weight,GM_ADDR output,int64_t start,int64_t end,
 uint32_t rows,uint32_t idBytes)
{
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 const uint32_t row=GetBlockIdx();
 if(row>=rows)return;
 LocalTensor<uint16_t> embedding(TPosition::VECCALC,32,2048);
 int64_t token;
 if(idBytes==8) {
  GlobalTensor<int64_t> input;input.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(ids));
  LocalTensor<int64_t> metadata(TPosition::VECCALC,0,4);
  DataCopyPad(metadata,input,DataCopyExtParams{1,rows*8,0,0,0},DataCopyPadExtParams<int64_t>{false,0,0,0});
  SetFlag<HardEvent::MTE2_S>(0);WaitFlag<HardEvent::MTE2_S>(0);token=metadata.GetValue(row);
 } else {
  GlobalTensor<int32_t> input;input.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ids));
  LocalTensor<int32_t> metadata(TPosition::VECCALC,0,8);
  DataCopyPad(metadata,input,DataCopyExtParams{1,rows*4,0,0,0},DataCopyPadExtParams<int32_t>{false,0,0,0});
  SetFlag<HardEvent::MTE2_S>(0);WaitFlag<HardEvent::MTE2_S>(0);token=metadata.GetValue(row);
 }
 if(token>=start && token<end) {
  GlobalTensor<uint16_t> w;w.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(weight)+(token-start)*2048);
  DataCopy(embedding,w,2048);
  SetFlag<HardEvent::MTE2_MTE3>(0);WaitFlag<HardEvent::MTE2_MTE3>(0);
 } else {
  Duplicate(embedding,static_cast<uint16_t>(0),2048);
  SetFlag<HardEvent::V_MTE3>(0);WaitFlag<HardEvent::V_MTE3>(0);
 }
 GlobalTensor<uint16_t> out;out.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(output)+row*2048);
 DataCopy(out,embedding,2048);PipeBarrier<PIPE_ALL>();
}
