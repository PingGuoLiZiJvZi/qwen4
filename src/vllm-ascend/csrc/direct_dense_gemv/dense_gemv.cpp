// SPDX-License-Identifier: Apache-2.0
// Fixed BF16 single-token 2048 -> 6144 NZ projection; two L1/L0 slots.
#include "kernel_operator.h"
using namespace AscendC;
__aicore__ inline void run(GM_ADDR x,GM_ADDR w,GM_ADDR y) {
 constexpr uint32_t NT=64,n=6144;
 constexpr uint32_t K=2048, BK=16384/NT;
#define DIRECT_DENSE_STREAM_B 1
 LocalTensor<bfloat16_t> a1(TPosition::A1,0,K);
 LocalTensor<bfloat16_t> b1(TPosition::B1,4096,(DIRECT_DENSE_STREAM_B?2*BK:K)*NT);
 LocalTensor<bfloat16_t> a2(TPosition::A2,0,2*BK);
 LocalTensor<bfloat16_t> b2(TPosition::B2,0,2*BK*NT);
 LocalTensor<float> c(TPosition::CO1,0,16*NT);
 GlobalTensor<bfloat16_t> ax,bw,cy;
 ax.SetGlobalBuffer((__gm__ bfloat16_t*)x);
 DataCopyEnhancedParams vec;vec.blockMode=BlockMode::BLOCK_MODE_VECTOR;
 DataCopy(a1,ax,DataCopyParams{1,K/16,0,0},vec);
 for(uint32_t task=GetBlockIdx();task<n/NT;task+=GetBlockNum()) {
  bw.SetGlobalBuffer((__gm__ bfloat16_t*)w+task*NT*16);
  cy.SetGlobalBuffer((__gm__ bfloat16_t*)y+task*NT);
  if constexpr(DIRECT_DENSE_STREAM_B) {
   for(uint32_t slot=0;slot<2;++slot) {
    DataCopy(b1[slot*BK*NT],bw[slot*BK*n],DataCopyParams{BK/16,NT,(uint16_t)(n-NT),0});
    SetFlag<HardEvent::MTE2_MTE1>(slot);
   }
  } else {
   DataCopy(b1,bw,DataCopyParams{K/16,NT,(uint16_t)(n-NT),0});
   SetFlag<HardEvent::MTE2_MTE1>(0);WaitFlag<HardEvent::MTE2_MTE1>(0);
  }
  SetFlag<HardEvent::M_MTE1>(0);SetFlag<HardEvent::M_MTE1>(1);
  #pragma unroll
  for(uint32_t tile=0;tile<K/BK;++tile) {
   const uint32_t s=tile%2;
   if constexpr(DIRECT_DENSE_STREAM_B) WaitFlag<HardEvent::MTE2_MTE1>(s);
   WaitFlag<HardEvent::M_MTE1>(s);
   LoadData2DParams ap;ap.repeatTimes=BK/256;ap.srcStride=1;
   LoadData(a2[s*BK],a1[tile*BK],ap);
   // Match Matmul LoadToL0BLoad2D's transposed-B order: K blocks outer,
   // adjacent N blocks inner. The complete BKxNT L1 tile is contiguous.
   LoadData2DParams bp;bp.repeatTimes=BK*NT/256;bp.srcStride=1;
   LoadData(b2[s*BK*NT],b1[(DIRECT_DENSE_STREAM_B?s:tile)*BK*NT],bp);
   if constexpr(DIRECT_DENSE_STREAM_B) {
    SetFlag<HardEvent::MTE1_MTE2>(s);WaitFlag<HardEvent::MTE1_MTE2>(s);
    if(tile+2<K/BK) {
     DataCopy(b1[s*BK*NT],bw[(tile+2)*BK*n],DataCopyParams{BK/16,NT,(uint16_t)(n-NT),0});
     SetFlag<HardEvent::MTE2_MTE1>(s);
    }
   }
   SetFlag<HardEvent::MTE1_M>(s);WaitFlag<HardEvent::MTE1_M>(s);
   MmadParams mm;mm.m=1;mm.n=NT;mm.k=BK;mm.cmatrixInitVal=tile==0;
   Mmad(c,a2[s*BK],b2[s*BK*NT],mm);
   SetFlag<HardEvent::M_MTE1>(s);
  }
  WaitFlag<HardEvent::M_MTE1>(0);WaitFlag<HardEvent::M_MTE1>(1);
  SetFlag<HardEvent::M_FIX>(0);WaitFlag<HardEvent::M_FIX>(0);
  FixpipeParamsV220 fp(NT,1,16,NT,false);fp.quantPre=QuantMode_t::F322BF16;
  Fixpipe<bfloat16_t,float,CFG_ROW_MAJOR>(cy,c,fp);
  PipeBarrier<PIPE_ALL>();
 }
}
extern "C" __global__ __aicore__ void direct_dense_gemv(GM_ADDR x,GM_ADDR w,GM_ADDR y) {
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
 run(x,w,y);
}
