/**
 * Copyright (c) 2025 Tianjin University, Ltd.
 * Original causal convolution implementation: BSD 3-Clause License.
 * This fixed single-token adaptation retains the original tap/Silu/cast order.
 */
// Fixed-token subset of the original arch22 causal conv update order.
// Original provider: Tianjin University, BSD 3-Clause; see r46/vendor-conv.h.
#pragma once
#include "kernel_operator.h"
using namespace AscendC;
template<class StartState>
__aicore__ inline LocalTensor<bfloat16_t> prepare_conv_batch(
 GM_ADDR input,GM_ADDR history,GM_ADDR weight,uint64_t slot,uint64_t history_stride,
 uint32_t head,bool live,TEventID copyReady,TEventID historyDrained,StartState startState)
{
 constexpr uint32_t BASE=162240;
 LocalTensor<bfloat16_t> hist(TPosition::VECCALC,BASE,1152);
 LocalTensor<bfloat16_t> wh(TPosition::VECCALC,BASE+2304,1536);
 LocalTensor<bfloat16_t> current(TPosition::VECCALC,BASE+5376,384);
 LocalTensor<bfloat16_t> out(TPosition::VECCALC,BASE+6144,384);
 LocalTensor<float> wf(TPosition::VECCALC,BASE+6912,1536);
 LocalTensor<float> tmp(TPosition::VECCALC,BASE+13056,384);
 LocalTensor<float> acc(TPosition::VECCALC,BASE+14592,384);
 const uint32_t kh=head/2;
 GlobalTensor<bfloat16_t> x,h,w;
 x.SetGlobalBuffer((__gm__ bfloat16_t*)input);
 h.SetGlobalBuffer((__gm__ bfloat16_t*)history+slot*history_stride);
 w.SetGlobalBuffer((__gm__ bfloat16_t*)weight);
 if(live){
  for(uint32_t segment=0;segment<3;++segment){
   uint32_t channel=segment==0?kh*128:(segment==1?1024+kh*128:2048+head*128);
   DataCopy(hist[segment*128],h[channel],DataCopyParams{3,8,248,16});
   DataCopy(wh[segment*128],w[channel],DataCopyParams{4,8,248,16});
   DataCopy(current[segment*128],x[channel],128);
  }
  SetFlag<HardEvent::MTE2_V>(copyReady);WaitFlag<HardEvent::MTE2_V>(copyReady);
 }
 // All readers own old QK history in UB before the unique writer changes GM.
 CrossCoreSetFlag<0,PIPE_MTE2>(4);CrossCoreWaitFlag(4);
 if(!live)return out;
 startState();
 for(uint32_t segment=0;segment<3;++segment){
  if(segment<2 && (head&1))continue;
  uint32_t channel=segment==0?kh*128:(segment==1?1024+kh*128:2048+head*128);
  DataCopy(h[channel],hist[384+segment*128],DataCopyParams{2,8,16,248});
  DataCopy(h[8192+channel],current[segment*128],128);
 }
 Cast(wf,wh,RoundMode::CAST_NONE,1536);PipeBarrier<PIPE_V>();
 for(uint32_t tap=0;tap<4;++tap){
  Cast(tmp,tap==3?current:hist[tap*384],RoundMode::CAST_NONE,384);PipeBarrier<PIPE_V>();
  if(tap==0)Mul(acc,tmp,wf,384);
  else MulAddDst(acc,tmp,wf[tap*384],384);
  PipeBarrier<PIPE_V>();
 }
 Silu(tmp,acc,384);PipeBarrier<PIPE_V>();
 Cast(out,tmp,RoundMode::CAST_RINT,384);PipeBarrier<PIPE_V>();
 // Extra UB remains live until all final history stores have consumed inputs.
 SetFlag<HardEvent::MTE3_V>(historyDrained);WaitFlag<HardEvent::MTE3_V>(historyDrained);
 return out;
}
