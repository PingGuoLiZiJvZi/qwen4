// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
using namespace AscendC;
__aicore__ inline int64_t div4(int64_t x){return x>=0?x/4:-((-x+3)/4);}
__aicore__ inline void merge4(LocalTensor<float> dst,LocalTensor<float> src,uint16_t width,uint16_t repeat){
 uint16_t lengths[4]={width,width,width,width};
 MrgSort4Info info(lengths,false,15,repeat);
 // CANN9.3 constructor ignores repeatTimesIn; assign the actual field.
 info.repeatTimes=repeat;
 MrgSort(dst,MrgSortSrcList<float>(src,src[width*2],src[width*4],src[width*6]),info);
 PipeBarrier<PIPE_V>();
}
extern "C" __global__ __aicore__ void qsa_selection_native(GM_ADDR scores,GM_ADDR index_table,GM_ADDR positions,GM_ADDR lengths,GM_ADDR requests,GM_ADDR compact,GM_ADDR sparse,GM_ADDR count){
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 LocalTensor<float> input(TPosition::VECCALC,0,8192),sorted(TPosition::VECCALC,65536,16384),tmp(TPosition::VECCALC,131072,16384);
 LocalTensor<uint32_t> indices(TPosition::VECCALC,32768,8192);
 GlobalTensor<float> sg;sg.SetGlobalBuffer((__gm__ float*)scores);
 GlobalTensor<uint32_t> ig;ig.SetGlobalBuffer((__gm__ uint32_t*)index_table);
 int32_t visibleScores=*(__gm__ int32_t*)lengths/4;
 if(visibleScores<0)visibleScores=0;if(visibleScores>8192)visibleScores=8192;
 uint32_t sortWidth=512;while(sortWidth<(uint32_t)visibleScores)sortWidth*=2;
 DataCopy(input,sg,sortWidth);DataCopy(indices,ig,sortWidth);
 SetFlag<HardEvent::MTE2_V>(0);WaitFlag<HardEvent::MTE2_V>(0);
 uint32_t repeats=sortWidth/32;
 if(repeats>255){Sort32(sorted,input,indices,255);Sort32(sorted[8160*2],input[8160],indices[8160],1);}
 else Sort32(sorted,input,indices,repeats);
 PipeBarrier<PIPE_V>();
 uint16_t width=32;bool inSorted=true;
 while(width<sortWidth){
  LocalTensor<float> src=inSorted?sorted:tmp;LocalTensor<float> dst=inSorted?tmp:sorted;
  uint16_t queues=sortWidth/width;
  uint16_t lens[4]={width,width,width,width};
  MrgSort4Info info(lens,false,queues==2?3:15,queues==2?1:queues/4);info.repeatTimes=queues==2?1:queues/4;
  MrgSort(dst,MrgSortSrcList<float>(src,src[width*2],src[width*4],src[width*6]),info);PipeBarrier<PIPE_V>();
  width*=queues==2?2:4;inSorted=!inSorted;
 }
 if(!inSorted){DataCopy(sorted,tmp,sortWidth*2);PipeBarrier<PIPE_V>();}
 Extract(input,indices,sorted,16);PipeBarrier<PIPE_V>();
 int64_t position=*(__gm__ int64_t*)positions;
 int32_t request=*(__gm__ int32_t*)requests;
 int64_t sequence=*(__gm__ int32_t*)lengths;
 int64_t plen=request==0?sequence:0;
 int64_t groups=div4(position+1);if(groups>plen/4)groups=plen/4;if(groups>512)groups=512;if(groups<0)groups=0;
 int64_t start=div4(position+1)*4;
 int64_t tail=position+1-start;if(tail>3)tail=3;if(tail>plen-start)tail=plen-start;if(tail<0)tail=0;
 LocalTensor<int32_t> fill(TPosition::VECCALC,8192,2056);
 Duplicate(fill,-1,2056);
 SetFlag<HardEvent::V_S>(0);WaitFlag<HardEvent::V_S>(0);
 for(uint32_t j=0;j<3;j++)fill.SetValue(512+j,j<(uint32_t)tail?(int32_t)(start+j):-1);
 GlobalTensor<int32_t> cg;cg.SetGlobalBuffer((__gm__ int32_t*)compact);
 SetFlag<HardEvent::S_MTE3>(0);WaitFlag<HardEvent::S_MTE3>(0);
 DataCopyPad(cg,fill,DataCopyExtParams{1,2051*4,0,0,0});
 // Overlapping GM stores must finish in issue order (CANN DataCopy contract).
 PipeBarrier<PIPE_MTE3>();
 if(groups)DataCopyPad(cg,indices.ReinterpretCast<int32_t>(),DataCopyExtParams{1,(uint32_t)groups*4,0,0,0});
 PipeBarrier<PIPE_ALL>();
 // Reproduce GBSA validity and ascending logical-group ordering, preserving
 // the saved compact-tail visibility rather than inventing a later tail.
 int64_t current=position+1;if(current<0)current=0;if(current>sequence)current=sequence;
 int64_t visible=tail?start+tail:current/4*4;
 LocalTensor<float> ramp(TPosition::VECCALC,8192,512),ones(TPosition::VECCALC,10240,512),valid(TPosition::VECCALC,12288,512),sum(TPosition::VECCALC,14336,64);
 LocalTensor<uint8_t> mask(TPosition::VECCALC,16384,64),prefixMask(TPosition::VECCALC,16448,64);
 DataCopy(indices[512],ig,512);
 SetFlag<HardEvent::MTE2_V>(0);WaitFlag<HardEvent::MTE2_V>(0);
 Cast(input,indices.ReinterpretCast<int32_t>(),RoundMode::CAST_NONE,512);
 Cast(ramp,indices[512].ReinterpretCast<int32_t>(),RoundMode::CAST_NONE,512);
 Duplicate(ones,1.f,512);PipeBarrier<PIPE_V>();
 CompareScalar(mask,input,(float)(visible/4),CMPMODE::LT,512);
 CompareScalar(prefixMask,ramp,(float)groups,CMPMODE::LT,512);PipeBarrier<PIPE_V>();
 And(mask.ReinterpretCast<uint16_t>(),mask.ReinterpretCast<uint16_t>(),prefixMask.ReinterpretCast<uint16_t>(),32);PipeBarrier<PIPE_V>();
 Select(valid,mask,ones,0.f,SELMODE::VSEL_TENSOR_SCALAR_MODE,512);
 Muls(input,input,-1.f,512);PipeBarrier<PIPE_V>();
 Select(input,mask,input,-1000000000.f,SELMODE::VSEL_TENSOR_SCALAR_MODE,512);PipeBarrier<PIPE_V>();
 WholeReduceSum(sum,valid,64,8,1,1,8);PipeBarrier<PIPE_V>();
 WholeReduceSum(sum,sum,8,1,1,1,8);PipeBarrier<PIPE_V>();
 SetFlag<HardEvent::V_S>(0);WaitFlag<HardEvent::V_S>(0);uint32_t kept=(uint32_t)sum.GetValue(0);
 Sort32(sorted,input,indices[512],16);PipeBarrier<PIPE_V>();
 merge4(tmp,sorted,32,4);merge4(sorted,tmp,128,1);
 Extract(input,indices,sorted,16);PipeBarrier<PIPE_V>();Muls(input,input,-1.f,512);PipeBarrier<PIPE_V>();
 LocalTensor<int32_t> finalIds(TPosition::VECCALC,18432,512),empty(TPosition::VECCALC,20480,512),countLocal(TPosition::VECCALC,22528,8);
 Cast(finalIds,input,RoundMode::CAST_RINT,512);Duplicate(empty,-1,512);
 SetFlag<HardEvent::V_MTE3>(0);WaitFlag<HardEvent::V_MTE3>(0);
 GlobalTensor<int32_t> sp,ct;sp.SetGlobalBuffer((__gm__ int32_t*)sparse);ct.SetGlobalBuffer((__gm__ int32_t*)count);
 DataCopy(sp,empty,512);
 // Prevent the initial -1 fill from overwriting the later valid IDs.
 PipeBarrier<PIPE_MTE3>();
 if(kept)DataCopyPad(sp,finalIds,DataCopyExtParams{1,kept*4,0,0,0});
 countLocal.SetValue(0,kept);SetFlag<HardEvent::S_MTE3>(0);WaitFlag<HardEvent::S_MTE3>(0);
 DataCopyPad(ct,countLocal,DataCopyExtParams{1,4,0,0,0});PipeBarrier<PIPE_ALL>();
}
