// Fixed-shape opt-in Qwen4 decode kernel. Other layouts use the original path.
#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void qwen4_decode_pack(GM_ADDR ids,GM_ADDR pos,GM_ADDR seq,GM_ADDR req,GM_ADDR out,uint32_t pos64,uint32_t req64,uint32_t requests){
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 // Single-token fast path; widths 512 group IDs + three open-group tokens.
 GlobalTensor<int32_t> src,dst;
 src.SetGlobalBuffer((__gm__ int32_t*)ids);dst.SetGlobalBuffer((__gm__ int32_t*)out);
 int64_t position=pos64?*(__gm__ int64_t*)pos:*(__gm__ int32_t*)pos;
 int64_t request=req64?*(__gm__ int64_t*)req:*(__gm__ int32_t*)req;
 int64_t length=(request>=0&&request<requests)?((__gm__ int32_t*)seq)[request]:0;
 int64_t groups=(position+1)/4; if(groups>length/4)groups=length/4;
 if(groups>512)groups=512;if(groups<0)groups=0;
 int64_t start=((position+1)/4)*4;
 int64_t tail=position+1-start;if(tail>3)tail=3;if(tail>length-start)tail=length-start;if(tail<0)tail=0;
 LocalTensor<int32_t> raw(TPosition::VECCALC,0,1024), compact(TPosition::VECCALC,4096,512), fill(TPosition::VECCALC,6144,520);
 DataCopy(raw,src,1024);
 Duplicate(fill,-1,520);
 SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
 uint64_t retained=0;GatherMask(compact,raw,(uint8_t)1,false,0,{1,16,8,0},retained);
 // Finish vector production before Scalar finalizes the tail. No MTE3
 // reader may observe fill until all its final values have been written.
 SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
 for(uint32_t i=0;i<3;i++)fill.SetValue(512+i,i<tail?(int32_t)(start+i):-1);
 SetFlag<HardEvent::S_MTE3>(EVENT_ID0);WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
 DataCopyPad(dst,fill,DataCopyExtParams{1,515*4,0,0,0});
 if(groups) DataCopyPad(dst,compact,DataCopyExtParams{1,(uint32_t)groups*4,0,0,0});
 PipeBarrier<PIPE_ALL>();
}
