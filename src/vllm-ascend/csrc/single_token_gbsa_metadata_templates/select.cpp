// SPDX-License-Identifier: Apache-2.0
// Only canonical pinned-provider M1 schedules. Caller proves saved-tail generation.
#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void single_token_gbsa_metadata_select(
    GM_ADDR effective, GM_ADDR count, GM_ADDR bank, GM_ADDR output) {
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 TPipe pipe; TBuf<TPosition::VECCALC> bytes;
 pipe.InitBuffer(bytes, 4160);
 auto control=bytes.Get<int32_t>();
 GlobalTensor<int32_t> lengthGm,countGm,bankGm,outGm;
 lengthGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(effective));
 countGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(count));
 bankGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(bank));
 outGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(output));
 // Both controls are rewritten by this invocation's original GBSA row producer.
 DataCopyPad(control,lengthGm,DataCopyExtParams{1,4,0,0,0},DataCopyPadExtParams<int32_t>{false,0,0,0});
 DataCopyPad(control[8],countGm,DataCopyExtParams{1,4,0,0,0},DataCopyPadExtParams<int32_t>{false,0,0,0});
 SetFlag<HardEvent::MTE2_S>(EVENT_ID0); WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
 const uint32_t visible=static_cast<uint32_t>(control.GetValue(0));
 const uint32_t actualCount=static_cast<uint32_t>(control.GetValue(8));
 const uint32_t slot=actualCount*4U+(visible&3U);
 auto payload=control[16];
 DataCopy(payload,bankGm[slot*1024U],1024U);
 SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
 DataCopy(outGm,payload,1024U);
}
