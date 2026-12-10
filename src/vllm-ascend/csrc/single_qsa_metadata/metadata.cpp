#include "kernel_operator.h"
using namespace AscendC;
__aicore__ inline int32_t add32(int32_t a,int32_t b) {return (int32_t)((uint32_t)a+(uint32_t)b);}
__aicore__ inline int32_t sub32(int32_t a,int32_t b) {return (int32_t)((uint32_t)a-(uint32_t)b);}
__aicore__ inline int32_t mul32(int32_t a,int32_t b) {return (int32_t)((uint32_t)a*(uint32_t)b);}
extern "C" __global__ __aicore__ void single_qsa_metadata_v2(
 GM_ADDR starts,GM_ADDR lengths,GM_ADDR common,GM_ADDR table,
 GM_ADDR req,GM_ADDR position,GM_ADDR visible,GM_ADDR slot,GM_ADDR work,
 uint32_t storage,uint32_t ratio,uint32_t circular,uint32_t columns,
 uint32_t table_stride,uint32_t host_mapped,uint32_t has_work,uint32_t common_element_bytes) {
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 const int32_t qs=ReadGmBypassDCache<int32_t>((__gm__ int32_t*)starts);
 const int32_t qe=ReadGmBypassDCache<int32_t>((__gm__ int32_t*)starts+1);
 const bool mapped=host_mapped>0;
 const int32_t seq=mapped?ReadGmBypassDCache<int32_t>((__gm__ int32_t*)lengths):0;
 const int32_t pos=mapped?sub32(seq,qe):-1;
 const int32_t pos1=add32(pos,1);
 int32_t v=pos1/(int32_t)ratio;
 const int32_t sv=seq/(int32_t)ratio;
 if(v>sv)v=sv;
 if(v<0)v=0;
 WriteGmBypassDCache<int32_t>((__gm__ int32_t*)req,0);
 WriteGmBypassDCache<int64_t>((__gm__ int64_t*)position,(int64_t)pos);
 WriteGmBypassDCache<int32_t>((__gm__ int32_t*)visible,v);
 if(circular>0) {
  int32_t result=-1;
  if(mapped && pos>=0 && (int64_t)circular>=qe && columns>0) {
   const int32_t page=ReadGmBypassDCache<int32_t>((__gm__ int32_t*)table);
   if(page>0)result=add32(mul32(page,(int32_t)circular),pos%(int32_t)circular);
  }
  WriteGmBypassDCache<int64_t>((__gm__ int64_t*)slot,(int64_t)result);
 } else if(ratio!=1) {
  int32_t result=-1;
  const int32_t cp=(pos>0?pos:0)/(int32_t)ratio;
  const uint32_t block=(uint32_t)cp/storage;
  // The owner supplies a signed INT32 or INT64 slot tensor. Read exactly
  // one element; accepting INT32 while loading 64 bits would read the next slot.
  int64_t cs=-1;
  if(mapped) {
   if(common_element_bytes==4)
    cs=(int64_t)ReadGmBypassDCache<int32_t>((__gm__ int32_t*)common);
   else
    cs=ReadGmBypassDCache<int64_t>((__gm__ int64_t*)common);
  }
  if(mapped && pos>=0 && pos1%(int32_t)ratio==0 && block<columns) {
   const int32_t page=ReadGmBypassDCache<int32_t>((__gm__ int32_t*)table+(uint64_t)block*table_stride);
   if(page>=0 && cs>=0)result=add32(mul32(page,(int32_t)storage),cp%(int32_t)storage);
  }
  WriteGmBypassDCache<int64_t>((__gm__ int64_t*)slot,(int64_t)result);
 }
 if(has_work) {
  const int32_t owner=sub32(qe,qs)>0?0:-1;
  WriteGmBypassDCache<int32_t>((__gm__ int32_t*)work,owner);
  WriteGmBypassDCache<int32_t>((__gm__ int32_t*)work+1,owner);
 }
 DataSyncBarrier<MemDsbT::DDR>();
}
