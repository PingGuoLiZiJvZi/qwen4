// SPDX-License-Identifier: Apache-2.0
#include "acl/acl.h"
uint32_t launch_and_profiling_small_query_embedding(uint64_t,uint32_t,void*,void**,uint32_t);
struct Arguments {void *ids,*weight,*output;int64_t start,end;uint32_t rows,idBytes;void *overflow;};
static_assert(sizeof(Arguments)==56,"CANN argument ABI changed");
extern "C" int small_query_embedding_launch(void* stream,void* ids,void* weight,void* output,
 int64_t start,int64_t end,uint32_t rows,uint32_t idBytes,void* overflow) {
 if((rows!=1 && rows!=3)||(idBytes!=4 && idBytes!=8)||end<=start||!ids||!weight||!output||!overflow)
  return ACL_ERROR_INVALID_PARAM;
 Arguments args{ids,weight,output,start,end,rows,idBytes,overflow};
 return launch_and_profiling_small_query_embedding(0,rows,stream,reinterpret_cast<void**>(&args),sizeof(args));
}
