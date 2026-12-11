// SPDX-License-Identifier: Apache-2.0
#include "acl/acl.h"
uint32_t launch_and_profiling_m3_shared_gate_tail(uint64_t,uint32_t,void*,void**,uint32_t);
struct Arguments {void *source,*weight,*shared,*routed,*out,*overflow;};
static_assert(sizeof(Arguments)==48,"CANN ABI changed");
extern "C" int m3_shared_gate_tail_launch(void* stream,void* source,void* weight,void* shared,void* routed,void* out,void* overflow) {
    if(!source||!weight||!shared||!routed||!out||!overflow)return ACL_ERROR_INVALID_PARAM;
    Arguments args{source,weight,shared,routed,out,overflow};
    return launch_and_profiling_m3_shared_gate_tail(0,24,stream,reinterpret_cast<void**>(&args),sizeof(args));
}
