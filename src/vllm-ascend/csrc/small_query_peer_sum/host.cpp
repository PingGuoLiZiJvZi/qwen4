// SPDX-License-Identifier: Apache-2.0
#include "acl/acl.h"
uint32_t launch_and_profiling_m3_peer_sum(uint64_t,uint32_t,void*,void**,uint32_t);
struct Arguments{void *a,*b,*out,*overflow;};
static_assert(sizeof(Arguments)==32,"CANN argument ABI changed");
extern "C" int m3_peer_sum_launch(void* stream,void* a,void* b,void* out,void* overflow) {
 Arguments args{a,b,out,overflow};
 return launch_and_profiling_m3_peer_sum(0,3,stream,reinterpret_cast<void**>(&args),sizeof(args));
}
