#pragma once
#include "kernel_operator.h"
using namespace AscendC;
namespace b2 {
using BF = bfloat16_t;
using U = uint32_t;
using L = uint64_t;
using I = int32_t;
using P = __gm__ BF*;
using IP = __gm__ I*;
using FP = __gm__ float*;
using LP = __gm__ L*;
using Op = __gm__ const L*;
constexpr U H = 2048, M = 8, AIC = 20, AIV = 40;
#define DEV __aicore__ inline
#define FUNC static __aicore__ __attribute__((noinline))
#define VEC PipeBarrier<PIPE_V>()
#define ALL PipeBarrier<PIPE_ALL>()
template<class T>
DEV GlobalTensor<T> gm(__gm__ T* ptr) {
    GlobalTensor<T> g;
    g.SetGlobalBuffer(ptr);
    return g;
}
DEV void fresh(IP ptr) {
    dcci(ptr, cache_line_t::ENTIRE_DATA_CACHE, dcci_dst_t::CACHELINE_OUT);
}
}
