#pragma once
#include "kernel_operator.h"
using namespace AscendC;
namespace b1 {
using BF = bfloat16_t;
using U = uint32_t;
using I = int32_t;
using L = uint64_t;
using Ptr = __gm__ BF*;
using IP = __gm__ I*;
using FP = __gm__ float*;
using Op = __gm__ const L*;
constexpr U AIC = 20, AIV = 40, H = 2048;
#define DEV __aicore__ inline
#define FUNC static __aicore__ __attribute__((noinline))
template<class T>
DEV GlobalTensor<T> gm(__gm__ T* ptr) {
    GlobalTensor<T> g;
    g.SetGlobalBuffer(ptr);
    return g;
}
}
