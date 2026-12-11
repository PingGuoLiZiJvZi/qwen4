// SPDX-License-Identifier: Apache-2.0
// One AIV owns one M3 token and 256 final output features. No cross-core sync.
#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void m3_shared_gate_tail(
    GM_ADDR source, GM_ADDR gateWeight, GM_ADDR shared, GM_ADDR routed, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t row = GetBlockIdx() / 8, column = (GetBlockIdx() % 8) * 256;
    LocalTensor<bfloat16_t> h(TPosition::VECCALC, 0, 4608);
    LocalTensor<float> f(TPosition::VECCALC, 9216, 4736);
    GlobalTensor<bfloat16_t> x, w, s, r, y;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(source) + row * 2048);
    w.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gateWeight));
    s.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(shared) + row * 2048 + column);
    r.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(routed) + row * 2048 + column);
    y.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output) + row * 2048 + column);
    DataCopy(h, x, 2048); DataCopy(h[2048], w, 2048);
    DataCopy(h[4096], s, 256); DataCopy(h[4352], r, 256);
    SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
    Cast(f, h, RoundMode::CAST_NONE, 2048);
    Cast(f[2048], h[2048], RoundMode::CAST_NONE, 2048);
    PipeBarrier<PIPE_V>();
    Mul(f, f, f[2048], 2048);
    PipeBarrier<PIPE_V>();
#pragma unroll
    for (uint32_t half = 1024; half >= 64; half >>= 1) {
        Add(f, f, f[half], half);
        PipeBarrier<PIPE_V>();
    }
    WholeReduceSum<float>(f[4608], f, 64, 1, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    // Explicit BF16 gate dot and sigmoid boundaries of the original CANN chain.
    Cast(h, f[4608], RoundMode::CAST_RINT, 1);
    PipeBarrier<PIPE_V>();
    Cast(f[4608], h, RoundMode::CAST_NONE, 1);
    PipeBarrier<PIPE_V>();
    Muls(f[4608], f[4608], -1.0f, 1);
    Duplicate(f[4616], 1.0f, 8);
    PipeBarrier<PIPE_V>();
    Exp(f[4608], f[4608], 1);
    PipeBarrier<PIPE_V>();
    Adds(f[4608], f[4608], 1.0f, 1);
    PipeBarrier<PIPE_V>();
    Div(f[4608], f[4616], f[4608], 1);
    PipeBarrier<PIPE_V>();
    Cast(h, f[4608], RoundMode::CAST_RINT, 1);
    PipeBarrier<PIPE_V>();
    Cast(f[4608], h, RoundMode::CAST_NONE, 1);
    PipeBarrier<PIPE_V>();
    Brcb(f[4624], f[4608], 1, {1, 8});
    Cast(f[4096], h[4096], RoundMode::CAST_NONE, 512);
    PipeBarrier<PIPE_V>();
    Mul(f[4096], f[4096], f[4624], 64, 4, {1,1,0,8,8,0});
    PipeBarrier<PIPE_V>();
    Cast(h[4096], f[4096], RoundMode::CAST_RINT, 256);
    PipeBarrier<PIPE_V>();
    Cast(f[4096], h[4096], RoundMode::CAST_NONE, 256);
    PipeBarrier<PIPE_V>();
    Add(f[4096], f[4096], f[4352], 256);
    PipeBarrier<PIPE_V>();
    Cast(h[4096], f[4096], RoundMode::CAST_RINT, 256);
    SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(y, h[4096], 256);
    PipeBarrier<PIPE_ALL>();
}
