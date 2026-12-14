#pragma once
#include "common.h"

namespace b1 {
using F = LocalTensor<float>;
using B = LocalTensor<BF>;
// Indices in FP32 elements. Reserve the top 32 KiB for DMA staging and
// reduction scratch. Each operator reuses UB once its last DMA completes.
DEV F f(U offset = 0) { return F(TPosition::VECCALC, offset * 4, 49152 - offset); }
DEV B bf(U offset = 40960) { return B(TPosition::VECCALC, offset * 4, 98304 - offset * 2); }
DEV void v() { PipeBarrier<PIPE_V>(); }
DEV void wait() { PipeBarrier<PIPE_ALL>(); }
template<HardEvent event> DEV void fence() { SetFlag<event>(0); WaitFlag<event>(0); }
DEV void flush(IP ptr) { dcci(ptr, cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT); }
DEV void load(F dst, Ptr p, U n) {
    auto t = bf();
    DataCopy(t, gm(p), n);
    fence<HardEvent::MTE2_V>();
    Cast(dst, t, RoundMode::CAST_NONE, n);
    fence<HardEvent::V_MTE2>();
    v();
}
DEV void store(Ptr p, F x, U n) {
    auto t = bf();
    Cast(t, x, RoundMode::CAST_RINT, n);
    fence<HardEvent::V_MTE3>();
    auto y = gm(p);
    DataCopy(y, t, n);
    fence<HardEvent::MTE3_V>();
    fence<HardEvent::MTE3_MTE2>();
}
DEV void round_bf(F x, U n) {
    auto t = bf();
    Cast(t, x, RoundMode::CAST_RINT, n); v();
    Cast(x, t, RoundMode::CAST_NONE, n); v();
    fence<HardEvent::V_MTE2>();
}
DEV float scalar(F x) {
    fence<HardEvent::V_S>();
    return x.GetValue(0);
}
DEV float sum(F x, U n) {
    auto y = f(48000);
    ReduceSum(y, x, f(46080), n);
    return scalar(y);
}
DEV void sigmoid(F dst, F x, U n) {
    Muls(dst, x, -1.f, n); v();
    Exp(dst, dst, n); v();
    Adds(dst, dst, 1.f, n); v();
    Duplicate(f(32768), 1.f, n); v();
    Div(dst, f(32768), dst, n); v();
}
DEV void normalize(F x, U n, float factor, float eps) {
    auto t = f(28672), y = f(48000);
    Mul(t, x, x, n); v();
    ReduceSum(y, t, f(46080), n); v();
    Muls(y, y, factor, 1); v();
    Adds(y, y, eps, 1); v();
    Sqrt(y, y, 1); v();
    Muls(x, x, 1.f / scalar(y), n); v();
}
DEV void rms(F x, Ptr weights, U n, bool gemma) {
    auto w = f(24576);
    load(w, weights, n);
    normalize(x, n, 1.f / n, 1.e-6f);
    if (gemma) { Adds(w, w, 1.f, n); v(); }
    Mul(x, x, w, n); v();
}

// HC norm and residual injection, also used by draft RMSNorm (one stream).
FUNC void norm(Op op, U id) {
    U streams = op[4], row = id / streams;
    if (row >= 4) return;
    auto x = f(), y = f(H), w = f(2*H);
    auto raw = bf();
    Ptr p = (Ptr)op[1] + id * H;
    DataCopy(raw, gm(p), H);
    if (op[5]) DataCopy(raw[H], gm((Ptr)op[5] + row * H), H);
    if (op[2]) DataCopy(raw[2*H], gm((Ptr)op[2] + id % streams * H), H);
    if (op[6]) DataCopy(raw[3*H], gm((Ptr)op[6] + row * 16), 16);
    fence<HardEvent::MTE2_V>();
    Cast(x, raw, RoundMode::CAST_NONE, H);
    if (op[5]) Cast(y, raw[H], RoundMode::CAST_NONE, H);
    if (op[2]) Cast(w, raw[2*H], RoundMode::CAST_NONE, H);
    if (op[6]) Cast(f(3*H), raw[3*H], RoundMode::CAST_NONE, 16);
    v();
    if (op[5]) {
        if (op[6]) { Muls(y, y, scalar(f(3*H + id % streams)), H); v(); }
        Add(x, x, y, H); v();
        // One rounded residual is consumed by both the write and RMSNorm.
        auto residual = bf(45056);
        Cast(residual, x, RoundMode::CAST_RINT, H); v();
        fence<HardEvent::V_MTE3>();
        auto dst = gm(p);
        DataCopy(dst, residual, H);
        Cast(x, residual, RoundMode::CAST_NONE, H); v();
    }
    if (op[2]) {
        normalize(x, H, 1.f / H, 1.e-6f);
        if (streams == 4) { Adds(w, w, 1.f, H); v(); }
        // DFlash2 AddRmsNormBias (single-N, BF16) rounds before gamma.
        else if (op[5]) round_bf(x, H);
        Mul(x, x, w, H); v();
        store((Ptr)op[3] + id * H, x, H);
    }
}
FUNC void activate(Op op, U id) {
    if (id >= 4) return;
    auto x = f(), s = f(1024);
    U n = op[4];
    load(x, (Ptr)op[1] + id * n, n);
    Muls(x, x, 0.25f, n); v();
    sigmoid(s, x, n);
    Mul(x, x, s, 256); v();
    if (op[3]) { Muls(x[256], s[256], 2.f, 16); v(); }
    Cast(bf(), x, RoundMode::CAST_RINT, n);
    fence<HardEvent::V_MTE3>();
    auto low = gm((Ptr)op[2] + id * 256);
    DataCopy(low, bf(), 256);
    if (op[3]) {
        auto gate = gm((Ptr)op[3] + id * 16);
        DataCopy(gate, bf()[256], 16);
    }
}
FUNC void mix(Op op, U id) {
    if (id >= 32) return;
    U r = id / 8, col = id % 8 * 256;
    auto x = f(), g = f(1024);
    auto a = bf(), b = bf(41472);
    auto p = gm((Ptr)op[1] + r * 8192 + col), q = gm((Ptr)op[2] + r * 8192 + col);
    DataCopy(a, p, DataCopyParams{4, 16, 112, 0});
    DataCopy(b, q, DataCopyParams{4, 16, 112, 0});
    fence<HardEvent::MTE2_V>();
    Cast(x, a, RoundMode::CAST_NONE, 2048); v();
    sigmoid(g, g, 1024);
    Mul(x, x, g, 1024); v();
    for (U j = 1; j < 4; ++j) { Add(x, x, x[j * 256], 256); v(); }
    Muls(x, x, 0.25f, 256); v();
    store((Ptr)op[3] + id * 256, x, 256);
    if (op[4]) store((Ptr)op[4] + r * 10240 + col, x, 256);
}

// Gate + up -> SiLU(gate) * up, per active expert or per draft MLP row.
FUNC void swiglu(Op op, U id) {
    IP expert = (IP)op[3];
    if (expert) flush(expert);
    U n = expert ? 256 : 3072;
    U rows = expert ? 4 * expert[0] : 4;
    for (U i = id; i < rows; i += AIV) {
        auto x = f(), s = f(8192);
        load(x, (Ptr)op[1] + i * 2 * n, 2 * n);
        sigmoid(s, x, n);
        Mul(s, s, x, n); v();
        Mul(x, s, x[n], n); v();
        store((Ptr)op[2] + i * n, x, n);
    }
}
}
