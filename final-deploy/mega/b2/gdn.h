#pragma once
#include "vector.h"
namespace b2 {
constexpr U GIN = 6208;

// Normalized Q and K are shared by two value heads. Compute them once
// on the convolution owner. Follow the fused recurrent operator's FP32
// reciprocal square-root refinement, including its order of rounding.
DEV void prepareQK(F x, bool query) {
    F sq = f(4096), v = f(5120), inv = f(5136), corr = f(5152);
    Mul(sq, x, x, 1024); VEC;
    Add(sq[64], sq, sq[64], 64, 8, {1,1,1,16,16,16}); VEC;
    WholeReduceSum(v, sq[64], 64, 8, 1, 1, 16); VEC;
    Adds(v, v, 1.e-6f, 8); VEC;
    Rsqrt(inv, v, 8); VEC;
    for (U t = 0; t < 3; ++t) {
        Mul(corr, inv, inv, 8); VEC;
        Mul(corr, corr, v, 8); VEC;
        Muls(corr, corr, -.5f, 8); VEC;
        Adds(corr, corr, 1.5f, 8); VEC;
        Mul(inv, inv, corr, 8); VEC;
    }
    ALL;
    for (U j = 0; j < 8; ++j) Muls(x[j*128], x[j*128], inv.GetValue(j), 128);
    VEC;
    if (query) { Muls(x, x, .08838834764831845f, 1024); VEC; }
}

// The eight remaining vector cores handle one row each. Preserve the
// small correction log(1+x) loses when 1+x rounds to one.
DEV void prepareGates(Op p, U row) {
    F beta = f(0), a = f(16), alog = f(32), bias = f(48), t = f(64), den = f(80);
    read((P)p[6], alog, 32);
    read((P)p[3] + row * GIN + 6144, beta, 32);
    Exp(alog, alog, 16);
    Abs(t, beta, 16); Mins(beta, beta, 0.f, 16); VEC;
    Muls(t, t, -1.f, 16); Exp(beta, beta, 16); VEC;
    Exp(t, t, 16); VEC;
    Adds(t, t, 1.f, 16); VEC;
    Div(beta, beta, t, 16); VEC;
    Add(a, a, bias, 16); VEC;
    Abs(t, a, 16); VEC;
    Muls(t, t, -1.f, 16); VEC;
    Exp(t, t, 16); VEC;
    Adds(den, t, 1.f, 16); VEC;
    Adds(bias, den, -1.f, 16); VEC;
    Sub(t, t, bias, 16); VEC;
    Div(t, t, den, 16); VEC;
    Ln(den, den, 16); Maxs(a, a, 0.f, 16); VEC;
    Add(t, t, den, 16); VEC;
    Add(a, a, t, 16); VEC;
    Mul(a, a, alog, 16); VEC;
    Muls(a, a, -1.f, 16); VEC;
    Exp(a, a, 16); ALL;
    DataCopy(gm((FP)p[7] + M * H + row * 32), beta, 32); ALL;
}

// Each request owns seven rows. Writes to [L,L+4) never touch [L-3,L).
FUNC void causalConv(Op p) {
    U id = GetBlockIdx(), b = id / 16, offset = id % 16 * 256;
    if (b >= 2) { prepareGates(p, id - 32); return; }
    IP lengths = (IP)p[1];
    fresh(lengths);
    U length = lengths[b];
    P history = (P)p[2] + b * 7 * 4096 + offset;
    for (U j = 0; j < 3; ++j)
        DataCopy(buf()[j * 256], gm(history + (length + 4 + j) % 7 * 4096), 256);
    DataCopy(buf()[768], gm((P)p[3] + b * 4 * GIN + offset), DataCopyParams{4,16,(GIN-256)/16,0});
    DataCopy(buf()[1792], gm((P)p[4] + offset), DataCopyParams{4,16,240,0});
    ALL;
    Cast(f(0), buf(), RoundMode::CAST_NONE, 2816);
    for (U j = 0; j < 4; ++j)
        DataCopy(gm(history + (length + j) % 7 * 4096), buf()[768 + j * 256], 256);
    ALL;
    for (U j = 0; j < 4; ++j) {
        F acc = f(3072 + j * 256);
        Mul(acc, f(j * 256), f(1792), 256); VEC;
        for (U t = 1; t < 4; ++t) {
            MulAddDst(acc, f((j + t) * 256), f(1792 + t * 256), 256); VEC;
        }
    }
    Silu(f(0), f(3072), 1024); VEC;
    Cast(buf(), f(0), RoundMode::CAST_RINT, 1024); ALL;
    DataCopy(gm((P)p[5] + b * 4 * 4096 + offset), buf(), DataCopyParams{4,16,0,240}); ALL;
    if (offset < H) {
        Cast(f(0), buf(), RoundMode::CAST_NONE, 1024); VEC;
        prepareQK(f(0), offset < 1024);
        ALL;
        DataCopy(gm((FP)p[7] + b * 4 * H + offset), f(0), DataCopyParams{4,32,0,224}); ALL;
    }
}

DEV void dot128(F result, F matrix, F key, F tmp) {
    for (U j = 0; j < 128; j += 64)
        Mul(tmp[j], matrix[j], key[j], 64, 128, {1,1,1,16,16,0});
    VEC;
    Add(tmp[64], tmp, tmp[64], 64, 128, {1,1,1,16,16,16}); VEC;
    WholeReduceSum(result, tmp[64], 64, 128, 1, 1, 16); VEC;
}
// One full [V,K] state per vector core. Keep FP32 within a four-row
// verification, write the four BF16 checkpoints, select via the slot index.
FUNC void recurrent(Op p) {
    U i = GetBlockIdx(), b = i / 16, h = i % 16;
    if (b >= 2) return;
    IP slots = (IP)p[1];
    fresh(slots);
    P snapshots = (P)p[2] + (b * 64 + h) * 16384;
    F state = f(0), tmp = f(16384), q = f(32768), k = f(32896);
    F v = f(33024), delta = f(33152), bc = f(33280);
    F gates = f(36000);
    FP prepared = (FP)p[5];
    read(snapshots + slots[b] * 262144, state, 16384);
    DataCopy(gates, gm(prepared + M * H + b * 128), 128); ALL;
    for (U j = 0; j < 4; ++j) {
        U row = b * 4 + j;
        P x = (P)p[3] + row * 4096;
        DataCopy(q, gm(prepared + row * H + h / 2 * 128), 128);
        DataCopy(k, gm(prepared + row * H + 1024 + h / 2 * 128), 128);
        read(x + 2048 + h * 128, v, 128);
        Muls(state, state, gates.GetValue(j * 32 + 16 + h), 16384); VEC;
        dot128(delta, state, k, tmp);
        Sub(delta, v, delta, 128); VEC;
        Muls(delta, delta, gates.GetValue(j * 32 + h), 128); VEC;
        Brcb(bc, delta, 16, {1,8}); VEC;
        for (U z = 0; z < 128; z += 64)
            MulAddDst(state[z], k[z], bc, 64, 128, {1,1,0,16,0,1});
        VEC;
        dot128(delta, state, q, tmp);
        write(snapshots + j * 262144, state, 16384);
        rounded(delta, 128);
        read((P)p[4] + row * GIN + 4096 + h * 128, v, 128);
        norm(delta, (P)p[6], 128, false);
        sigmoid(q, v, 128);  // text_config.output_gate_type
        Mul(delta, delta, q, 128);
        write((P)p[7] + row * H + h * 128, delta, 128);
    }
}
}
