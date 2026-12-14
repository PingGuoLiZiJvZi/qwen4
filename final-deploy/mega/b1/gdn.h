#pragma once
#include "vector.h"
namespace b1 {
constexpr U GIN = 6208;
DEV U read_scalar(IP p) { flush(p); return *p; }
// Normalize the four Q or K rows together in the convolution pass, before
// the two pairs of V workers that share them read the rounded SiLU values.
DEV void l2_rows(F x) {
    auto z = f(4096), y = f(4608), inv = f(4672), t = f(4736);
    Mul(z, x, x, 512); v();
    Add(z[64], z, z[64], 64, 4, {1,1,1,16,16,16}); v();
    WholeReduceSum(y, z[64], 64, 4, 1, 1, 16); v();
    Adds(y, y, 1.e-6f, 4); v();
    Rsqrt(inv, y, 4); v();
    for (U j = 0; j < 3; ++j) {
        Mul(t, inv, inv, 4); v();
        Mul(t, t, y, 4); v();
        Muls(t, t, -0.5f, 4); v();
        Adds(t, t, 1.5f, 4); v();
        Mul(inv, inv, t, 4); v();
    }
    fence<HardEvent::V_S>();
    for (U r = 0; r < 4; ++r) Muls(x[r*128], x[r*128], inv.GetValue(r), 128);
    v();
}
DEV void prepare_decay(Op op, U r) {
    auto b = f(), a = f(16), alog = f(128), bias = f(192), s = f(256);
    load(alog, (Ptr)op[6], 32);
    Exp(alog, alog, 16); v();
    load(b, (Ptr)op[3] + r * GIN + 6144, 32);
    Abs(s, b, 16); Mins(b, b, 0.f, 16); v();
    Muls(s, s, -1.f, 16); Exp(b, b, 16); v();
    Exp(s, s, 16); v(); Adds(s, s, 1.f, 16); v();
    Div(b, b, s, 16); v();
    Add(a, a, alog[16], 16); v();
    // stable softplus, including the low-magnitude correction
    Abs(s, a, 16); v(); Muls(s, s, -1.f, 16); v(); Exp(s, s, 16); v();
    Adds(bias, s, 1.f, 16); v();
    Adds(s[16], bias, -1.f, 16); v();
    Sub(s, s, s[16], 16); v();
    Div(s, s, bias, 16); v(); Ln(bias, bias, 16); v();
    Maxs(a, a, 0.f, 16); v();
    Add(bias, bias, s, 16); v(); Add(a, a, bias, 16); v();
    Mul(a, a, alog, 16); v(); Muls(a, a, -1.f, 16); v(); Exp(a, a, 16); v();
    auto out = gm((FP)op[7] + 8192 + r*32);
    fence<HardEvent::V_MTE3>();
    DataCopy(out, b, 32);
}
// A seven-row ring retains the three old taps throughout verification. Only
// L advances on commit. No rejected input is part of the next read window.
FUNC void causal_conv(Op op, U id) {
    if (id >= 32) {
        if (id < 36) prepare_decay(op, id - 32);
        return;
    }
    U length = read_scalar((IP)op[1]);
    Ptr history = (Ptr)op[2] + id * 128;
    Ptr x = (Ptr)op[3] + id * 128;
    auto raw = bf(); auto inputs = f(), weights = f(1024), acc = f(2048);
    for (U j = 0; j < 3; ++j)
        DataCopy(raw[j * 128], gm(history + (length + 4 + j) % 7 * 4096), 128);
    DataCopy(raw[384], gm(x), DataCopyParams{4,8,(GIN-128)/16,0});
    DataCopy(raw[1024], gm((Ptr)op[4] + id * 128), DataCopyParams{4,8,248,0});
    wait();
    Cast(inputs, raw, RoundMode::CAST_NONE, 1536);
    for (U j = 0; j < 4; ++j) {
        auto dst = gm(history + (length + j) % 7 * 4096);
        DataCopy(dst, raw[384 + j * 128], 128);
    }
    wait();
    for (U j = 0; j < 4; ++j) {
        Mul(acc[j*128], inputs[j*128], weights, 128); v();
        for (U t = 1; t < 4; ++t) {
            MulAddDst(acc[j*128], inputs[(j+t)*128], weights[t*128], 128); v();
        }
    }
    Silu(inputs, acc, 512); v();
    if (id < 16) {
        round_bf(inputs, 512);
        l2_rows(inputs);
        if (id < 8) { Muls(inputs, inputs, 0.08838834764831845f, 512); v(); }
        auto dst = gm((FP)op[7] + id * 512);
        fence<HardEvent::V_MTE3>();
        DataCopy(dst, inputs, 512);
    } else {
        store((Ptr)op[5] + (id - 16) * 512, inputs, 512);
    }
}
DEV void dot_rows(F dst, F matrix, F key, F tmp) {
    for (U half = 0; half < 128; half += 64)
        Mul(tmp[half], matrix[half], key[half], 64, 64, {1,1,1,16,16,0});
    v();
    Add(tmp[64], tmp, tmp[64], 64, 64, {1,1,1,16,16,16}); v();
    WholeReduceSum(dst, tmp[64], 64, 64, 1, 1, 16); v();
}
// Keep the FP32 recurrence in UB and round only snapshots and head outputs.
FUNC void recurrent(Op op, U id) {
    if (id >= 32) return;
    U head = id / 2;
    U prior = read_scalar((IP)op[1]);
    Ptr checkpoints = (Ptr)op[2] + id * 8192;
    // Optional destination for alternating snapshot banks across rounds.
    Ptr destination = op[6] ? (Ptr)op[6] + id * 8192 : checkpoints;
    FP prepared = (FP)op[4];
    auto state = f(), tmp = f(8192), qs = f(16384), ks = f(16896);
    auto vals = f(17408), delta = f(17920), broadcast = f(18048), gates = f(19072);
    DataCopy(qs, gm(prepared + head/2 * 512), 512);
    DataCopy(ks, gm(prepared + (8 + head/2) * 512), 512);
    DataCopy(gates, gm(prepared + 8192), 128);
    DataCopy(bf(), gm((Ptr)op[3] + head*512 + id%2*64), DataCopyParams{4,4,4,0});
    DataCopy(bf(41216), gm(checkpoints + prior * 262144), 8192);
    fence<HardEvent::MTE2_V>();
    Cast(vals, bf(), RoundMode::CAST_NONE, 256);
    Cast(state, bf(41216), RoundMode::CAST_NONE, 8192); v();
    fence<HardEvent::MTE2_S>();
    for (U r = 0; r < 4; ++r) {
        auto q = qs[r*128], k = ks[r*128], val = vals[r*64];
        float alpha = gates.GetValue(32*r+16+head), beta = gates.GetValue(32*r+head);
        Muls(state, state, alpha, 8192); v();
        dot_rows(delta, state, k, tmp);
        Sub(delta, val, delta, 64); v(); Muls(delta, delta, beta, 64); v();
        Brcb(broadcast, delta, 8, {1,8}); v();
        for (U half = 0; half < 128; half += 64)
            MulAddDst(state[half], k[half], broadcast, 64, 64, {1,1,0,16,0,1});
        v();
        dot_rows(delta, state, q, tmp);
        auto snapshot = bf(20480 + r*4096);
        auto result = bf(36864 + r*32);
        Cast(snapshot, state, RoundMode::CAST_RINT, 8192);
        Cast(result, delta, RoundMode::CAST_RINT, 64);
        fence<HardEvent::V_MTE3>();
        auto out = gm(destination + r * 262144);
        auto y = gm((Ptr)op[5] + r * H + id * 64);
        DataCopy(out, snapshot, 8192);
        DataCopy(y, result, 64);
    }
}
FUNC void gated_norm(Op op, U id) {
    for (U i = id; i < 64; i += AIV) {
        auto x = f(), z = f(128), s = f(256);
        load(x, (Ptr)op[1] + i * 128, 128);
        load(z, (Ptr)op[2] + i / 16 * GIN + 4096 + i % 16 * 128, 128);
        rms(x, (Ptr)op[3], 128, false);
        sigmoid(s, z, 128);
        Mul(x, x, s, 128); v();  // Qwen4 output_gate_type = sigmoid
        store((Ptr)op[4] + i * 128, x, 128);
    }
}
}
