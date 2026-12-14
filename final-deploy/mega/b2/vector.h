#pragma once
#include "common.h"
namespace b2 {
using F = LocalTensor<float>;
template<class T>
DEV LocalTensor<T> ub(U byte) {
    return LocalTensor<T>(TPosition::VECCALC, byte, (196608 - byte) / sizeof(T));
}
DEV F f(U i) { return ub<float>(i * 4); }
DEV LocalTensor<BF> buf() { return ub<BF>(163840); }

DEV void read(P a, F b, U n) {
    DataCopy(buf(), gm(a), n); ALL;
    Cast(b, buf(), RoundMode::CAST_NONE, n); ALL;
}
DEV void write(P a, F b, U n) {
    VEC;
    Cast(buf(), b, RoundMode::CAST_RINT, n); ALL;
    DataCopy(gm(a), buf(), n); ALL;
}
DEV void rounded(F b, U n) {
    VEC;
    Cast(buf(), b, RoundMode::CAST_RINT, n); VEC;
    Cast(b, buf(), RoundMode::CAST_NONE, n); ALL;
}
DEV void move(P dst, P src, U n) {
    DataCopy(buf(), gm(src), n); ALL;
    DataCopy(gm(dst), buf(), n); ALL;
}
DEV float sum(F x, U n) {
    VEC;
    ReduceSum<float>(f(39000), x, f(39104), n); ALL;
    return f(39000).GetValue(0);
}
DEV U pop(F x, U n, float& value) {
    ALL;
    ReduceMax<float>(f(39000), x, f(39104), n, true); ALL;
    value = f(39000).GetValue(0);
    U idx = ub<U>(39000 * 4).GetValue(1);
    x.SetValue(idx, -3.4028234e38f); ALL;
    return idx;
}
DEV void sigmoid(F dst, F x, U n) {
    Muls(dst, x, -1.f, n); VEC;
    Exp(dst, dst, n); VEC;
    Adds(dst, dst, 1.f, n); VEC;
    Duplicate(f(34560), 1.f, n); VEC;
    Div(dst, f(34560), dst, n); VEC;
}
DEV float invsqrt(float value) {
    Duplicate(f(39000), value, 8); VEC;
    Sqrt(f(39000), f(39000), 8); ALL;
    return 1.f / f(39000).GetValue(0);
}
DEV void norm(F x, P w, U n, bool gemma) {
    Mul(f(30720), x, x, n);
    float scale = invsqrt(sum(f(30720), n) / float(n) + 1.e-6f);
    read(w, f(30720), n);
    if (gemma) { Adds(f(30720), f(30720), 1.f, n); VEC; }
    Muls(x, x, scale, n); VEC;
    Mul(x, x, f(30720), n); VEC;
}
FUNC void rms(Op p) {
    for (U r = GetBlockIdx(); r < p[4]; r += AIV) {
        U n = p[5];
        read((P)p[1] + r * n, f(0), n);
        norm(f(0), (P)p[2] + (r % p[6]) * n, n, p[7]);
        write((P)p[3] + r * n, f(0), n);
    }
}
FUNC void hcMix(Op p) {
    constexpr U N = H / 4;
    U i = GetBlockIdx(), r = i / 4, offset = i % 4 * N;
    if (r >= M) return;
    for (U j = 0; j < 2; ++j) {
        DataCopy(buf()[j * 4 * N], gm((P)p[1 + j] + r * 8192 + offset),
                 DataCopyParams{4, N / 16, (H - N) / 16, 0});
    }
    ALL;
    Cast(f(0), buf(), RoundMode::CAST_NONE, 8 * N); VEC;
    sigmoid(f(4 * N), f(4 * N), 4 * N);
    Mul(f(0), f(0), f(4 * N), 4 * N); VEC;
    for (U j = 1; j < 4; ++j) { Add(f(0), f(0), f(j * N), N); VEC; }
    Muls(f(0), f(0), .25f, N);
    write((P)p[3] + i * N, f(0), N);
}
FUNC void hcGate(Op p) {
    U r = GetBlockIdx();
    if (r >= M) return;
    read((P)p[1] + r * 320, f(0), 320);
    Muls(f(0), f(0), .25f, 320); VEC;
    Silu(f(320), f(0), 256); VEC;
    sigmoid(f(576), f(256), 16);
    Muls(f(576), f(576), 2.f, 16);
    write((P)p[2] + r * 256, f(320), 256);
    write((P)p[3] + r * 16, f(576), 16);
}
FUNC void inject(Op p) {
    U i = GetBlockIdx(), r = i / 4;
    if (r >= M) return;
    read((P)p[1] + i * H, f(0), H);
    read((P)p[2] + r * H, f(H), H);
    read((P)p[3] + r * 16, f(2 * H), 16);
    Muls(f(H), f(H), f(2 * H).GetValue(i % 4), H); VEC;
    Add(f(0), f(0), f(H), H);
    write((P)p[1] + i * H, f(0), H);
    if (p[4]) {
        // Reuse the exact BF16 value just written by the residual add.
        Cast(f(0), buf(), RoundMode::CAST_NONE, H); VEC;
        norm(f(0), (P)p[4] + i % 4 * H, H, true);
        write((P)p[5] + i * H, f(0), H);
    }
}

FUNC void route(Op p) {
    U r = GetBlockIdx();
    if (r >= M) return;
    // Routed logits stay in FP32. Only the shared gate is replicated BF16.
    DataCopy(f(0), gm((FP)p[1] + r * 320), 320); ALL;
    rounded(f(256), 16);
    auto ids = ub<I>(4096);
    float maxLogit = 0.f;
    for (U j = 0; j < 8; ++j) {
        float score;
        U id = pop(f(0), 256, score);
        if (!j) maxLogit = score;
        ids.SetValue(j, id);
        f(512).SetValue(j, score - maxLogit);
    }
    ALL;
    Exp(f(512), f(512), 8);
    float total = sum(f(512), 8);
    Muls(f(512), f(512), 1.f / total, 8); VEC;
    sigmoid(f(520), f(256), 8); ALL;
    DataCopy(gm((IP)p[2] + 8 * r), ids, 8);
    DataCopy(gm((FP)p[3] + 16 * r), f(512), 16); ALL;
}

FUNC void compact(Op p) {
    if (GetBlockIdx()) return;
    auto hits = ub<I>(0), experts = ub<I>(256), slots = ub<I>(768), index = ub<I>(1024);
    DataCopy(hits, gm((IP)p[1]), 64);
    Duplicate(index, I(0), 256);
    Duplicate(experts, I(0), 72); ALL;
    experts.SetValue(1, 256);
    I count = 1;
    for (U i = 0; i < 64; ++i) {
        U e = hits.GetValue(i);
        I slot = index.GetValue(e);
        if (!slot) {
            slot = count++;
            index.SetValue(e, slot);
            experts.SetValue(1 + slot, e);
        }
        slots.SetValue(i, slot);
    }
    experts.SetValue(0, count); ALL;
    DataCopy(gm((IP)p[2]), experts, 72);
    DataCopy(gm((IP)p[3]), slots, 64); ALL;
}

FUNC void swiglu(Op p) {
    U n = p[3], rows = M;
    if (p[4]) {
        IP experts = (IP)p[4];
        fresh(experts);
        rows *= experts[0];
    }
    for (U r = GetBlockIdx(); r < rows; r += AIV) {
        read((P)p[1] + r * n * 2, f(0), n * 2);
        Silu(f(2 * n), f(0), n); VEC;
        Mul(f(0), f(2 * n), f(n), n);
        write((P)p[2] + r * n, f(0), n);
    }
}

FUNC void combine(Op p) {
    constexpr U C = 512;
    U i = GetBlockIdx(), r = i / 4, col = i % 4 * C;
    if (r >= M) return;
    auto slots = ub<I>(24576);
    DataCopy(slots, gm((IP)p[2] + r * 8), 8);
    DataCopy(f(5000), gm((FP)p[3] + r * 16), 16); ALL;
    rounded(f(5000), 16);
    for (U j = 0; j < 9; ++j) {
        U slot = j < 8 ? slots.GetValue(j) : 0;
        DataCopy(buf()[j * C], gm((P)p[1] + (slot * M + r) * H + col), C);
    }
    ALL;
    Cast(f(0), buf(), RoundMode::CAST_NONE, 9 * C); VEC;
    for (U j = 0; j < 9; ++j) Muls(f(j * C), f(j * C), f(5000).GetValue(j), C);
    VEC;
    for (U j = 1; j < 8; ++j) { Add(f(0), f(0), f(j * C), C); VEC; }
    rounded(f(0), C);
    rounded(f(8 * C), C);
    Add(f(0), f(0), f(8 * C), C);
    write((P)p[4] + r * H + col, f(0), C);
}
}
