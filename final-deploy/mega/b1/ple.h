#pragma once
#include "gdn.h"
namespace b1 {
FUNC void replicate(Op op, U id) {
    if (id >= 16) return;
    auto x = bf();
    DataCopy(x, gm((Ptr)op[1] + id / 4 * H), H);
    fence<HardEvent::MTE2_MTE3>();
    auto out = gm((Ptr)op[2] + id * H);
    DataCopy(out, x, H);
}
// vLLM partitions the padded vocabulary by row. A head can span both ranks.
FUNC void ngram(Op op, U id) {
    IP ids = (IP)op[1], prev = (IP)op[2];
    flush(ids); flush(prev);
    Op sizes = (Op)op[3], offsets = (Op)op[4], mult = (Op)op[5], chunks = (Op)op[6];
    for (U i = id; i < 4 * 16; i += AIV) {
        U r = i / 16, head = i % 16;
        L last = r ? ids[r - 1] : prev[1];
        L older = last == 248044 ? 248044 : r >= 2 ? ids[r - 2] : prev[r];
        L hash = L(ids[r]) * mult[0] ^ last * mult[1];
        if (head >= 8) hash ^= older * mult[2];
        L row = offsets[head] + hash % sizes[head];
        // Separate UB slices let the preceding write complete independently.
        auto x = bf(40960 + i / AIV * 64);
        if (row >= op[7] && row < op[8]) {
            U local = row - op[7];
            DataCopy(x, gm((Ptr)chunks[local >> 22] + (local % (1 << 22)) * 128), 128);
            fence<HardEvent::MTE2_MTE3>();
        } else {
            Duplicate(x.ReinterpretCast<uint16_t>(), uint16_t(0), 128);
            fence<HardEvent::V_MTE3>();
        }
        auto out = gm((Ptr)op[9] + i * 128);
        DataCopy(out, x, 128);
    }
}
FUNC void ple_gate(Op op, U id) {
    if (id >= 16) return;
    U r = id / 4, off = id % 4 * H;
    auto k = f(), q = f(H), val = f(2 * H), d = f(3 * H);
    Ptr proj = (Ptr)op[1] + r * 10240;
    load(k, proj + off, H);
    load(q, (Ptr)op[2] + id * H, H);
    load(val, proj + 8192, H);
    rms(k, (Ptr)op[3] + off, H, true); round_bf(k, H);
    rms(q, (Ptr)op[4] + off, H, true); round_bf(q, H);
    Mul(k, k, q, H); v(); round_bf(k, H);
    ReduceSum(d, k, f(46080), H); v(); round_bf(d, 8);
    Muls(d, d, 0.02209708691207961f, 1); v(); round_bf(d, 8);
    float sign = scalar(d);
    Abs(d, d, 1); v(); Maxs(d, d, 1.e-6f, 1); v();
    Sqrt(d, d, 1); v(); round_bf(d, 8);
    Muls(d, d, sign > 0.f ? 1.f : sign < 0.f ? -1.f : 0.f, 1); v();
    sigmoid(d, d, 8); round_bf(d, 8);
    Muls(val, val, scalar(d), H); v(); round_bf(val, H);
    store((Ptr)op[6] + id * H, val, H);
    rms(val, (Ptr)op[5] + off, H, true);
    U t = (read_scalar((IP)op[8]) + r) % 13;
    store((Ptr)op[7] + t * 8192 + off, val, H);
}
FUNC void ple_conv(Op op, U id) {
    if (id >= 32) return;
    U r = id / 8, off = id % 8 * 1024;
    U pos = read_scalar((IP)op[1]) + r;
    auto x = f(), w = f(1024), z = f(2048), a = f(3072);
    for (U t = 0; t < 4; ++t) {
        load(x, (Ptr)op[2] + (pos + 4 + 3*t) % 13 * 8192 + off, 1024);
        load(w, (Ptr)op[3] + t * 8192 + off, 1024);
        if (!t) Mul(z, x, w, 1024);
        else MulAddDst(z, x, w, 1024);
        v();
    }
    round_bf(z, 1024);
    sigmoid(a, z, 1024); Mul(z, z, a, 1024); v(); round_bf(z, 1024);
    load(a, (Ptr)op[4] + id * 1024, 1024);
    Add(z, z, a, 1024); v(); round_bf(z, 1024);
    Ptr p = (Ptr)op[5] + id * 1024;
    load(a, p, 1024);
    Add(z, z, a, 1024); v();
    store(p, z, 1024);
}
}
