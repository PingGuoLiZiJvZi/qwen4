#pragma once
#include "vector.h"
namespace b1 {
DEV U argmax(F x, U n) {
    auto y = f(48000);
    ReduceMax(y, x, f(40960), n, true);
    fence<HardEvent::V_S>();
    return y.ReinterpretCast<U>().GetValue(1);
}
// Each row has its own cache line. FP32 probabilities and the shared gate
// are rounded to BF16 before the down-projection reduction.
FUNC void router(Op op, U r) {
    if (r >= 4) return;
    auto x = f(), values = f(1024);
    // GateLinear produces FP32 router logits from BF16 weights. Rounding
    // before top-8 creates false ties. The shared column is ReplicatedLinear.
    DataCopy(x, gm((FP)op[1] + r * 320), 320);
    fence<HardEvent::MTE2_V>();
    round_bf(x[256], 16);
    auto ids = f(2048).ReinterpretCast<I>();
    for (U j = 0; j < 8; ++j) {
        U col = argmax(x, 256);
        ids.SetValue(j, col);
        values.SetValue(j, x.GetValue(col));
        x.SetValue(col, -3.4e38f);
        fence<HardEvent::S_V>();
    }
    float maxv = values.GetValue(0);
    Adds(values, values, -maxv, 8); v();
    Exp(values, values, 8); v();
    Muls(values, values, 1.f / sum(values, 8), 8); v();
    sigmoid(values[8], x[256], 8);
    store((Ptr)op[2] + r * 16, values, 16);
    auto out = gm((IP)op[3] + r * 8);
    fence<HardEvent::S_MTE3>();
    DataCopy(out, ids, 8);
}
FUNC void compact(Op op, U id) {
    if (id) return;
    auto ids = f().ReinterpretCast<I>(), u = f(64).ReinterpretCast<I>();
    auto map = f(128).ReinterpretCast<I>();
    DataCopy(ids, gm((IP)op[1]), 32);
    Duplicate(map, I(0), 256);
    wait();
    I n = 1;
    u.SetValue(1, 256);
    for (U j = 0; j < 32; ++j) {
        I col = ids.GetValue(j);
        I i = map.GetValue(col);
        if (!i) {
            i = n++;
            map.SetValue(col, i);
            u.SetValue(i + 1, col);
        }
        ids.SetValue(j, i);
    }
    u.SetValue(0, n);
    fence<HardEvent::S_MTE3>();
    auto out = gm((IP)op[2]), slots = gm((IP)op[3]);
    DataCopy(out, u, 40);
    DataCopy(slots, ids, 32);
}
FUNC void combine(Op op, U id) {
    if (id >= 32) return;
    U row = id / 8, col = id % 8 * 256;
    auto x = f(), prob = f(4096); auto idx = f(5000).ReinterpretCast<I>();
    load(prob, (Ptr)op[2] + row * 16, 16);
    DataCopy(idx, gm((IP)op[3] + row * 8), 8);
    fence<HardEvent::MTE2_S>();
    auto a = bf();
    for (U j = 0; j < 9; ++j) {
        U slot = j == 8 ? 0 : idx.GetValue(j);
        DataCopy(a[j * 256], gm((Ptr)op[1] + (slot * 4 + row) * H + col), 256);
    }
    fence<HardEvent::MTE2_V>();
    Cast(x, a, RoundMode::CAST_NONE, 9 * 256); v();
    fence<HardEvent::V_S>();
    for (U j = 0; j < 9; ++j)
        Muls(x[j * 256], x[j * 256], prob.GetValue(j), 256);
    v();
    for (U j = 1; j < 8; ++j) { Add(x, x, x[j * 256], 256); v(); }
    round_bf(x, 256);
    round_bf(x[2048], 256);
    Add(x, x, x[2048], 256); v();
    store((Ptr)op[4] + id * 256, x, 256);
}
}
