#pragma once
#include "vector.h"
namespace b1 {
// Both ranks publish at the same program points. Reaching exchange t+1
// acknowledges all reads of t. Two payload slots suffice across launches
// provided the number of exchanges in a round is even.
FUNC void publish(Op op, U id) {
    if (id) return;
    IP local = (IP)op[1], remote = (IP)op[2];
    auto flag = f().ReinterpretCast<I>();
    DataCopy(flag, gm(local), 8);
    fence<HardEvent::MTE2_S>();
    I epoch = flag.GetValue(0) + 1;
    if (flag.GetValue(1)) return;
    flag.SetValue(0, epoch);
    fence<HardEvent::S_MTE3>();
    auto out = gm(local);
    DataCopy(out, flag, 8);
    fence<HardEvent::MTE3_MTE2>();
    L start = GetSystemCycle();
    for (;;) {
        DataCopy(flag, gm(remote), 8);
        fence<HardEvent::MTE2_S>();
        if (flag.GetValue(0) >= epoch && !flag.GetValue(1)) break;
        if (flag.GetValue(1) || GetSystemCycle() - start > 50000000) {
            flag.SetValue(0, epoch);
            flag.SetValue(1, epoch);
            fence<HardEvent::S_MTE3>();
            DataCopy(out, flag, 8);
            break;
        }
        fence<HardEvent::S_MTE2>();
    }
}
FUNC void reduce_pair(Op op, U id) {
    if (id >= 16) return;
    auto x = f(), y = f(512);
    auto t = bf();
    DataCopy(t, gm((Ptr)op[1] + id * 512), 512);
    DataCopy(t[512], gm((Ptr)op[2] + id * 512), 512);
    fence<HardEvent::MTE2_V>();
    Cast(x, t, RoundMode::CAST_NONE, 1024); v();
    Add(x, x, y, 512); v();
    store((Ptr)op[3] + id * 512, x, 512);
}
FUNC void embed(Op op, U id) {
    if (id >= 16) return;
    U r = id / 4, col = id % 4 * 512;
    IP ids = (IP)op[1];
    flush(ids);
    I token = (op[5] && r ? 248077 : ids[r]) - op[4] * 124160;
    auto t = bf();
    if (token >= 0 && token < 124160) {
        DataCopy(t, gm((Ptr)op[2] + token * H + col), 512);
        fence<HardEvent::MTE2_MTE3>();
    } else {
        Duplicate(t.ReinterpretCast<uint16_t>(), uint16_t(0), 512);
        fence<HardEvent::V_MTE3>();
    }
    auto out = gm((Ptr)op[3] + id * 512);
    DataCopy(out, t, 512);
}
}
