#pragma once
#include "vector.h"
namespace b2 {
// A distinct ready line and a distinct immutable source per exchange. The
// subsequent exchange is the acknowledgement, including across launches.
FUNC void ready(Op p, U epoch, bool record) {
    if (GetBlockIdx()) return;
    auto tag = ub<U>(0);
    Duplicate(tag, epoch, 8); ALL;
    DataCopy(gm((__gm__ U*)p[2]), tag, 8); ALL;
    L start = GetSystemCycle(), missed = 0;
    do {
        DataCopy(tag, gm((__gm__ U*)p[1]), 8); ALL;
        if (tag.GetValue(0) == epoch) {
            if (record && p[5]) ((LP)p[5])[0] = missed ? GetSystemCycle() - missed : 0;
            return;
        }
        if (record && !missed) missed = GetSystemCycle();
    } while (GetSystemCycle() - start < 50000000);
    Duplicate(tag, U(p[4]), 8); ALL;
    DataCopy(gm((__gm__ U*)p[3]), tag, 8); ALL;
}
FUNC void reduce(Op p) {
    U i = GetBlockIdx();
    if (i >= 32) return;
    U start = i * 512;
    DataCopy(buf(), gm((P)p[1] + start), 512);
    DataCopy(buf()[512], gm((P)p[2] + start), 512); ALL;
    Cast(f(0), buf(), RoundMode::CAST_NONE, 1024); VEC;
    Add(f(0), f(0), f(512), 512);
    write((P)p[3] + start, f(0), 512);
}
constexpr U VOC = 124160;
DEV void reportError(L page, U code) {
    auto tag = ub<U>(0);
    Duplicate(tag, code, 8); ALL;
    DataCopy(gm((__gm__ U*)page), tag, 8); ALL;
}
FUNC void checkInputs(Op p) {
    if (GetBlockIdx()) return;
    IP lengths = (IP)p[1], ids = (IP)p[4];
    fresh(lengths);
    for (U b = 0; b < 2; ++b)
        if (U(lengths[b]) > p[2] - 8) { reportError(p[3], 101); return; }
    for (U r = 0; r < M; ++r)
        if (U(ids[r]) >= 2 * VOC) { reportError(p[3], 102); return; }
}
FUNC void embed(Op p) {
    U i = GetBlockIdx();
    if (i >= M) return;
    IP ids = (IP)p[1];
    fresh(ids);
    U id = p[5] && i % 4 ? 248077 : ids[i];
    P y = (P)p[3] + i * H;
    if (id / VOC == p[4]) move(y, (P)p[2] + (id % VOC) * H, H);
    else {
        Duplicate(f(0), 0.f, H);
        write(y, f(0), H);
    }
}
FUNC void cloneHC(Op p) {
    U i = GetBlockIdx();
    if (i < 32) move((P)p[2] + i * H, (P)p[1] + i / 4 * H, H);
}

// Stage one reduces 15520 contiguous columns. Preserve shard order so that
// identical BF16 scores are resolved by ascending global token ID.
FUNC void localTop(Op p) {
    constexpr U N = VOC / 8;
    for (U i = GetBlockIdx(); i < 8 * p[3]; i += AIV) {
        read((P)p[1] + i * N, f(0), N);
        auto ids = ub<I>(80128);
        for (U j = 0; j < p[4]; ++j) {
            float score;
            U col = pop(f(0), N, score);
            f(20000).SetValue(j, score);
            ids.SetValue(j, p[5] * VOC + (i % 8) * N + col);
        }
        ALL;
        DataCopy(gm((FP)p[2] + i * 32), f(20000), 16);
        DataCopy(gm((IP)p[2] + i * 32 + 16), ids, 16); ALL;
    }
}
FUNC void rankTop(Op p) {
    U i = GetBlockIdx();
    if (i >= p[3]) return;
    DataCopy(f(0), gm((FP)p[1] + i * 256), 256); ALL;
    U k = p[4];
    auto ids = ub<I>(0), result = ub<I>(4160);
    for (U t = 0; t < 8; ++t) {
        for (U j = 0; j < k; ++j) f(512).SetValue(t * k + j, f(0).GetValue(t * 32 + j));
    }
    for (U j = 0; j < k; ++j) {
        float value;
        U index = pop(f(512), 8 * k, value);
        f(1024).SetValue(j, value);
        result.SetValue(j, ids.GetValue(index / k * 32 + 16 + index % k));
    }
    ALL;
    DataCopy(gm((FP)p[2] + i * 32), f(1024), 32); ALL;
}
FUNC void verify(Op p) {
    if (GetBlockIdx()) return;
    DataCopy(f(0), gm((FP)p[1]), 256);
    DataCopy(f(256), gm((FP)p[2]), DataCopyParams{8, 1, 3, 0});
    DataCopy(f(320), gm((FP)p[2] + 16), DataCopyParams{8, 1, 3, 0});
    auto ids = ub<I>(2048), win = ub<I>(2080), out = ub<I>(2112);
    auto next = ub<I>(2144), acc = ub<I>(2176), lengths = ub<I>(2208);
    DataCopy(ids, gm((IP)p[3]), M);
    DataCopyPad(lengths, gm((IP)p[4]), DataCopyExtParams{1,8,0,0,0},
                DataCopyPadExtParams<I>{false,0,0,0});
    Duplicate(out, I(-1), M); ALL;
    for (U r = 0; r < M; ++r) {
        float left = f(0).GetValue(r * 32), right = f(256).GetValue(r * 8);
        I a = ub<I>(0).GetValue(r * 32 + 16), b = ub<I>(1280).GetValue(r * 8);
        win.SetValue(r, left > right || (left == right && a < b) ? a : b);
    }
    // vLLM can consume only a common prefix. Keep all eight true winners,
    // and move both the draft anchor and every state cursor to that prefix.
    U accepted[2];
    for (U b = 0; b < 2; ++b) {
        U offset = b * 4, j = 0;
        while (j < 3 && win.GetValue(offset + j) == ids.GetValue(offset + j + 1)) ++j;
        accepted[b] = j;
    }
    U common = accepted[0] < accepted[1] ? accepted[0] : accepted[1];
    for (U b = 0; b < 2; ++b) {
        U offset = b * 4, last = p[10] ? common : accepted[b];
        for (U j = 0; j <= last; ++j) out.SetValue(offset + j, win.GetValue(offset + j));
        acc.SetValue(b, last);
        next.SetValue(offset, win.GetValue(offset + last));
        lengths.SetValue(b, lengths.GetValue(b) + last + 1);
    }
    ALL;
    DataCopy(gm((IP)p[5]), win, 8);
    DataCopy(gm((IP)p[6]), out, 8);
    DataCopy(gm((IP)p[7]), next, 8);
    DataCopyPad(gm((IP)p[8]), acc, DataCopyExtParams{1,8,0,0,0});
    DataCopyPad(gm((IP)p[9]), lengths, DataCopyExtParams{1,8,0,0,0}); ALL;
}
FUNC void globalTop(Op p) {
    U i = GetBlockIdx();
    if (i >= 6) return;
    for (U t = 0; t < 2; ++t) {
        DataCopy(f(16 * t), gm((FP)p[1 + t] + i * 32), 16);
        DataCopy(f(32 + 16 * t), gm((FP)p[1 + t] + i * 32 + 16), 16);
    }
    ALL;
    auto ids = ub<I>(128), result = ub<I>(320);
    for (U j = 0; j < 16; ++j) {
        float value;
        U index = pop(f(0), 32, value);
        f(64).SetValue(j, value);
        result.SetValue(j, ids.GetValue(index));
    }
    ALL;
    DataCopy(gm((FP)p[3] + i * 32), f(64), 32); ALL;
}
FUNC void selectPath(Op p) {
    if (GetBlockIdx()) return;
    auto next = ub<I>(80000);
    DataCopy(next, gm((IP)p[1]), 8); ALL;
    for (U b = 0; b < 2; ++b) {
        for (U s = 0; s < 3; ++s) {
            U i = b * 3 + s;
            DataCopy(f(8192), gm((FP)p[2] + i * 32), 32);
            read((P)p[3] + i * 256, f(0), 256);
            U previous = next.GetValue(b * 4 + s);
            if (previous >= 2 * VOC) { reportError(p[7], 103); return; }
            read((P)p[4] + previous * 256, f(256), 256);
            Mul(f(0), f(0), f(256), 256); rounded(f(0), 256);
            auto ids = ub<I>(8208 * 4);
            for (U j = 0; j < 16; ++j) {
                U token = ids.GetValue(j);
                if (token >= 2 * VOC) { ALL; reportError(p[7], 104); return; }
                DataCopy(buf()[j * 256], gm((P)p[5] + token * 256), 256);
            }
            ALL;
            Cast(f(1024), buf(), RoundMode::CAST_NONE, 4096); VEC;
            for (U j = 0; j < 16; ++j) Mul(f(1024 + j * 256), f(1024 + j * 256), f(0), 256);
            VEC;
            WholeReduceSum<float>(f(5120), f(1024), 64, 64, 1, 1, 8); VEC;
            for (U j = 0; j < 16; ++j) {
                U k = j * 4;
                ALL;
                float z = f(5120).GetValue(k) + f(5120).GetValue(k + 1)
                        + f(5120).GetValue(k + 2) + f(5120).GetValue(k + 3);
                f(5280).SetValue(j, z);
            }
            ALL;
            rounded(f(5280), 16);
            Add(f(5280), f(5280), f(8192), 16);
            float best;
            U j = pop(f(5280), 16, best);
            next.SetValue(b * 4 + s + 1, ids.GetValue(j));
        }
    }
    ALL;
    DataCopy(gm((IP)p[6]), next, M); ALL;
}
}
