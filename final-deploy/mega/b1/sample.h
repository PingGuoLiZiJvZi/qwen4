#pragma once
#include "moe.h"
namespace b1 {
constexpr U VOCAB = 124160, CHUNK = VOCAB / AIV;

// [rows, 2, 40, 16] pairs. Keep each rank's IDs global throughout.
FUNC void shortlist(Op op, U id) {
    U k = op[4], rows = k == 1 ? 4 : 3;
    auto x = f(), val = f(4096), ix = f(4112);
    for (U r = 0; r < rows; ++r) {
        load(x, (Ptr)op[1] + r * VOCAB + id * CHUNK, CHUNK);
        for (U j = 0; j < k; ++j) {
            U idx = argmax(x, CHUNK);
            val.SetValue(j, x.GetValue(idx));
            ix.ReinterpretCast<I>().SetValue(j, op[3] * VOCAB + id * CHUNK + idx);
            x.SetValue(idx, -3.4e38f);
            fence<HardEvent::S_V>();
        }
        if (k == 1) {
            for (U j = 1; j < 16; ++j) val.SetValue(j, -3.4e38f);
        }
        auto out = gm((FP)op[2] + r * 1280 + id * 16);
        fence<HardEvent::S_MTE3>();
        DataCopy(out, val, 16);
        DataCopy(out[640], ix, 16);
        wait();
    }
}
FUNC void local_top(Op op, U r) {
    U k = op[3];
    if (r >= (k == 1 ? 4 : 3)) return;
    auto x = f(), pairs = f(2048);
    DataCopy(x, gm((FP)op[1] + r * 1280), 1280);
    fence<HardEvent::MTE2_V>();
    for (U j = 0; j < k; ++j) {
        U idx = argmax(x, 640);
        pairs.SetValue(j, x.GetValue(idx));
        pairs.ReinterpretCast<I>().SetValue(k + j, x.ReinterpretCast<I>().GetValue(640 + idx));
        x.SetValue(idx, -3.4e38f);
        fence<HardEvent::S_V>();
    }
    if (k == 1) {
        // Independently written DMA blocks avoid sharing a scalar cache line.
        auto dst = gm((FP)op[2] + r * 8);
        fence<HardEvent::S_MTE3>();
        DataCopy(dst, pairs, 8);
    } else {
        auto dst = gm((FP)op[2] + r * 32);
        fence<HardEvent::S_MTE3>();
        DataCopy(dst, pairs, 32);
    }
}
DEV void write_one(IP p, I x) { *p = x; flush(p); }
// Rank 0 first on both devices. Resolve equal scores by global token ID.
FUNC void verify(Op op, U id) {
    if (id) return;
    auto a = f(), b = f(32);
    DataCopy(a, gm((FP)op[1]), 32);
    DataCopy(b, gm((FP)op[2]), 32);
    fence<HardEvent::MTE2_S>();
    IP ids = (IP)op[3], winners = (IP)op[4], emitted = (IP)op[5];
    IP length = (IP)op[7], gram = (IP)op[8];
    flush(ids); flush(length); flush(gram);
    I accepted = 0, next = -1;
    for (I r = 0; r < 4; ++r) {
        I w = (a.GetValue(8*r) >= b.GetValue(8*r) ? a : b).ReinterpretCast<I>().GetValue(8*r + 1);
        winners[r] = w;
        emitted[r] = r <= accepted ? w : -1;
        if (r == accepted) {
            next = w;
            if (r < 3 && ids[r + 1] == w) ++accepted;
        }
    }
    flush(winners); flush(emitted);
    gram[0] = accepted ? ids[accepted - 1] : gram[1];
    gram[1] = ids[accepted];
    flush(gram);
    write_one((IP)op[6], accepted);
    write_one(length, *length + accepted + 1);
    write_one(ids, next);
}
FUNC void merge_top(Op op, U row) {
    if (row >= 3) return;
    auto ab = f(), result = f(128);
    DataCopy(ab, gm((FP)op[1] + row * 32), 32);
    DataCopy(ab[32], gm((FP)op[2] + row * 32), 32);
    fence<HardEvent::MTE2_S>();
    U i = 0, j = 32;
    for (U t = 0; t < 16; ++t) {
        U index = ab.GetValue(i) >= ab.GetValue(j) ? i++ : j++;
        result.SetValue(t, ab.GetValue(index));
        result.ReinterpretCast<I>().SetValue(16 + t, ab.ReinterpretCast<I>().GetValue(index + 16));
    }
    fence<HardEvent::S_MTE3>();
    auto dst = gm((FP)op[3] + row * 32);
    DataCopy(dst, result, 32);
}
// Score only the 16 outgoing edges of the selected predecessor.
FUNC void select_step(Op op, U id) {
    U row = op[6];
    IP ids = (IP)op[1];
    FP pairs = (FP)op[2] + row * 32;
    if (id < 16) {
        flush(ids);
        auto t = f(2048).ReinterpretCast<I>();
        DataCopy(t, gm((IP)pairs + 16), 16);
        fence<HardEvent::MTE2_S>();
        U prev = ids[row], next = t.GetValue(id);
        auto x = f(), h = f(256), w = f(512);
        load(x, (Ptr)op[3] + prev * 256, 256);
        load(h, (Ptr)op[4] + row * 256, 256);
        load(w, (Ptr)op[5] + next * 256, 256);
        Mul(x, x, h, 256); v();
        round_bf(x, 256);
        Mul(x, x, w, 256); v();
        ReduceSum(h, x, f(46080), 256); v();
        round_bf(h, 8);
        auto edge = gm((FP)op[7] + id * 8);
        fence<HardEvent::V_MTE3>();
        DataCopy(edge, h, 8);
    }
    SyncAll<true>();
    if (!id) {
        auto edges = f(), scores = f(256);
        DataCopy(edges, gm((FP)op[7]), 128);
        DataCopy(scores, gm(pairs), 32);
        fence<HardEvent::MTE2_S>();
        float best = -3.4e38f;
        I token = -1;
        for (U j = 0; j < 16; ++j) {
            float score = scores.GetValue(j) + edges.GetValue(j * 8);
            if (score > best) {
                token = scores.ReinterpretCast<I>().GetValue(j + 16);
                best = score;
            }
        }
        write_one(ids + row + 1, token);
    }
}
}
