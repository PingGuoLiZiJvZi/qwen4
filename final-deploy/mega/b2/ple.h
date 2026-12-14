#pragma once
#include "vector.h"
namespace b2 {
// Text PLE hash. Checkpoint multipliers keep the products below INT64_MAX.
// vLLM partitions the padded vocabulary by row. A head can span both ranks.
FUNC void ngram(Op p) {
    IP ids = (IP)p[1], prev = (IP)p[2];
    LP sizes = (LP)p[3], offsets = (LP)p[4], mult = (LP)p[5], tables = (LP)p[6];
    fresh(ids);
    for (U i = GetBlockIdx(); i < M * 16; i += AIV) {
        U r = i / 16, b = r / 4, head = i % 16;
        U last = r % 4 ? ids[r - 1] : prev[b * 2 + 1];
        U older = r % 4 >= 2 ? ids[r - 2] : prev[b * 2 + r % 4];
        if (last == 248044) older = last;
        L hash = L(ids[r]) * mult[0] ^ L(last) * mult[1];
        if (head >= 8) hash ^= L(older) * mult[2];
        L row = offsets[head] + hash % sizes[head];
        P dst = (P)p[9] + i * 128;
        if (row >= p[7] && row < p[8]) {
            U local = row - p[7];
            move(dst, (P)tables[local >> 22] + local % (1 << 22) * 128, 128);
        } else {
            Duplicate(buf().ReinterpretCast<uint16_t>(), uint16_t(0), 128); ALL;
            DataCopy(gm(dst), buf(), 128); ALL;
        }
    }
}
FUNC void pleGate(Op p) {
    U id = GetBlockIdx(), r = id / 4, branch = id % 4;
    if (r >= M) return;
    read((P)p[1] + id * H, f(0), H);
    read((P)p[2] + r * 10240 + branch * H, f(H), H);
    norm(f(0), (P)p[3] + branch * H, H, true);
    norm(f(H), (P)p[4] + branch * H, H, true);
    rounded(f(0), 2 * H);
    Mul(f(0), f(0), f(H), H);
    rounded(f(0), H);
    float dot = sum(f(0), H);
    Duplicate(f(0), dot, 16);
    rounded(f(0), 16);
    Muls(f(0), f(0), .02209708691207961f, 16);
    rounded(f(0), 16);
    Abs(f(16), f(0), 16); VEC;
    Maxs(f(16), f(16), 1.e-6f, 16); VEC;
    Sqrt(f(16), f(16), 16);
    rounded(f(16), 16);
    Muls(f(16), f(16), dot > 0.f ? 1.f : (dot < 0.f ? -1.f : 0.f), 16); VEC;
    sigmoid(f(0), f(16), 16); rounded(f(0), 16);
    read((P)p[2] + r * 10240 + 8192, f(H), H);
    Muls(f(H), f(H), f(0).GetValue(0), H);
    rounded(f(H), H);
    write((P)p[6] + id * H, f(H), H);
    norm(f(H), (P)p[5] + branch * H, H, true);
    IP lengths = (IP)p[8];
    fresh(lengths);
    U slot = (lengths[r / 4] + r % 4) % 13;
    write((P)p[7] + (r / 4 * 13 + slot) * 8192 + branch * H, f(H), H);
}
FUNC void pleConv(Op p) {
    U i = GetBlockIdx(), r = i / 4, b = r / 4, branch = i % 4;
    if (b >= 2) return;
    IP lengths = (IP)p[1];
    fresh(lengths);
    for (U j = 0; j < 4; ++j) {
        U slot = (lengths[b] + r % 4 + 4 + j * 3) % 13;
        read((P)p[2] + (b * 13 + slot) * 8192 + branch * H, f(j * H), H);
        read((P)p[3] + j * 8192 + branch * H, f(8192 + j * H), H);
    }
    Mul(f(0), f(0), f(8192), H); VEC;
    for (U j = 1; j < 4; ++j) {
        MulAddDst(f(0), f(j * H), f(8192 + j * H), H); VEC;
    }
    rounded(f(0), H);
    Silu(f(H), f(0), H); rounded(f(H), H);
    read((P)p[4] + i * H, f(0), H);
    Add(f(0), f(0), f(H), H); rounded(f(0), H);
    read((P)p[5] + i * H, f(H), H);
    Add(f(0), f(0), f(H), H);
    write((P)p[5] + i * H, f(0), H);
}
}
