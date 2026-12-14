#pragma once
#include "attention.h"
namespace b2 {
FUNC void concatFeatures(Op p) {
    U i = GetBlockIdx(), row = i / 5, layer = i % 5;
    move((P)p[6] + i * H, (P)p[1 + layer] + row * H, H);
}
// Expose only tokens actually committed to the target history. The draft
// queries stay in a separate four-position buffer even when the ring wraps.
FUNC void draftContext(Op p) {
    U i = GetBlockIdx(), b = i / 4;
    if (b >= 2) return;
    IP lengths = (IP)p[1], accepted = (IP)p[2];
    fresh(lengths);
    if (i % 4 > accepted[b]) return;
    U pos = lengths[b] + i % 4;
    read((P)p[3] + i * 256, f(0), 256);
    rope(f(0), (P)p[4], (P)p[5], pos, 128, 128, false);
    write((P)p[6] + (b * H + pos % H) * 256, f(0), 256);
}
FUNC void draftQKV(Op p) {
    IP lengths = (IP)p[1];
    fresh(lengths);
    for (U i = GetBlockIdx(); i < M * 9; i += AIV) {
        U r = i / 9, head = i % 9, pos = lengths[r / 4] + r % 4;
        U n = head == 8 ? 256 : 128;
        read((P)p[2] + r * 1280 + head * 128, f(0), n);
        rope(f(0), (P)p[head == 8 ? 4 : 3], (P)p[5], pos, 128, 128, false);
        if (head == 8) write((P)p[7] + r * 256, f(0), n);
        else write((P)p[6] + (r * 8 + head) * 128, f(0), n);
    }
}
FUNC void draftWindow(Op p) {
    IP lengths = (IP)p[1];
    fresh(lengths);
    for (U job = GetBlockIdx(); job < M * 33; job += AIV) {
        U r = job / 33, b = r / 4, offset = job % 33 * 64;
        U end = lengths[b], visible = end + r % 4 + 1;
        U start = (visible > H ? visible - H : 0) + offset;
        U copied = 0;
        if (start + 64 > visible) {
            Duplicate(f(0), 0.f, 16384); VEC;
            Cast(buf(), f(0), RoundMode::CAST_RINT, 16384); ALL;
        }
        while (start < visible && copied < 64) {
            U count = 64 - copied;
            P src;
            if (start < end) {
                U index = start % H;
                if (count > H - index) count = H - index;
                if (count > end - start) count = end - start;
                src = (P)p[2] + (b * H + index) * 256;
            } else {
                if (count > visible - start) count = visible - start;
                src = (P)p[3] + (b * 4 + start - end) * 256;
            }
            DataCopy(buf()[copied * 256], gm(src), count * 256);
            copied += count;
            start += count;
        }
        ALL;
        DataCopy(gm((P)p[4] + (r * WINDOW + offset) * 256), buf(), 16384); ALL;
    }
}
FUNC void draftConv(Op p) {
    U i = GetBlockIdx(), r = i / 4, start = i % 4 * 512, side = p[5];
    if (r >= M) return;
    U taps = r % 4 == 0 ? 1 : 2;
    read((P)p[2] + r * 512 + side * 256, f(0), 256);
    for (U t = 0; t < taps; ++t) {
        // One delta per group of 16 consecutive channels.
        Brcb(f(256), f(t * 128 + start / 16), 4, {1,8}); VEC;
        read((P)p[1] + (r-t) * H + start, f(512), 512);
        read((P)p[3] + (side * 2 + t) * H + start, f(1024), 512);
        for (U half = 0; half < 16; half += 8)
            Add(f(1024+half), f(1024+half), f(256), 8, 32, {1,1,1,2,2,1});
        rounded(f(1024), 512);
        Mul(f(1536 + t*512), f(1024), f(512), 512);
        rounded(f(1536 + t*512), 512);
    }
    if (taps == 2) Add(f(1536), f(1536), f(2048), 512);
    write((P)p[4] + r * H + start, f(1536), 512);
}
FUNC void residual(Op p) {
    U i = GetBlockIdx();
    if (i >= M) return;
    auto x = f(0), tmp = f(H), lanes = f(2*H), scale = f(2*H+64), one = f(2*H+72);
    read((P)p[1] + i * H, x, H);
    read((P)p[2] + i * H, tmp, H);
    Add(x, x, tmp, H);
    write((P)p[3] + i * H, x, H);
    // AddRmsNormBias single-N BF16 keeps a rounded residual and a second
    // BF16 boundary after normalization, before gamma. Plain RMS has neither.
    Cast(x, buf(), RoundMode::CAST_NONE, H); VEC;
    Mul(tmp, x, x, H); VEC;
    Muls(tmp, tmp, 1.f / float(H), H);
    Duplicate(lanes, 0.f, 64); VEC;
    Add(lanes, tmp, lanes, 64, H/64, BinaryRepeatParams{1,1,1,0,8,0}); VEC;
    WholeReduceSum<float>(scale, lanes, 64, 1, 1, 1, 8); VEC;
    Adds(scale, scale, 1.e-6f, 1); VEC;
    Sqrt(scale, scale, 1);
    Duplicate(one, 1.f, 8); VEC;
    Div(scale, one, scale, 1); ALL;
    Muls(x, x, scale.GetValue(0), H);
    rounded(x, H);
    read((P)p[4], tmp, H);
    Mul(x, x, tmp, H);
    write((P)p[5] + i * H, x, H);
}
FUNC void proposalRows(Op p) {
    U i = GetBlockIdx();
    if (i < 6) move((P)p[2] + i * H, (P)p[1] + (i / 3 * 4 + i % 3 + 1) * H, H);
}
FUNC void commit(Op p) {
    if (GetBlockIdx()) return;
    IP ids = (IP)p[1], ngram = (IP)p[2], acc = (IP)p[3];
    fresh(ids);
    auto next = ub<I>(0);
    for (U b = 0; b < 2; ++b) {
        U j = acc[b];
        next.SetValue(b * 2, j ? ids[b * 4 + j - 1] : ngram[b * 2 + 1]);
        next.SetValue(b * 2 + 1, ids[b * 4 + j]);
        next.SetValue(4 + b, j);
        next.SetValue(6 + b, ((IP)p[4])[b]);
    }
    ALL;
    DataCopyPad(gm(ngram), next, DataCopyExtParams{1,16,0,0,0}); ALL;
    for (U i = 0; i < 2; ++i) {
        next.SetValue(8, next.GetValue(4 + i*2));
        next.SetValue(9, next.GetValue(5 + i*2));
        ALL;
        DataCopyPad(gm((IP)p[5+i]), next[8], DataCopyExtParams{1,8,0,0,0}); ALL;
    }
}
}
