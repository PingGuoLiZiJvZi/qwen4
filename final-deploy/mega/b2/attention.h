#pragma once
#include "cube.h"
#include "vector.h"

namespace b2 {
constexpr U WINDOW = 2112; // 512 groups, up to three raw tokens and zero padding

// QSA index [16,128] x [n,128]^T or main/draft GQA [8,d] x [2112,d]^T.
FUNC void scores(Op p) {
    U rows = p[4], n = p[5], d = p[6], heads = rows == 2 ? 16 : 8;
    U perRow = n / 64, jobs = rows * perRow, first = perRow;
    U live[2]{n,n};
    if (rows == 2) {
        IP length = (IP)p[7];
        fresh(length);
        live[0] = length[0] / 4 + 1;
        live[1] = length[1] / 4 + 1;
        first = (live[0] + 63) / 64;
        jobs = first + (live[1] + 63) / 64;
    }
    U last = rows;
    LocalTensor<BF> a(TPosition::A1, 0, 4096);
    LocalTensor<BF> b(TPosition::B1, 8192, 16384);
    LocalTensor<BF> a0(TPosition::A2, 0, 4096);
    LocalTensor<BF> b0(TPosition::B2, 0, 16384);
    LocalTensor<float> c0(TPosition::CO1, 0, 1024);
    for (U job = GetBlockIdx(); job < jobs; job += AIC) {
        U r = rows == 2 ? U(job >= first) : job / perRow;
        U start = (rows == 2 ? job - r * first : job % perRow) * 64;
        U remaining = rows == 2 ? live[r] - start : n - start;
        Nd2NzParams nd{};
        nd.ndNum = 1; nd.nValue = remaining < 64 ? remaining : 64; nd.dValue = d;
        nd.srcDValue = rows == 2 ? d : d * 2;
        nd.dstNzC0Stride = 64; nd.dstNzNStride = nd.dstNzMatrixStride = 1;
        if (r != last) loadInput(a, (P)p[1] + r * d * heads, heads, d);
        DataCopy(b, gm((P)p[2] + (r * n + start) * nd.srcDValue), nd); ALL;
        LoadData2DParams ap{}, bp{};
        ap.repeatTimes = d / 16; bp.repeatTimes = d / 4;
        ap.srcStride = bp.srcStride = 1;
        if (r != last) LoadData(a0, a, ap);
        last = r;
        LoadData(b0, b, bp); ALL;
        MmadParams mm;
        mm.m = heads; mm.n = 64; mm.k = d; mm.cmatrixInitVal = true;
        Mmad(c0, a0, b0, mm); ALL;
        FixpipeParamsV220 fix(64, heads, 16, n, false);
        auto dst = gm((FP)p[3] + r * heads * n + start);
        Fixpipe<float, float, CFG_ROW_MAJOR>(dst, c0, fix); ALL;
    }
}

// PB @ V. ND-to-NZ loads V from interleaved KV. L0B reads K16 x N16
// blocks in transposed order, with one 64-column result per task.
FUNC void weighted(Op p) {
    U d = p[4];
    LocalTensor<BF> a(TPosition::A1, 0, WINDOW * 16);
    LocalTensor<BF> b(TPosition::B1, 131072, 16384);
    LocalTensor<BF> a0(TPosition::A2, 0, 4096);
    LocalTensor<BF> b0(TPosition::B2, 0, 16384);
    LocalTensor<float> c0(TPosition::CO1, 0, 1024);
    for (U job = GetBlockIdx(); job < M * d / 64; job += AIC) {
        U r = job / (d / 64), col = job % (d / 64) * 64;
        loadInput(a, (P)p[1] + r * 8 * WINDOW, 8, WINDOW);
        for (U start = 0; start < WINDOW; start += 256) {
            U k = WINDOW - start < 256 ? WINDOW - start : 256;
            Nd2NzParams nd{};
            nd.ndNum = 1; nd.nValue = k; nd.dValue = 64; nd.srcDValue = d * 2;
            nd.dstNzC0Stride = k; nd.dstNzNStride = nd.dstNzMatrixStride = 1;
            DataCopy(b, gm((P)p[2] + (r * WINDOW + start) * d * 2 + d + col), nd); ALL;
            LoadData2DParams ap{}, bp{};
            ap.repeatTimes = k / 16; ap.srcStride = 1;
            LoadData(a0, a[start * 16], ap);
            bp.ifTranspose = true; bp.repeatTimes = 4; bp.srcStride = k / 16;
            for (U j = 0; j < k; j += 16)
                LoadData(b0[j * 64], b[j * 16], bp);
            ALL;
            MmadParams mm;
            mm.m = 8; mm.n = 64; mm.k = k; mm.cmatrixInitVal = start == 0;
            Mmad(c0, a0, b0, mm); ALL;
        }
        FixpipeParamsV220 fix(64, 8, 16, d, false);
        fix.quantPre = QuantMode_t::F322BF16;
        auto dst = gm((P)p[3] + r * d * 8 + col);
        Fixpipe<BF, float, CFG_ROW_MAJOR>(dst, c0, fix); ALL;
    }
}
DEV void rope(F x, P w, P table, U pos, U d, U rot, bool gemma) {
    norm(x, w, d, gemma);
    rounded(x, d);
    read(table + pos * rot, f(2048), rot);
    U h = rot / 2;
    Mul(f(2304), x, f(2048), h);
    Mul(f(2304 + h), x[h], f(2048), h);
    Mul(f(2304 + rot), x[h], f(2048 + h), h);
    Mul(f(2304 + rot + h), x, f(2048 + h), h);
    if (rot == 64) rounded(f(2304), rot * 2);
    else VEC;  // DFlash2 RoPE promotes BF16 cos/sin for the complete rotation
    Sub(x, f(2304), f(2304 + rot), h);
    Add(x[h], f(2304 + h), f(2304 + rot + h), h); VEC;
}
FUNC void indexPrepare(Op p) {
    U i = GetBlockIdx(), r = i / 5, head = i % 5, b = r / 4;
    IP lengths = (IP)p[1];
    fresh(lengths);
    U pos = lengths[b] + r % 4;
    P src = (P)p[2] + r * 640 + head * 128;
    if (head < 4) {
        read(src, f(0), 128);
        rope(f(0), (P)p[3], (P)p[4], pos, 128, 64, true);
        write((P)p[5] + (r * 4 + head) * 128, f(0), 128);
    } else {
        move((P)p[6] + (b * 8 + pos % 8) * 128, src, 128);
    }
}
FUNC void indexPool(Op p) {
    U b = GetBlockIdx();
    if (b >= 2) return;
    IP lengths = (IP)p[1];
    fresh(lengths);
    U pos = lengths[b] / 4 * 4;
    read((P)p[2] + (b * 8 + pos % 8) * 128, f(0), 512);
    for (U j = 1; j < 4; ++j) { Add(f(0), f(0), f(j * 128), 128); VEC; }
    Muls(f(0), f(0), .25f, 128); rounded(f(0), 128);
    rope(f(0), (P)p[3], (P)p[4], pos, 128, 64, true);
    write((P)p[5] + (b * p[6] + pos / 4) * 128, f(0), 128);
}
DEV void merge(F dst, F src, U width, U queues) {
    uint16_t w = width, lens[4] = {w,w,w,w};
    MrgSort4Info info(lens, false, queues == 2 ? 3 : 15, 1);
    info.repeatTimes = queues == 2 ? 1 : queues / 4;
    MrgSort(dst, MrgSortSrcList<float>(src, src[2*width], src[4*width], src[6*width]), info); VEC;
}
// Reduce each 4096-key segment to a sorted 512-entry run.
FUNC void indexSort(Op p) {
    IP lengths = (IP)p[1];
    fresh(lengths);
    U parts = p[5] / 4096;
    for (U i = GetBlockIdx(); i < M * parts; i += AIV) {
        U r = i / parts, base = (i % parts) * 4096;
        U visible = (lengths[r / 4] + r % 4 + 1) / 4;
        if (base >= visible) continue;
        U keep = visible - base < 4096 ? visible - base : 4096;
        U a = (keep + 7) / 8 * 8;
        U width = 512;
        while (width < keep) width *= 2;
        auto indices = ub<U>(65536);
        auto src = gm((FP)p[2] + r * 4 * p[5] + base);
        if (keep == 4096) {
            DataCopy(f(0), src, DataCopyParams{4,512,uint16_t((p[5] - 4096) / 8),0});
        } else {
            DataCopyPad(f(0), src, DataCopyExtParams{4,4*keep,U(4*(p[5]-keep)),0,0},
                        DataCopyPadExtParams<float>{false,0,0,0.f});
        }
        DataCopy(indices, gm((__gm__ U*)p[3] + base), width); ALL;
        Maxs(f(0), f(0), 0.f, 4*a); VEC;
        for (U j = 1; j < 4; ++j) { Add(f(0), f(0), f(j*a), a); VEC; }
        if (keep < width) {
            if (a < width) Duplicate(f(a), -3.4e38f, width - a);
            ALL;
            for (U j = keep; j < a; ++j) f(0).SetValue(j, -3.4e38f);
            ALL;
        }
        Sort32(f(20480), f(0), indices, width / 32); VEC;
        merge(f(28672), f(20480), 32, width / 32);
        merge(f(20480), f(28672), 128, width / 128);
        if (width >= 1024) merge(f(28672), f(20480), 512, width / 512);
        if (width == 4096) merge(f(20480), f(28672), 2048, 2);
        ALL;
        DataCopy(gm((FP)p[4] + i * 1024), f(width == 512 || width == 4096 ? 20480 : 28672), 1024); ALL;
    }
}
FUNC void indexMerge(Op p) {
    U r = GetBlockIdx(), parts = p[3];
    if (r >= M) return;
    IP lengths = (IP)p[4];
    fresh(lengths);
    FP rows = (FP)p[1] + r * parts * 1024;
    U visible = (lengths[r / 4] + r % 4 + 1) / 4;
    parts = (visible + 4095) / 4096;
    if (!parts) return;
    DataCopy(f(0), gm(rows), 1024); ALL;
    for (U j = 1; j < parts; ++j) {
        DataCopy(f(1024), gm(rows + j * 1024), 1024); ALL;
        merge(f(4096), f(0), 512, 2);
        DataCopy(f(0), f(4096), 1024); ALL;
    }
    auto indices = ub<U>(32768);
    Extract(f(2048), indices, f(0), 16); ALL;
    DataCopy(gm((__gm__ U*)p[2] + r * 512), indices, 512); ALL;
}

FUNC void mainQKV(Op p) {
    IP lengths = (IP)p[1];
    fresh(lengths);
    for (U i = GetBlockIdx(); i < M * 9; i += AIV) {
        U r = i / 9, head = i % 9, b = r / 4, pos = lengths[b] + r % 4;
        P x = (P)p[2] + r * 4608 + head * 512;
        read(x, f(0), 256);
        rope(f(0), (P)p[head < 8 ? 3 : 4], (P)p[5], pos, 256, 64, true);
        if (head < 8) write((P)p[6] + (r * 8 + head) * 256, f(0), 256);
        else {
            P kv = (P)p[7] + r * 512;
            write(kv, f(0), 256);
            move(kv + 256, x + 256, 256);
        }
    }
}
struct MainKV {
    P current, keys, values;
    LocalTensor<I> pages;
    U length, block;
    L stride;

    // Each aligned four-token group stays in one GBSA page. Only the
    // committed prefix comes from vLLM, even when the page has room left.
    DEV void copy(LocalTensor<BF> dst, U pos, U count) {
        U old = pos < length ? length - pos : 0;
        if (old > count) old = count;
        if (old) {
            U page = pos / block;
            L offset = L(pages.GetValue(page)) * stride + (pos - page * block) * 256;
            // Interleave separate K and V views as [token,2,256] in UB.
            DataCopyParams rows{uint16_t(old), 16, 0, 16};
            DataCopy(dst, gm(keys + offset), rows);
            DataCopy(dst[256], gm(values + offset), rows);
        }
        if (old < count)
            DataCopy(dst[old * 512], gm(current + (pos + old - length) * 512), (count - old) * 512);
    }
};
FUNC void gatherKV(Op p) {
    // Five AIVs per row. The last owns 96 selected groups plus 64 tail/pad rows.
    constexpr U GROUP = 4 * 512, PANEL = 16;
    U r = GetBlockIdx() / 5, lane = GetBlockIdx() % 5, base = lane * 104;
    U span = lane == 4 ? WINDOW / 4 - base : 104;
    IP lengths = (IP)p[1];
    fresh(lengths);
    U b = r / 4, length = lengths[b];
    U visible = length + r % 4 + 1, full = visible / 4;
    U count = full < 512 ? full : 512;
    U take = count > base ? count - base : 0;
    if (take > span) take = span;
    // Two 64 KiB panels, indices, then <=32 KiB for 1M/128 live pages.
    MainKV cache{(P)p[2] + b * 4 * 512, (P)p[6], (P)p[7], ub<I>(133120),
                 length, U(p[10]), p[11]};
    P out = (P)p[5] + r * WINDOW * 512 + base * GROUP;
    auto idx = ub<I>(131072);
    bool tail = take < span && base + take == count && visible % 4;
    if (take) {
        auto src = gm((IP)p[4] + r * 512 + base);
        if (take % 8 == 0) DataCopy(idx, src, take);
        else DataCopyPad(idx, src, DataCopyExtParams{1, take * 4, 0, 0, 0},
                         DataCopyPadExtParams<I>{false, 0, 0, 0});
    }
    if (take || tail) {
        if (length) {
            U pages = (length + cache.block - 1) / cache.block;
            DataCopyPad(cache.pages, gm((IP)p[8] + b * p[9]), DataCopyExtParams{1, pages * 4, 0, 0, 0},
                        DataCopyPadExtParams<I>{false, 0, 0, 0});
        }
        SetFlag<HardEvent::MTE2_S>(0);
        WaitFlag<HardEvent::MTE2_S>(0);
    }
    U panels = (take + PANEL - 1) / PANEL;
    for (U t = 0; t < panels; ++t) {
        U h = t & 1, start = t * PANEL, n = take - start;
        if (n > PANEL) n = PANEL;
        auto tile = ub<BF>(h * 65536);
        if (t >= 2) WaitFlag<HardEvent::MTE3_MTE2>(h);
        for (U j = 0; j < n; ++j)
            cache.copy(tile[j * GROUP], idx.GetValue(start + j) * 4, 4);
        SetFlag<HardEvent::MTE2_MTE3>(h);
        WaitFlag<HardEvent::MTE2_MTE3>(h);
        DataCopy(gm(out + start * GROUP), tile, n * GROUP);
        if (t + 2 < panels) SetFlag<HardEvent::MTE3_MTE2>(h);
    }
    ALL;
    if (take == span) return;
    // Emit zero-only panels first. Only the first incomplete panel may see
    // the raw tail, which follows the last full source group even after top-k.
    U left = span - take;
    P pad = out + take * GROUP;
    auto zeros = ub<BF>(0);
    Duplicate(f(0), 0.f, PANEL * GROUP / 2); ALL;
    for (U start = PANEL; start < left; start += PANEL) {
        U n = left - start < PANEL ? left - start : PANEL;
        DataCopy(gm(pad + start * GROUP), zeros, n * GROUP);
    }
    if (tail) {
        if (left > PANEL) { ALL; }
        cache.copy(zeros, full * 4, visible % 4); ALL;
    }
    DataCopy(gm(pad), zeros, (left < PANEL ? left : PANEL) * GROUP); ALL;
}
FUNC void softmax(Op p) {
    IP lengths = (IP)p[1];
    fresh(lengths);
    for (U i = GetBlockIdx(); i < M * 8; i += AIV) {
        U r = i / 8, visible = lengths[r / 4] + r % 4 + 1;
        bool draft = p[4];
        U n = visible < H ? visible : H + (draft ? 0 : visible % 4);
        DataCopy(f(0), gm((FP)p[2] + i * WINDOW), WINDOW); ALL;
        Muls(f(0), f(0), draft ? .08838834764831845f : .0625f, WINDOW); VEC;
        ReduceMax<float>(f(2200), f(0), f(2304), n, false); ALL;
        Adds(f(0), f(0), -f(2200).GetValue(0), n); VEC;
        Exp(f(0), f(0), n);
        float denom = sum(f(0), n);
        Muls(f(0), f(0), 1.f / denom, n); VEC;
        U aligned = (n + 7) / 8 * 8;
        if (aligned < WINDOW) Duplicate(f(aligned), 0.f, WINDOW - aligned);
        ALL;
        for (U j = n; j < aligned; ++j) f(0).SetValue(j, 0.f);
        ALL;
        write((P)p[3] + i * WINDOW, f(0), WINDOW);
    }
}
FUNC void mainGate(Op p) {
    for (U i = GetBlockIdx(); i < M * 8; i += AIV) {
        read((P)p[1] + i * 256, f(0), 256);
        read((P)p[2] + i / 8 * 4608 + i % 8 * 512 + 256, f(256), 256);
        sigmoid(f(512), f(256), 256); rounded(f(512), 256);
        Mul(f(0), f(0), f(512), 256);
        write((P)p[3] + i * 256, f(0), 256);
    }
}
}
