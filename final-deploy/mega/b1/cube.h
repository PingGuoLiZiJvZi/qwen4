#pragma once
#include "common.h"
namespace b1 {
// Dense and shared weights use [N/tile,K/16,tile,16].
// The wide expert down projection still consumes the same shared N64 pack.
DEV void load_a(LocalTensor<BF> a, Ptr x, U rows, U k) {
    Nd2NzParams p{};
    p.ndNum = 1;
    p.nValue = rows;
    p.dValue = p.srcDValue = k;
    p.dstNzC0Stride = 16;
    p.dstNzNStride = p.dstNzMatrixStride = 1;
    DataCopy(a, gm(x), p);
}

template<U NT, U BK> DEV void fetch(LocalTensor<BF> b, Ptr w, Ptr routed, IP expert,
               U nt, U k, U task, U tile) {
    constexpr U BE = NT * BK;
    U panel = task;
    if (expert) {
        U e = expert[1 + task / nt];
        panel = task % nt;
        if (e != 256) {
            // vLLM NZ [E,K/16,N,16]. Gate precedes up along N.
            U n = nt * NT;
            L offset = (L(e) * k + tile * BK) * n + panel * NT * 16;
            DataCopy(b, gm(routed + offset), DataCopyParams{BK / 16, NT, uint16_t(n - NT), 0});
            return;
        }
    }
    if constexpr (NT == 128) {
        // Reassemble the two neighbouring shared N64 panels in L1.
        // One 16x64 group is 64 DMA blocks; alternate their destinations.
        Ptr src = w + L(panel) * NT * k;
        DataCopyParams pieces{BK / 16, 64, 0, 64};
        DataCopy(b, gm(src), pieces);
        DataCopy(b[64 * 16], gm(src + 64 * BK), pieces);
    } else {
        DataCopy(b, gm(w + L(panel) * NT * k + tile * BE), BE);
    }
}

// AIC only. Argument 7 optionally supplies the compact expert union (shared
// first), in which case down uses one [4,256] activation per union member.
// HC down has only 256 low-rank and 4 injection channels. Use 16-wide
// panels on 16/17 cores instead of 64-wide panels on 4/5 cores.
template<U NT = 64, U BK = 256, bool ROUTER = false> FUNC void project(Op op) {
    constexpr U BE = NT * BK, AE = 16 * BK;
    // K256 remains a single MMAD. An N128 panel fills L0B and uses one
    // M_MTE1 event to protect it. Three independent B slots still fit in L1.
    constexpr bool WIDE = NT == 128;
    constexpr U SLOTS = WIDE ? 3 : 5, BUFFERS = WIDE ? 1 : 2;
    static_assert(327680 + BE * SLOTS * 2 <= 524288 && BE * BUFFERS * 2 <= 65536);
    Ptr x = (Ptr)op[1], w = (Ptr)op[2], y = (Ptr)op[3];
    U rows = op[4], k = WIDE ? 256 : op[5], n = WIDE ? 2048 : op[6];
    IP expert = (IP)op[7];
    Ptr routed = (Ptr)op[10];
    U nt = n / NT, kt = k / BK;
    // The route table is data dependent. Dense weights are immutable and
    // can enter L1 as soon as the preceding projection has released it.
    bool down = WIDE || (expert && k == BK);
    // Gate-up consumed the same immutable union immediately before SwiGLU.
    // Its down weights can be fetched concurrently with that activation.
    bool wait_route = expert && !down;
    if (wait_route) CrossCoreWaitFlag(5);
    if (expert) dcci(expert, cache_line_t::ENTIRE_DATA_CACHE, dcci_dst_t::CACHELINE_OUT);
    U tasks = nt * (expert ? expert[0] : 1);
    U id = GetBlockIdx();
    if (id >= tasks) {
        if (!wait_route) CrossCoreWaitFlag(5);
        return;
    }
    U total = ((tasks - 1 - id) / AIC + 1) * kt;
    LocalTensor<BF> a(TPosition::A1, 0, 16 * 10240);
    LocalTensor<BF> b(TPosition::B1, 327680, BE * SLOTS);
    LocalTensor<BF> a0(TPosition::A2, 0, BUFFERS * AE);
    LocalTensor<BF> b0(TPosition::B2, 0, BUFFERS * BE);
    LocalTensor<float> c0(TPosition::CO1, 0, 16 * NT);
    if (wait_route) load_a(a, x, rows, k);
    for (U s = 0; s < SLOTS && s < total; ++s) {
        fetch<NT, BK>(b[s * BE], w, routed, expert, nt, k, id + s / kt * AIC, s % kt);
        SetFlag<HardEvent::MTE2_MTE1>(s);
    }
    if (!wait_route) {
        CrossCoreWaitFlag(5);
        if (down) {
            // All 33 activation tiles (264 KiB) fit below the B slots.
            Nd2NzParams q{};
            q.ndNum = tasks / nt; q.nValue = rows; q.dValue = q.srcDValue = k;
            q.srcNdMatrixStride = rows * k; q.dstNzMatrixStride = 16 * k;
            q.dstNzC0Stride = 16; q.dstNzNStride = 1;
            DataCopy(a, gm(x), q);
        } else load_a(a, x, rows, k);
        SetFlag<HardEvent::MTE2_MTE1>(5);
        WaitFlag<HardEvent::MTE2_MTE1>(5);
    }
    SetFlag<HardEvent::M_MTE1>(0);
    if constexpr (!WIDE) SetFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::FIX_M>(0);
    for (U i = 0; i < total; ++i) {
        U s = i % SLOTS, h = i % BUFFERS, t = i % kt;
        WaitFlag<HardEvent::M_MTE1>(h);
        WaitFlag<HardEvent::MTE2_MTE1>(s);
        LoadData2DParams ap{}, bp{};
        ap.repeatTimes = BK / 16;
        bp.repeatTimes = BE / 256;
        ap.srcStride = bp.srcStride = 1;
        LoadData(a0[h * AE], a[(down ? (id + i * AIC) / nt : t) * AE], ap);
        LoadData(b0[h * BE], b[s * BE], bp);
        SetFlag<HardEvent::MTE1_M>(h);
        if (i + SLOTS < total) {
            U next = i + SLOTS;
            SetFlag<HardEvent::MTE1_MTE2>(s);
            WaitFlag<HardEvent::MTE1_MTE2>(s);
            fetch<NT, BK>(b[s * BE], w, routed, expert, nt, k,
                  id + next / kt * AIC, next % kt);
            SetFlag<HardEvent::MTE2_MTE1>(s);
        }
        WaitFlag<HardEvent::MTE1_M>(h);
        if (!t) WaitFlag<HardEvent::FIX_M>(0);
        MmadParams mm;
        mm.m = rows; mm.n = NT; mm.k = BK; mm.cmatrixInitVal = !t;
        Mmad(c0, a0[h * AE], b0[h * BE], mm);
        PipeBarrier<PIPE_M>();
        SetFlag<HardEvent::M_MTE1>(h);
        if (t + 1 == kt) {
            SetFlag<HardEvent::M_FIX>(0);
            WaitFlag<HardEvent::M_FIX>(0);
            U task = id + i / kt * AIC;
            FixpipeParamsV220 fix(NT, rows, 16, n, false);
            if constexpr (ROUTER) {
                auto dst = gm((FP)op[3] + task * NT);
                Fixpipe<float, float, CFG_ROW_MAJOR>(dst, c0, fix);
            } else {
                auto dst = gm(y + task / nt * rows * n + task % nt * NT);
                fix.quantPre = QuantMode_t::F322BF16;
                Fixpipe<BF, float, CFG_ROW_MAJOR>(dst, c0, fix);
            }
            SetFlag<HardEvent::FIX_M>(0);
        }
    }
    WaitFlag<HardEvent::M_MTE1>(0);
    if constexpr (!WIDE) WaitFlag<HardEvent::M_MTE1>(1);
    WaitFlag<HardEvent::FIX_M>(0);
}
}
