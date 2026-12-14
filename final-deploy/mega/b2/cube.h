#pragma once
#include "common.h"
namespace b2 {
constexpr U SLOTS = 5;

DEV void loadInput(LocalTensor<BF> dst, P x, U rows, U k) {
    Nd2NzParams p{};
    p.ndNum = 1;
    p.nValue = rows;
    p.dValue = p.srcDValue = k;
    p.dstNzC0Stride = 16;
    p.dstNzNStride = p.dstNzMatrixStride = 1;
    DataCopy(dst, gm(x), p);
}

// HC down has only five N64 tiles. N16 gives one panel per AIC
// while K1024 retains the same contiguous 32 KiB B transfers.
template<U NT = 64, U BK = 256>
struct Project {
    static constexpr U KA = BK * 16, KB = BK * NT;
    P x, w, y;
    U rows, k, n;
    bool router;
    IP experts; // [count, shared, ordered unique routed experts ...]
    P routed;
    LocalTensor<BF> a{TPosition::A1, 0, 16 * 10240};
    LocalTensor<BF> b{TPosition::B1, 327680, KB * SLOTS};

    DEV void fetch(U i, U kt, U nt) {
        U tile = GetBlockIdx() + (i / kt) * AIC;
        U s = i % SLOTS;
        U panel = tile, expert = 256;
        if (experts) {
            U slot = tile / nt;
            expert = experts[1 + slot];
            panel = tile % nt;
            if (k == BK) loadInput(a[s * KA], x + slot * M * BK, M, BK);
        }
        if (expert != 256) {
            // vLLM NZ [E,K/16,N,16]. Gate precedes up along N.
            L offset = (L(expert) * k + i % kt * BK) * n + panel * NT * 16;
            DataCopy(b[s * KB], gm(routed + offset), DataCopyParams{BK / 16, NT, uint16_t(n - NT), 0});
        } else {
            // Dense and shared weights use [N/NT,K/16,NT,16].
            DataCopy(b[s * KB], gm(w + (L(panel) * kt + i % kt) * KB), KB);
        }
        SetFlag<HardEvent::MTE2_MTE1>(s);
    }

    DEV void run() {
        U kt = k / BK, nt = n / NT;
        // The route and the down activation are mutable. Dense B is
        // immutable and may fill L1 while AIVs are still producing A.
        if (experts) {
            CrossCoreWaitFlag(5);
            fresh(experts);
        }
        U id = GetBlockIdx(), tasks = nt * (experts ? experts[0] : 1);
        if (id >= tasks) {
            if (!experts) CrossCoreWaitFlag(5);
            return;
        }
        U total = ((tasks - id + AIC - 1) / AIC) * kt;
        LocalTensor<BF> a0(TPosition::A2, 0, 2 * KA);
        LocalTensor<BF> b0(TPosition::B2, 0, 2 * KB);
        LocalTensor<float> c0(TPosition::CO1, 0, 16 * NT);
        bool down = experts && k == BK;
        if (experts && !down) loadInput(a, x, rows, k);
        for (U s = 0; s < SLOTS && s < total; ++s) fetch(s, kt, nt);
        if (!experts) {
            CrossCoreWaitFlag(5);
            loadInput(a, x, rows, k);
            SetFlag<HardEvent::MTE2_MTE1>(SLOTS);
            WaitFlag<HardEvent::MTE2_MTE1>(SLOTS);
        }
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::FIX_M>(0);
        for (U i = 0; i < total; ++i) {
            U s = i % SLOTS, h = i & 1, t = i % kt;
            WaitFlag<HardEvent::M_MTE1>(h);
            WaitFlag<HardEvent::MTE2_MTE1>(s);
            LoadData2DParams ap{}, bp{};
            ap.repeatTimes = KA / 256;
            bp.repeatTimes = KB / 256;
            ap.srcStride = bp.srcStride = 1;
            LoadData(a0[h * KA], a[(down ? s : t) * KA], ap);
            LoadData(b0[h * KB], b[s * KB], bp);
            SetFlag<HardEvent::MTE1_M>(h);
            if (i + SLOTS < total) {
                SetFlag<HardEvent::MTE1_MTE2>(s);
                WaitFlag<HardEvent::MTE1_MTE2>(s);
                fetch(i + SLOTS, kt, nt);
            }
            WaitFlag<HardEvent::MTE1_M>(h);
            if (!t) WaitFlag<HardEvent::FIX_M>(0);
            MmadParams mm;
            mm.m = rows; mm.n = NT; mm.k = BK; mm.cmatrixInitVal = !t;
            Mmad(c0, a0[h * KA], b0[h * KB], mm);
            PipeBarrier<PIPE_M>();
            SetFlag<HardEvent::M_MTE1>(h);
            if (t + 1 == kt) {
                SetFlag<HardEvent::M_FIX>(0);
                WaitFlag<HardEvent::M_FIX>(0);
                U task = id + i / kt * AIC;
                U offset = task / nt * rows * n + task % nt * NT;
                FixpipeParamsV220 fix(NT, rows, 16, n, false);
                if (router) {
                    auto dst = gm((FP)y + offset);
                    Fixpipe<float, float, CFG_ROW_MAJOR>(dst, c0, fix);
                } else {
                    auto dst = gm(y + offset);
                    fix.quantPre = QuantMode_t::F322BF16;
                    Fixpipe<BF, float, CFG_ROW_MAJOR>(dst, c0, fix);
                }
                SetFlag<HardEvent::FIX_M>(0);
            }
        }
        WaitFlag<HardEvent::M_MTE1>(0);
        WaitFlag<HardEvent::M_MTE1>(1);
        WaitFlag<HardEvent::FIX_M>(0);
    }
};

FUNC void project(Op p) {
    if (p[8]) {
        Project<16,1024> hc{(P)p[1], (P)p[2], (P)p[3], M, 8192, 320, false, nullptr, nullptr};
        hc.run();
        return;
    }
    Project<> op{(P)p[1], (P)p[2], (P)p[3], U(p[4]), U(p[5]), U(p[6]), bool(p[9]), (IP)p[7], (P)p[10]};
    op.run();
}
}
