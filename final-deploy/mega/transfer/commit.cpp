#include "kernel_operator.h"
#include "plan.h"
using namespace AscendC;

namespace {
using U = uint32_t;
using L = uint64_t;
using Plan = __gm__ const L*;
using Ptr = __gm__ uint16_t*;
using Buf = LocalTensor<uint16_t>;
#define DEV __aicore__ inline

template<class T> DEV GlobalTensor<T> gm(__gm__ T* p) {
    GlobalTensor<T> t;
    t.SetGlobalBuffer(p);
    return t;
}

template<HardEvent e> DEV void fence(U h = 0) {
    SetFlag<e>(h);
    WaitFlag<e>(h);
}

DEV U slot(Plan p, U lane) {
    L addr = p[0] + p[1] * lane;
    return p[2] == 4 ? *(__gm__ U*)addr : U(*(__gm__ L*)addr);
}

DEV void invalid(GM_ADDR error, U code) {
    auto dst = (__gm__ U*)error + GetBlockIdx() * 16;
    *dst = code;
    dcci(dst, cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
}

DEV void copy(Buf buf, Ptr src, Ptr dst, U n) {
    DataCopy(buf, gm(src), n);
    fence<HardEvent::MTE2_MTE3>();
    auto out = gm(dst);
    DataCopy(out, buf, n);
    fence<HardEvent::MTE3_MTE2>();
}

// Each lane has 240 head pairs per snapshot. Six 64 KiB pairs per AIV
// use 128 KiB UB and keep both copy engines active across row boundaries.
DEV void stageRows(Buf buf, Plan plan, U batch, U count, U delta,
                   Ptr emitted, Ptr saved, GM_ADDR error) {
    U core = GetBlockIdx();
    constexpr U PAIR = 2 * HEAD;
    U offset = (core % 8) * PAIR, step = 0;
    // B1 alternates two sets of checkpoints. Only B2 needs a copy.
    if (batch == 2) for (U b = 0; b < batch; ++b) {
        for (U row = 0; row < count; ++row) {
            for (U i = 0; i < 6; ++i, ++step) {
                U layer = core / 8 + i * 5, h = i % 2;
                Plan p = plan + layer * ENTRY;
                U at = (b * 4 + row) * STATE + offset;
                if (step >= 2) WaitFlag<HardEvent::MTE3_MTE2>(h);
                DataCopy(buf[h * PAIR], gm((Ptr)p[9] + at), PAIR);
                fence<HardEvent::MTE2_MTE3>(h);
                auto dst = gm(saved + SAVED_GDN + layer * 8 * STATE + at);
                DataCopy(dst, buf[h * PAIR], PAIR);
                if (step + 2 < batch * count * 6) SetFlag<HardEvent::MTE3_MTE2>(h);
            }
        }
    }
    PipeBarrier<PIPE_ALL>();
    for (U b = 0; b < batch; ++b) {
        if (core < 30) {
            constexpr U N = 7 * 4096;
            copy(buf, (Ptr)plan[core * ENTRY + 4] + b * N,
                 saved + SAVED_CONV + (core * 2 + b) * N, N);
        } else if (core < 35) {
            U first = (core - 30) * 3, at = (b * 13 + first) * 8192;
            copy(buf, (Ptr)plan[30 * ENTRY + 4] + at, saved + SAVED_PLE + at,
                 (core == 34 ? 1 : 3) * 8192);
        } else {
            for (U j = core - 35; j < 10; j += 5) {
                Plan p = plan + (31 + j) * ENTRY;
                U main = slot(p, b);
                if (main >= p[3] || main % p[35] + delta + count > p[35]
                    || L(main) + delta + count > p[3]) {
                    invalid(error, 9);
                    continue;
                }
                main += delta;
                DataCopy(buf, gm((Ptr)p[12] + b * 2048), 2048);
                fence<HardEvent::MTE2_MTE3>();
                auto dst = gm(saved + SAVED_KV + (j * 2 + b) * 2048);
                DataCopy(dst, buf, 2048);
                // Each K/V pair is physically interleaved per kernel page.
                // The next kernel page is adjacent only inside this allocation.
                U block = p[18];
                for (U at = 0; at < count;) {
                    U pos = main + at, off = pos % block;
                    L kv = L(pos / block) * p[19] + off * 256;
                    U n = count - at < block - off ? count - at : block - off;
                    DataCopyParams rows{uint16_t(n), 16, 16, 0};
                    auto k = gm((Ptr)p[16] + kv), v = gm((Ptr)p[17] + kv);
                    DataCopy(k, buf[at * 512], rows);
                    DataCopy(v, buf[at * 512 + 256], rows);
                    at += n;
                }
                fence<HardEvent::MTE3_MTE2>();
            }
        }
    }
    if (core == 39) {
        DataCopyExtParams span{1, batch * 16, 0, 0, 0};
        DataCopyPad(buf, gm(emitted), span, DataCopyPadExtParams<uint16_t>{false,0,0,0});
        fence<HardEvent::MTE2_MTE3>();
        auto dst = gm(saved);
        DataCopyPad(dst, buf, span);
    }
    PipeBarrier<PIPE_ALL>();
}

// SD writes one chronological window in one or two runs. DS is the
// channel-major Mamba layout and needs a transpose before the write.
template<U TAPS, U WIDTH, U RING>
DEV void window(Buf buf, Plan p, U id, U b, U length, Ptr ring) {
    Ptr src = ring + b * RING * WIDTH;
    Ptr dst = (Ptr)p[5] + L(id) * p[6];
    U first = (length + RING + 1 - TAPS) % RING;
    if (p[8] == 1) {
        if constexpr (TAPS == 9) {
            U j = GetBlockIdx() - 30;
            copy(buf, src + (first + j) % RING * WIDTH, dst + j * WIDTH, WIDTH);
        } else {
            U n = first + TAPS > RING ? RING - first : TAPS;
            copy(buf, src + first * WIDTH, dst, n * WIDTH);
            if (n < TAPS) copy(buf, src, dst + n * WIDTH, (TAPS - n) * WIDTH);
        }
        return;
    }
    if constexpr (TAPS == 9) {
        if (GetBlockIdx() != 30) return;
    }
    for (U col = 0; col < WIDTH; col += 1024) {
        for (U j = 0; j < TAPS; ++j)
            DataCopy(buf[j * 1024], gm(src + (first + j) % RING * WIDTH + col), 1024);
        fence<HardEvent::MTE2_S>();
        for (U j = 0; j < TAPS; ++j)
            for (U c = 0; c < 1024; ++c)
                buf.SetValue(16384 + c * TAPS + j, buf.GetValue(j * 1024 + c));
        fence<HardEvent::S_MTE3>();
        auto out = gm(dst + col * TAPS);
        DataCopy(out, buf[16384], 1024 * TAPS);
        PipeBarrier<PIPE_ALL>();
    }
}

DEV void qsa(Buf buf, Plan p, U b, U length, U row, U delta, GM_ADDR error, Ptr values) {
    U main = slot(p, b), raw = slot(p + 4, b);
    if (main >= p[3] || main + delta >= p[3] || raw < p[23] || raw >= p[7]) {
        invalid(error, 2);
        return;
    }
    main += delta;
    L kv = L(main / U(p[18])) * p[19] + (main % U(p[18])) * 256;
    Ptr current = values + (b * 4 + row) * 512;
    copy(buf, current, (Ptr)p[16] + kv, 256);
    copy(buf, current + 256, (Ptr)p[17] + kv, 256);

    U page = raw / U(p[23]), at = length % U(p[23]);
    // A raw row with three int64 positions is 280 bytes. DataCopyPad
    // preserves both unaligned GM addresses and the following row.
    DataCopy(buf, gm((Ptr)p[13] + (b * 8 + length % 8) * 128), 128);
    fence<HardEvent::MTE2_MTE3>();
    auto dst = gm((Ptr)p[20] + page * p[21] + at * p[22]);
    DataCopyPad(dst, buf, DataCopyExtParams{1, 256, 0, 0, 0});
    if (p[24]) {
        auto pos = buf[256].ReinterpretCast<int64_t>();
        for (U j = 0; j < 3; ++j) pos.SetValue(j, length);
        fence<HardEvent::S_MTE3>();
        auto out = gm((__gm__ int64_t*)p[24] + page * p[25] + at * p[26]);
        DataCopyPad(out, pos, DataCopyExtParams{1, 24, 0, 0, 0});
    }
    fence<HardEvent::MTE3_MTE2>();
    if (length % 4 != 3) return;
    U group = length / 4, span = p[30];
    U target;
    if (delta) {
        U column = group / span;
        if (column >= p[34]) { invalid(error, 3); return; }
        U physical = ((__gm__ U*)p[31])[b * p[32] + column * p[33]];
        if (physical >= p[11] / span) { invalid(error, 4); return; }
        target = physical * span + group % span;
    } else {
        target = slot(p + 8, b);
    }
    if (target >= p[11]) { invalid(error, 5); return; }
    copy(buf, (Ptr)p[14] + b * p[15] + group * 128,
         (Ptr)p[27] + target / span * p[28] + target % span * p[29], 128);
}
}

extern "C" __global__ __aicore__ void qwen4_commit(
    GM_ADDR descriptors, GM_ADDR error, uint32_t batch, uint32_t row, uint32_t delta,
    uint32_t len0, uint32_t len1, uint32_t req0, uint32_t req1,
    GM_ADDR deviceRow, GM_ADDR emitted, GM_ADDR sampled, GM_ADDR staging,
    uint32_t count, uint32_t stage, uint32_t alternate, uint32_t defer) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    U core = GetBlockIdx();
    Plan plan = (Plan)descriptors;
    dcci((__gm__ U*)descriptors, cache_line_t::ENTIRE_DATA_CACHE, dcci_dst_t::CACHELINE_OUT);
    Buf buf(TPosition::VECCALC, 0, 4 * HEAD);
    Ptr saved = (Ptr)staging;
    if (stage) {
        // A device-side count lets the backup follow the completed verification
        // without another host round trip. B2 always consumes a common prefix.
        if (deviceRow) {
            auto accepted = (__gm__ U*)deviceRow;
            count = 1 + accepted[0];
            if (count < 1 || count > 4 || (batch == 2 && count != 1 + accepted[1])) {
                invalid(error, 10);
                return;
            }
        }
        stageRows(buf, plan, batch, count, delta, (Ptr)emitted, saved, error);
        return;
    }
    if (deviceRow) row = *(__gm__ U*)deviceRow;
    if (row >= 4 || (saved && row >= count)) { invalid(error, 1); return; }
    if (saved) emitted = staging;
    for (U b = 0; b < batch; ++b) {
        U length = b ? len1 : len0, req = b ? req1 : req0;
        // 480 independent 32 KiB BF16 heads per request, 12 per AIV.
        // MTE2 may prefetch the next head while MTE3 writes the last one.
        if (!defer) for (U i = 0; i < 12; ++i) {
            U task = core + i * CORES, h = i % 2, off = (task % 16) * HEAD;
            Plan p = plan + task / 16 * ENTRY;
            U id = slot(p, b);
            if (i >= 2) WaitFlag<HardEvent::MTE3_MTE2>(h);
            if (id > 0 && id < p[3]) {
                Ptr src = (Ptr)p[alternate ? 12 : 9];
                if (saved && batch == 2) src = saved + SAVED_GDN + task / 16 * 8 * STATE;
                DataCopy(buf[h * HEAD], gm(src + (b * 4 + row) * STATE + off), HEAD);
                fence<HardEvent::MTE2_MTE3>(h);
                auto out = gm((Ptr)p[10] + id * p[11] + off);
                DataCopy(out, buf[h * HEAD], HEAD);
            } else invalid(error, 6);
            if (i < 10) SetFlag<HardEvent::MTE3_MTE2>(h);
        }
        PipeBarrier<PIPE_ALL>();
        if (core < 39) {
            Plan p = plan + (core < 30 ? core : 30) * ENTRY;
            U id = slot(p, b);
            if (!id || id >= p[3]) invalid(error, 7);
            else if (core < 30) window<3,4096,7>(buf, p, id, b, length,
                saved ? saved + SAVED_CONV + core * 2 * 7 * 4096 : (Ptr)p[4]);
            else window<9,8192,13>(buf, p, id, b, length, saved ? saved + SAVED_PLE : (Ptr)p[4]);
        }
        if (core < 10) {
            Plan p = plan + (31 + core) * ENTRY;
            qsa(buf, p, b, length, row, delta, error,
                saved ? saved + SAVED_KV + core * 2 * 2048 : (Ptr)p[12]);
        }
        if (core >= 10 && core < 15) {
            Plan p = plan + 41 * ENTRY;
            U layer = core - 10, pos = length % 2048;
            if (req >= p[2]) invalid(error, 8);
            else copy(buf, (Ptr)p[0] + ((layer * batch + b) * 2048 + pos) * 256,
                      (Ptr)p[1] + ((req * 5 + layer) * 2048 + pos) * 256, 256);
        }
        if (core == 39 && sampled) {
            ((__gm__ int64_t*)sampled)[b] = ((__gm__ int32_t*)emitted)[b * 4 + row];
        }
        PipeBarrier<PIPE_ALL>();
    }
    if (core == 39 && sampled)
        dcci((__gm__ int64_t*)sampled, cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
}
