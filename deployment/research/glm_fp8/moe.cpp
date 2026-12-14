#include "kernel_operator.h"
#include "cube.h"

namespace moe {
using namespace AscendC;
using BF = bfloat16_t;
using U = uint32_t;
using Args = __gm__ const uint64_t*;
enum Field { X, PROB, GU, GS, DOWN, DS, TABLE, SPLITS, ACT, PARTIAL, OUT, GU16, DOWN16, IDS, SLOTS };
enum Mode { LOOKUP, BITS, CUBE, EXPAND, EXPAND_BITS, CHECK_TABLE, CHECK_BITS };
constexpr U TILE = 8192, CORES = 40;
#define DEV __aicore__ inline
#define FN static __aicore__ __attribute__((noinline))
#define VEC PipeBarrier<PIPE_V>()
#define ALL PipeBarrier<PIPE_ALL>()

template<class T> DEV LocalTensor<T> ub(U kib) {
    return LocalTensor<T>(TPosition::VECCALC, kib * 1024, (192 - kib) * 1024 / sizeof(T));
}
template<class T> DEV GlobalTensor<T> gm(uint64_t addr) {
    GlobalTensor<T> t;
    t.SetGlobalBuffer((__gm__ T*)addr);
    return t;
}

// The host rejects both NaN encodings before packing. No FP8 conversion in GM.
template<bool bitwise, bool toBF=false>
DEV void decode(U slot, float scale) {
    auto h = ub<half>(16);
    auto w = ub<float>(64);
    if constexpr (bitwise) {
        // Two unchanged FP8 bytes per int16 lane, low byte first.
        auto pair = ub<int16_t>(slot * 8);
        auto lo = ub<int16_t>(32), hi = ub<int16_t>(40);
        ShiftLeft(ub<uint16_t>(32), ub<uint16_t>(slot * 8), uint16_t(8), TILE/2);
        ShiftRight(hi, pair, int16_t(1), TILE/2); VEC;
        ShiftRight(lo, lo, int16_t(1), TILE/2); VEC;
        auto u = ub<uint16_t>(32);
        And(u, u, ub<uint16_t>(138), 128, 64, {1,1,1,8,8,0}); VEC;
        Cast(w, ub<half>(32), RoundMode::CAST_NONE, TILE); VEC;
        Muls(w, w, scale * 256.f, TILE);
        if constexpr (toBF) {
            VEC;
            Cast(ub<BF>(16), w, RoundMode::CAST_RINT, TILE);
        }
    } else {
        auto idx = ub<uint32_t>(32);
        auto lut = ub<float>(137);
        Muls(lut, ub<float>(136), scale, 256);
        Cast(h, ub<uint8_t>(slot * 8), RoundMode::CAST_NONE, TILE); VEC;
        Muls(h, h, half(toBF ? 2 : 4), TILE);
        if constexpr (toBF) Cast(ub<BF>(138), lut, RoundMode::CAST_RINT, 256);
        VEC;
        Cast(ub<int32_t>(32), h, RoundMode::CAST_RINT, TILE); VEC;
        if constexpr (toBF) Gather(ub<BF>(64), ub<BF>(138), idx, 0, TILE);
        else Gather(w, lut, idx, 0, TILE);
    }
    VEC;
}

template<bool bitwise>
DEV void init(Args p) {
    if constexpr (bitwise) Duplicate(ub<uint16_t>(138), uint16_t(0xbf80), 128);
    else DataCopy(ub<float>(136), gm<float>(p[TABLE]), 256);
}

// The LUT reads [expert, N/64, K/128, 64,128]. The bit path reads
// [slot, N/64, K/128, 64,64,2] and indexes experts on the device.
// Each core owns whole output panels. The four K splits of gate/up are merged before SwiGLU.
template<bool bitwise, bool down>
FN void project(Args p) {
    constexpr U STEPS = down ? 4 : 8;
    auto raw = gm<uint8_t>(p[down ? DOWN : GU]);
    auto y = gm<float>(p[down ? PARTIAL : SPLITS]);
    auto scales = ub<float>(144), acc = ub<float>(96), x = ub<float>(112);
    auto w = ub<float>(64), result = ub<float>(139);
    init<bitwise>(p);
    auto ids = ub<uint32_t>(160), slots = ub<uint32_t>(161);
    auto source = gm<float>(p[down ? DS : GS]);
    constexpr U PANELS = down ? 256 : 512;
    if constexpr (bitwise) {
        DataCopy(ids, gm<U>(p[IDS]), 8);
        DataCopy(slots, gm<U>(p[SLOTS]), 288); ALL;
        for (U r = 0; r < 8; ++r) {
            U expert = slots.GetValue(ids.GetValue(r));
            DataCopy(scales[r * (PANELS/2)], source[expert * (PANELS/2)], PANELS/2);
        }
    } else DataCopy(scales, source, 512 * STEPS);
    if constexpr (down) DataCopy(x, gm<float>(p[ACT]), 4096);
    else DataCopy(ub<BF>(128), gm<BF>(p[X]), 4096);
    ALL;
    if constexpr (!down) Cast(x, ub<BF>(128), RoundMode::CAST_NONE, 4096);
    for (U t = GetBlockIdx(); t < 512; t += CORES) {
        U offset = down ? t * 4 : (t % 128) * 32 + (t / 128) * 8;
        U base = offset;
        if constexpr (bitwise) {
            U expert = slots.GetValue(ids.GetValue(offset / PANELS));
            base = expert * PANELS + offset % PANELS;
            constexpr U KT = down ? 4 : 32;
            offset = offset / (2 * KT) * KT + offset % KT;
        }
        U xi = down ? (t / 64) * 512 : (t / 128) * 1024;
        Duplicate(acc, 0.f, 4096);
        for (U j = 0; j < 2; ++j) {
            DataCopy(ub<uint8_t>(j * 8), raw[(base + j) * TILE], TILE);
            SetFlag<HardEvent::MTE2_V>(j);
        }
        for (U k = 0; k < STEPS; ++k) {
            U slot = k & 1;
            float scale = scales.GetValue(offset + k);
            WaitFlag<HardEvent::MTE2_V>(slot);
            decode<bitwise>(slot, scale);
            if (k + 2 < STEPS) {
                SetFlag<HardEvent::V_MTE2>(slot);
                WaitFlag<HardEvent::V_MTE2>(slot);
                DataCopy(ub<uint8_t>(slot * 8), raw[(base + k + 2) * TILE], TILE);
                SetFlag<HardEvent::MTE2_V>(slot);
            }
            constexpr U STRIDE = bitwise ? 8 : 16;
            MulAddDst(acc, w, x[xi + k * 128], 64, 64, {1,1,1,8,STRIDE,0}); VEC;
            MulAddDst(acc, w[bitwise ? 4096 : 64], x[xi + k * 128 + 64], 64, 64,
                      {1,1,1,8,STRIDE,0}); VEC;
        }
        WholeReduceSum(result, acc, 64, 64, 1, 1, 8); ALL;
        DataCopy(y[t * 64], result, 64); ALL;
    }
}

// Decoder test writes FP32. The unfused comparison expands NZ weights to GM.
template<bool bitwise, bool toBF>
FN void expand(Args p, bool down, U count) {
    auto raw = gm<uint8_t>(p[down ? DOWN : GU]);
    auto scales = ub<float>(144);
    init<bitwise>(p);
    DataCopy(scales, gm<float>(p[down ? DS : GS]), count); ALL;
    for (U t = GetBlockIdx(); t < count; t += CORES) {
        DataCopy(ub<uint8_t>(0), raw[t * TILE], TILE); ALL;
        decode<bitwise,toBF>(0, scales.GetValue(t)); ALL;
        if constexpr (toBF) {
            auto y = gm<BF>(p[down ? DOWN16 : GU16]);
            DataCopy(y[t * TILE], ub<BF>(bitwise ? 16 : 64), TILE);
        } else {
            DataCopy(gm<float>(p[OUT])[t * TILE], ub<float>(64), TILE);
        }
        ALL;
    }
}

FN void activate(Args p, bool cube) {
    U i = GetBlockIdx();
    if (i >= 32) return;
    U start = (i / 4) * 1024 + (i % 4) * 128;
    auto gate = ub<float>(0), up = ub<float>(2);
    auto act = ub<float>(4);
    for (U j = 0; j < (cube ? 1 : 4); ++j) {
        auto src = gm<float>(p[SPLITS])[start + 8192 * j];
        DataCopy(gate[j * 128], src, 128);
        DataCopy(up[j * 128], src[512], 128);
    }
    ALL;
    if (!cube) {
        for (U j = 1; j < 4; ++j) {
            Add(gate, gate, gate[j * 128], 128);
            Add(up, up, up[j * 128], 128); VEC;
        }
    }
    Mins(gate, gate, 10.f, 128);
    Mins(up, up, 10.f, 128); VEC;
    Maxs(up, up, -10.f, 128);
    Silu(act, gate, 128); VEC;
    Mul(act, act, up, 128); VEC;
    if (cube) {
        Cast(ub<BF>(6), act, RoundMode::CAST_RINT, 128); ALL;
        DataCopy(gm<BF>(p[ACT])[i * 128], ub<BF>(6), 128);
    } else {
        ALL;
        DataCopy(gm<float>(p[ACT])[i * 128], act, 128);
    }
    ALL;
}

FN void combine(Args p) {
    U i = GetBlockIdx();
    if (i >= 32) return;
    auto prob = ub<float>(4), buf = ub<float>(0);
    DataCopy(prob, gm<float>(p[PROB]), 8);
    DataCopy(buf, gm<float>(p[PARTIAL])[i * 128], DataCopyParams{8,16,496,0}); ALL;
    for (U j = 0; j < 8; ++j)
        Muls(buf[j * 128], buf[j * 128], prob.GetValue(j), 128);
    VEC;
    for (U j = 1; j < 8; ++j) { Add(buf, buf, buf[j * 128], 128); VEC; }
    ALL;
    DataCopy(gm<float>(p[OUT])[i * 128], buf, 128); ALL;
}

DEV void run(Args p, U mode) {
    SetMaskNorm();
    if (mode >= CHECK_TABLE) {
        if ASCEND_IS_AIV {
            if (mode == CHECK_BITS) expand<true,false>(p, false, U(p[DS]));
            else expand<false,false>(p, false, U(p[DS]));
        }
        return;
    }
    bool cube = mode >= CUBE;
    if (mode == EXPAND_BITS) {
        if ASCEND_IS_AIV {
            expand<true,true>(p, false, 4096);
            expand<true,true>(p, true, 2048);
        }
        SyncAll<false>();
    }
    if (mode == EXPAND) {
        if ASCEND_IS_AIV {
            expand<false,true>(p, false, 4096);
            expand<false,true>(p, true, 2048);
        }
        SyncAll<false>();
    }
    if ASCEND_IS_AIC {
        if (cube) bf::project<4096,1024>((GM_ADDR)p[X], (GM_ADDR)p[GU16], (GM_ADDR)p[SPLITS]);
    }
    if ASCEND_IS_AIV {
        if (mode == LOOKUP) project<false,false>(p);
        if (mode == BITS) project<true,false>(p);
    }
    SyncAll<false>();
    if ASCEND_IS_AIV { activate(p, cube); }
    SyncAll<false>();
    if ASCEND_IS_AIC {
        if (cube) bf::project<512,4096>((GM_ADDR)p[ACT], (GM_ADDR)p[DOWN16], (GM_ADDR)p[PARTIAL]);
    }
    if ASCEND_IS_AIV {
        if (mode == LOOKUP) project<false,true>(p);
        if (mode == BITS) project<true,true>(p);
    }
    SyncAll<false>();
    if ASCEND_IS_AIV { combine(p); }
}
}

extern "C" __global__ __aicore__ void glm_moe(GM_ADDR args, uint32_t mode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIV {
        AscendC::TPipe pipe;
        moe::run((moe::Args)args, mode);
    } else {
        moe::run((moe::Args)args, mode);
    }
}
