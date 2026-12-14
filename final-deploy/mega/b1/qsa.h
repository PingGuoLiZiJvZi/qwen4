#pragma once
#include "cube.h"
#include "gdn.h"

namespace b1 {
constexpr U GROUP_TILE = 4096, TOP = 512;
DEV void rotary(F x, Ptr table, U pos, U width, bool staged) {
    auto cs = f(2048), y = f(2304);
    U n = width / 2;
    load(cs, table + pos * width, width);
    Mul(y, x, cs, n);
    Mul(y[n], x[n], cs, n);
    Mul(y[width], x, cs[n], n);
    Mul(y[width+n], x[n], cs[n], n);
    v();
    if (staged) round_bf(y, 2*width);
    Sub(x, y, y[width+n], n);
    Add(x[n], y[n], y[width], n);
    v();
}
// The four raw keys always close exactly one group. Compress using its
// first position. One extra compressed row stays invisible on rollback.
FUNC void index_prepare(Op op, U id) {
    U length = read_scalar((IP)op[1]);
    auto x = f();
    Ptr raw = (Ptr)op[3], input = (Ptr)op[2], table = (Ptr)op[8];
    if (id < 16) {
        load(x, input + id / 4 * 640 + id % 4 * 128, 128);
        rms(x, (Ptr)op[6], 128, true);
        round_bf(x, 128);
        rotary(x, table, length + id/4, 64, true);
        store((Ptr)op[5] + id*128, x, 128);
    } else if (id < 20) {
        auto t = bf();
        DataCopy(t, gm(input + (id-16)*640 + 512), 128);
        fence<HardEvent::MTE2_MTE3>();
        auto dst = gm(raw + (length+id-16)%8 * 128);
        DataCopy(dst, t, 128);
    } else if (id == 20) {
        U start = length - length % 4;
        for (U j = 0; j < 4; ++j) {
            Ptr source = j < length%4 ? raw + (start+j)%8*128 : input + (start+j-length)*640 + 512;
            load(x[j*128], source, 128);
            if (j) { Add(x, x, x[j*128], 128); v(); }
        }
        Muls(x, x, 0.25f, 128); v();
        round_bf(x, 128);
        rms(x, (Ptr)op[7], 128, true);
        round_bf(x, 128);
        rotary(x, table, start, 64, true);
        store((Ptr)op[4] + L(length/4) * 128, x, 128);
    }
}

// All sixteen queries share each read of the compressed K bank. Score
// layout [tile,16,128] avoids large Fixpipe destination strides at 896K.
DEV void scan_load(B dst, Ptr base, U tile, U count) {
    Nd2NzParams p{};
    p.ndNum = 1;
    p.nValue = count - tile*128 < 128 ? count - tile*128 : 128;
    p.dValue = p.srcDValue = p.dstNzC0Stride = 128;
    p.dstNzNStride = p.dstNzMatrixStride = 1;
    DataCopy(dst, gm(base + L(tile)*16384), p);
}
// 20 AICs × 16 tiles × 128 keys = 10 complete Top512 blocks.
// Each block has four rows, i.e. one job per AIV in a full wave.
constexpr U WAVE_TILES = 16, WAVE_KEYS = 40960;
FUNC void index_scan(Op op, bool pipeline) {
    U count = read_scalar((IP)op[1])/4 + 1;
    U tiles = (count+127)/128;
    U waves = pipeline ? (count-1)/WAVE_KEYS : 0;
    U core = GetBlockIdx();
    if (core >= tiles) return;
    LocalTensor<BF> a(TPosition::A1, 0, 2048);
    LocalTensor<BF> b(TPosition::B1, 4096, 4*16384);
    LocalTensor<BF> a0(TPosition::A2, 0, 2048);
    LocalTensor<BF> b0(TPosition::B2, 0, 32768);
    LocalTensor<float> c(TPosition::CO1, 0, 2048);
    load_a(a, (Ptr)op[2], 16, 128);
    SetFlag<HardEvent::MTE2_MTE1>(5); WaitFlag<HardEvent::MTE2_MTE1>(5);
    LoadData2DParams ap{}, bp{};
    ap.repeatTimes = 8; ap.srcStride = 1;
    bp.repeatTimes = 64; bp.srcStride = 1;
    LoadData(a0, a, ap);
    for (U j=0; j<4 && core+j*AIC<tiles; ++j) {
        scan_load(b[j*16384], (Ptr)op[3], core+j*AIC, count);
        SetFlag<HardEvent::MTE2_MTE1>(j);
    }
    SetFlag<HardEvent::FIX_M>(0);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);
    for (U j=0, tile=core; tile<tiles; ++j,tile+=AIC) {
        U slot = j%4, h = j%2;
        WaitFlag<HardEvent::MTE2_MTE1>(slot);
        WaitFlag<HardEvent::M_MTE1>(h);
        LoadData(b0[h*16384], b[slot*16384], bp);
        SetFlag<HardEvent::MTE1_M>(h);
        if (tile+4*AIC<tiles) {
            SetFlag<HardEvent::MTE1_MTE2>(slot); WaitFlag<HardEvent::MTE1_MTE2>(slot);
            scan_load(b[slot*16384], (Ptr)op[3], tile+4*AIC, count);
            SetFlag<HardEvent::MTE2_MTE1>(slot);
        }
        WaitFlag<HardEvent::MTE1_M>(h);
        WaitFlag<HardEvent::FIX_M>(0);
        MmadParams mm;
        mm.m=16; mm.n=128; mm.k=128; mm.cmatrixInitVal=true;
        Mmad(c,a0,b0[h*16384],mm);
        SetFlag<HardEvent::M_MTE1>(h);
        SetFlag<HardEvent::M_FIX>(0); WaitFlag<HardEvent::M_FIX>(0);
        auto dst=gm((FP)op[4]+tile*2048);
        FixpipeParamsV220 fix(128,16,16,128,false);
        Fixpipe<float,float,CFG_ROW_MAJOR>(dst,c,fix);
        // Flags 8..13 are distinct. No wave reuses a previous one's scores.
        if (j % WAVE_TILES == WAVE_TILES - 1 && j/WAVE_TILES < waves)
            CrossCoreSetFlag<2, PIPE_FIX>(8 + j/WAVE_TILES);
        SetFlag<HardEvent::FIX_M>(0);
    }
    WaitFlag<HardEvent::FIX_M>(0);
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
}

DEV void merge4(F dst, F src, uint16_t width, U repeats, U lists) {
    uint16_t lens[4]={width,width,width,width};
    MrgSort4Info info(lens,false,(1<<lists)-1,repeats);
    info.repeatTimes=repeats;
    MrgSort(dst, MrgSortSrcList<float>(src,src[width*2],src[width*4],src[width*6]),info);
    v();
}
DEV F sort_pairs(F x, LocalTensor<U> ids, U width) {
    auto a=f(20480), b=f(28672);
    Sort32(a,x,ids,width/32); v();
    bool in_a = true;
    for (U n=32; n<width; n*=4) {
        U lists=width/n;
        merge4(in_a?b:a,in_a?a:b,n,lists==2?1:lists/4,lists==2?2:4);
        in_a=!in_a;
    }
    return in_a?a:b;
}
DEV void mask_end(F x, U valid, U n) {
    U aligned = (valid + 7)/8*8;
    if (aligned<n) { Duplicate(x[aligned],-3.4e38f,n-aligned); v(); }
    if (valid<aligned) {
        fence<HardEvent::V_S>();
        for (U j=valid; j<aligned; ++j) x.SetValue(j,-3.4e38f);
        fence<HardEvent::S_V>();
    }
}
// A tile produces 512 pairs. Retaining only the best 512 from each
// intermediate merge preserves all possible global winners.
FUNC void index_top(Op op, U id, bool pipeline=false, __gm__ L* trace=nullptr) {
    U length=read_scalar((IP)op[1]);
    U blocks=(length/4+GROUP_TILE)/GROUP_TILE;
    auto x=f();
    auto ids=f(16384).ReinterpretCast<U>();
    FP bank=(FP)op[4], other=(FP)op[5];
    U waves = pipeline ? (length/4)/WAVE_KEYS : 0;
    for (U wave=0; wave<=waves; ++wave) {
        if (wave < waves) {
            CrossCoreWaitFlag(8+wave);
            SyncAll<true>();
        } else if (pipeline) {
            CrossCoreWaitFlag(7);
            if (trace && !id) *trace = GetSystemCycle();
            CrossCoreSetFlag<2, PIPE_MTE3>(5);
        }
        U end = wave < waves ? (wave+1)*AIV : 4*blocks;
        for (U job=id+wave*AIV; job<end; job+=AIV) {
            U r=job%4, block=job/4, first=block*GROUP_TILE;
            U g=(length+r+1)/4;
            U active=g>first?g-first:0;
            if (active>GROUP_TILE) active=GROUP_TILE;
            U width=512;
            while (width<active) width*=2;
            // Last block of a shorter row can be completely masked.
            U tiles=(active+127)/128;
            if (tiles) {
                for (U head=0;head<4;++head) {
                    auto src=gm((FP)op[2]+first*16+(r*4+head)*128);
                    DataCopy(x[head*4096],src,DataCopyParams{uint16_t(tiles),16,240,0});
                }
            }
            DataCopy(ids,gm((__gm__ U*)op[3]+first),width);
            fence<HardEvent::MTE2_V>();
            if (tiles) {
                Maxs(x,x,0.f,16384); v();
                for (U j=1;j<4;++j) { Add(x,x,x[j*4096],width); v(); }
            }
            mask_end(x,active,width);
            auto top=sort_pairs(x,ids,width);
            auto dst=gm(bank+(r*64+block)*1024);
            fence<HardEvent::V_MTE3>();
            DataCopy(dst,top,1024);
            wait();
        }
    }
    SyncAll<true>();
    while (blocks>1) {
        U count=(blocks+3)/4;
        for (U job=id; job<4*count; job+=AIV) {
            U r=job%4, first=job/4*4, n=blocks-first;
            if (n>4) n=4;
            DataCopy(x,gm(bank+(r*64+first)*1024),n*1024);
            wait();
            if (n>1) merge4(x[8192],x,512,1,n);
            auto dest=gm(other+(r*64+job/4)*1024);
            wait();
            DataCopy(dest,n>1?x[8192]:x,1024);
            wait();
        }
        SyncAll<true>();
        FP tmp=bank; bank=other; other=tmp;
        blocks=count;
    }
    if (id<4) {
        DataCopy(x[2048],gm(bank+id*64*1024),1024);
        fence<HardEvent::MTE2_V>();
        Extract(x,ids,x[2048],16); v();
        // Match the ascending logical order used by GBSA.
        Cast(x,ids.ReinterpretCast<I>(),RoundMode::CAST_NONE,512); v();
        Muls(x,x,-1.f,512); v();
        auto sorted=sort_pairs(x,ids,512);
        Extract(x,ids,sorted,16); v();
        auto dst=gm((__gm__ U*)op[6]+id*512);
        fence<HardEvent::V_MTE3>();
        DataCopy(dst,ids,512);
    }
}
}
