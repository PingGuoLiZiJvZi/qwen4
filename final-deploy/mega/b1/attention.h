#pragma once
#include "qsa.h"
#include "moe.h"
namespace b1 {
// Shape [4,8,D]. Text positions have identical temporal, height and width
// coordinates. Draft has a full 128-wide Neox rotation, target uses 64.
constexpr U WINDOW = 2048, PITCH = 2176;
FUNC void qkv_prepare(Op op, U id) {
    U length = read_scalar((IP)op[1]), d = op[8];
    bool draft = d == 128;
    U row = id % 4, h = id / 4;
    Ptr source = (Ptr)op[2] + row * (draft ? 1280 : 4608);
    Ptr dst = (Ptr)op[3] + (row * 8 + h) * d;
    Ptr kv = (Ptr)op[4] + row * 2*d;
    auto x = f();
    if (h < 8) {
        load(x, source + h * (draft ? d : 2*d), d);
        rms(x, (Ptr)op[5], d, !draft);
        round_bf(x, d);
        rotary(x, (Ptr)op[7], length+row, draft ? 128 : 64, !draft);
        store(dst, x, d);
    } else if (h == 8) {
        load(x,source+(draft ? 1024 : 4096),2*d);
        rms(x,(Ptr)op[6],d,!draft);
        round_bf(x,d);
        rotary(x,(Ptr)op[7],length+row,draft ? 128 : 64,!draft);
        store(kv,x,2*d);
    } else if (draft) {
        U e = 1 + read_scalar((IP)op[9]);
        if (row >= e) return;
        U pos = length-e+row;
        load(x,(Ptr)op[10]+row*256,256);
        rms(x,(Ptr)op[6],128,false);
        round_bf(x,128);
        rotary(x,(Ptr)op[7],pos,128,false);
        store((Ptr)op[11]+(pos%WINDOW)*256,x,256);
    }
}
DEV U live(U end, U d) {
    if (d == 128) return end < WINDOW ? end : WINDOW;
    return end < WINDOW ? end : WINDOW + end%4;
}
struct MainKV {
    Ptr current, keys, values;
    LocalTensor<I> pages;
    U length, block;
    L stride;

    // Each aligned four-token group stays in one GBSA page. Only the
    // committed prefix comes from vLLM, even when the page has room left.
    DEV void copy(B dst, U pos, U count) {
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
FUNC void gather(Op op, U id) {
    U length=read_scalar((IP)op[1]), d=op[5], r=id%4, lane=id/4;
    U end=length+r+1, n=live(end,d);
    Ptr dst=(Ptr)op[4]+r*PITCH*2*d;
    Ptr kv=(Ptr)op[2];
    auto b=bf(0);
    if (d==256) {
        auto indices=f(32768).ReinterpretCast<I>();
        // 128 KiB staging, 2 KiB indices, <=32 KiB for 1M/128 live pages.
        MainKV src{kv, (Ptr)op[6], (Ptr)op[7], f(33280).ReinterpretCast<I>(),
                   length, U(op[10]), op[11]};
        U groups=n/4, first=lane*52;
        if (first<groups) {
            U count=groups-first<52 ? groups-first : 52;
            DataCopyPad(indices,gm((IP)op[3]+r*512+first),
                        DataCopyExtParams{1,4*count,0,0,0},DataCopyPadExtParams<I>{false,0,0,0});
        }
        if (length && (first<groups || (!lane && n%4))) {
            U pages=(length+src.block-1)/src.block;
            DataCopyPad(src.pages,gm((IP)op[8]),DataCopyExtParams{1,4*pages,0,0,0},
                        DataCopyPadExtParams<I>{false,0,0,0});
        }
        fence<HardEvent::MTE2_S>();
        // Ten AIVs per query, each owns a contiguous group range. Split
        // into batches of 30 groups so the full staging area fits in UB.
        for (U j=first;j<(lane+1)*52 && j<groups;j+=30) {
            U stop=j+30;
            if (stop>(lane+1)*52) stop=(lane+1)*52;
            if (stop>groups) stop=groups;
            for (U g=j; g<stop; ++g)
                src.copy(b[(g-j)*2048],indices.GetValue(g-first)*4,4);
            fence<HardEvent::MTE2_MTE3>();
            auto out=gm(dst+j*2048);
            DataCopy(out,b,(stop-j)*2048);
            fence<HardEvent::MTE3_MTE2>();
        }
        if (!lane && n%4) {
            src.copy(b,end-end%4,n%4);
            fence<HardEvent::MTE2_MTE3>();
            auto out=gm(dst+groups*2048);
            DataCopy(out,b,n%4*512);
            wait();
        }
    } else {
        U low=lane*208, high=low+208;
        if (high>n) high=n;
        while (low<high) {
            U pos=end-n+low;
            U count=high-low;
            Ptr src;
            if (pos<length) {
                if (pos+count>length) count=length-pos;
                if (pos%WINDOW+count>WINDOW) count=WINDOW-pos%WINDOW;
                src=kv+pos%WINDOW*256;
            } else src=(Ptr)op[3]+(pos-length)*256;
            DataCopy(b,gm(src),count*256);
            fence<HardEvent::MTE2_MTE3>();
            auto out=gm(dst+low*256);
            DataCopy(out,b,count*256);
            fence<HardEvent::MTE3_MTE2>();
            low+=count;
        }
    }
    // Masked rows must be finite in PV. Avoid reading a rejected suffix.
    U padding=(PITCH-n+9)/10, lo=n+lane*padding;
    if (lo<PITCH) {
        U stop=lo+padding; if (stop>PITCH) stop=PITCH;
        wait();
        Duplicate(b.ReinterpretCast<uint16_t>(),uint16_t(0),128*2*d);
        fence<HardEvent::V_MTE3>();
        while (lo<stop) {
            U count=stop-lo<112 ? stop-lo : 112;
            auto out=gm(dst+lo*2*d);
            DataCopy(out,b,count*2*d);
            lo+=count;
        }
    }
}
DEV void load_strided(B dst, Ptr src, U rows, U cols, U stride) {
    Nd2NzParams a{};
    a.ndNum=1; a.nValue=rows; a.dValue=cols; a.srcDValue=stride;
    a.dstNzC0Stride=rows; a.dstNzNStride=a.dstNzMatrixStride=1;
    DataCopy(dst,gm(src),a);
}
FUNC void qk(Op op) {
    U d=op[4];
    B a(TPosition::A1,0,4096), b(TPosition::B1,8192,32768);
    B a0(TPosition::A2,0,4096), b0(TPosition::B2,0,32768);
    F c(TPosition::CO1,0,2048);
    LoadData2DParams ap{},bp{};
    ap.srcStride=bp.srcStride=1; ap.repeatTimes=d/16; bp.repeatTimes=d/2;
    for (U tile=GetBlockIdx();tile<4*17;tile+=AIC) {
        U row=tile/17;
        load_a(a,(Ptr)op[1]+row*8*d,8,d);
        load_strided(b,(Ptr)op[2]+tile*128*2*d,128,d,2*d);
        fence<HardEvent::MTE2_MTE1>();
        LoadData(a0,a,ap);
        LoadData(b0,b,bp);
        fence<HardEvent::MTE1_M>();
        MmadParams m;
        m.m=8; m.k=d; m.n=128; m.cmatrixInitVal=true;
        Mmad(c,a0,b0,m);
        fence<HardEvent::M_FIX>();
        auto dst=gm((FP)op[3]+row*8*PITCH+tile%17*128);
        FixpipeParamsV220 fix(128,8,16,PITCH,false);
        Fixpipe<float,float,CFG_ROW_MAJOR>(dst,c,fix);
        wait();
    }
}
FUNC void softmax(Op op, U id) {
    if (id>=32) return;
    U length=read_scalar((IP)op[1]), d=op[4];
    U valid=live(length+id/8+1,d);
    auto x=f();
    DataCopy(x,gm((FP)op[2]+id*PITCH),PITCH);
    fence<HardEvent::MTE2_V>();
    Muls(x,x,d==128 ? 0.08838834764831845f : 0.0625f,PITCH); v();
    mask_end(x,valid,PITCH);
    ReduceMax(f(48000),x,f(40960),PITCH,false);
    Adds(x,x,-scalar(f(48000)),PITCH); v();
    Exp(x,x,PITCH); v();
    Muls(x,x,1.f/sum(x,PITCH),PITCH); v();
    store((Ptr)op[3]+id*PITCH,x,PITCH);
}
FUNC void pv(Op op) {
    U d=op[4], nt=d/64;
    U task=GetBlockIdx();
    if (task>=4*nt) return;
    U row=task/nt, col=task%nt*64;
    B a(TPosition::A1,0,16*PITCH), b(TPosition::B1,16*PITCH*2,64*PITCH);
    B a0(TPosition::A2,0,2048), b0(TPosition::B2,0,8192);
    F c(TPosition::CO1,0,1024);
    load_a(a,(Ptr)op[1]+row*8*PITCH,8,PITCH);
    load_strided(b,(Ptr)op[2]+row*PITCH*2*d+d+col,PITCH,64,2*d);
    fence<HardEvent::MTE2_MTE1>();
    LoadData2DParams ap{},bp{};
    ap.srcStride=1; ap.repeatTimes=8;
    bp.srcStride=PITCH/16; bp.repeatTimes=4; bp.ifTranspose=true;
    for (U k=0;k<PITCH;k+=128) {
        LoadData(a0,a[k*16],ap);
        for (U j=0;j<8;++j) LoadData(b0[j*1024],b[k*16+j*256],bp);
        fence<HardEvent::MTE1_M>();
        MmadParams m;
        m.m=8; m.k=128; m.n=64; m.cmatrixInitVal=k==0;
        Mmad(c,a0,b0,m);
        PipeBarrier<PIPE_M>();
        fence<HardEvent::M_MTE1>();
    }
    fence<HardEvent::M_FIX>();
    auto dst=gm((Ptr)op[3]+row*8*d+col);
    FixpipeParamsV220 fix(64,8,16,d,false);
    fix.quantPre=QuantMode_t::F322BF16;
    Fixpipe<BF,float,CFG_ROW_MAJOR>(dst,c,fix);
}
FUNC void output_gate(Op op, U id) {
    if (id>=32) return;
    auto x=f(), g=f(256);
    load(x,(Ptr)op[1]+id*256,256);
    load(g,(Ptr)op[2]+id/8*4608+id%8*512+256,256);
    sigmoid(g,g,256); round_bf(g,256);
    Mul(x,x,g,256); v();
    store((Ptr)op[1]+id*256,x,256);
}
}
