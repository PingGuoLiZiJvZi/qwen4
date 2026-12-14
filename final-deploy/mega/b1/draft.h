#pragma once
#include "vector.h"
namespace b1 {
// DFlash2 K=3 uses eager grouped convolution (four causal query rows).
// Keep the BF16 materializations of the base + delta and each product.
FUNC void grouped_conv(Op op, U id) {
    if (id >= 32) return;
    U r = id / 8, col = id % 8 * 256;
    U side = op[5];
    auto input = f(), base = f(256), coeff = f(512), result = f(1024);
    auto broad = f(2048);
    for (U tap=0;tap<2 && tap<=r;++tap) {
        load(input, (Ptr)op[1]+(r-tap)*H+col,256);
        load(base, (Ptr)op[2]+(side*2+tap)*H+col,256);
        load(coeff, (Ptr)op[3]+r*512+(side*2+tap)*128+col/16,16);
        Brcb(broad,coeff,2,{2,16}); v();
        Brcb(broad[8],coeff,2,{2,16}); v();
        Add(base,base,broad,256); v(); round_bf(base,256);
        Mul(input,input,base,256); v(); round_bf(input,256);
        if (tap) Add(result,result,input,256);
        else DataCopy(result,input,256);
        v();
    }
    store((Ptr)op[4]+id*256,result,256);
}
}
