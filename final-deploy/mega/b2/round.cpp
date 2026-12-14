#include "cube.h"
#include "vector.h"
#include "tp.h"
#include "gdn.h"
#include "ple.h"
#include "attention.h"
#include "draft.h"
using namespace b2;

DEV void execute(GM_ADDR ops, uint32_t size, GM_ADDR trace, uint32_t epoch) {
    SetMaskNorm();
    for (U i = 0; i < size; ++i) {
        Op op = (Op)ops + 16 * i;
        // Two immutable 128-byte descriptors share one cache line.
        if (!(i & 1) && i + 2 < size)
            DataCachePreload(gm((__gm__ L*)ops + 16 * (i + 2)), int64_t(0));
        U code = op[0];
        bool cube = code == 1 || code == 24 || code == 25;
        bool check = code == 10 || code == 42;
        if ASCEND_IS_AIC {
            if (cube) {
                // project waits for A internally, after staging immutable B.
                if (code == 1) project(op);
                else {
                    CrossCoreWaitFlag(5);
                    if (code == 24) scores(op);
                    else weighted(op);
                }
                ALL;
                CrossCoreSetFlag<0, PIPE_FIX>(6);
                CrossCoreWaitFlag(6);
                CrossCoreSetFlag<2, PIPE_MTE3>(7);
            }
        }
        if ASCEND_IS_AIV {
            if (trace && GetBlockIdx() == 0) ((LP)trace)[i] = GetSystemCycle();
            if (cube) {
                CrossCoreSetFlag<2, PIPE_MTE3>(5);
                CrossCoreWaitFlag(7);
                continue;
            }
            // The main QKV projection reads the HC output, independently
            // of sorting and merging the preceding index scores. AICs
            // skip both vector commands and see the matching project.
            if (code == 28 && i + 2 < size && op[16] == 29 && op[32] == 1
                    && op[38] == 4608 && !op[39]) {
                CrossCoreSetFlag<2, PIPE_MTE3>(5);
                indexSort(op);
                SyncAll<true>();
                if (trace && GetBlockIdx() == 0) ((LP)trace)[i + 1] = GetSystemCycle();
                indexMerge(op + 16);
                SyncAll<true>();
                if (trace && GetBlockIdx() == 0) ((LP)trace)[i + 2] = GetSystemCycle();
                CrossCoreWaitFlag(7);
                i += 2;
                continue;
            }
            switch (code) {
            case 2: rms(op); break;
            case 3: hcGate(op); break;
            case 4: hcMix(op); break;
            case 5: inject(op); break;
            case 6: route(op); break;
            case 7: compact(op); break;
            case 8: swiglu(op); break;
            case 9: combine(op); break;
            case 10: ready(op, epoch, trace != nullptr); break;
            case 11: reduce(op); break;
            case 12: embed(op); break;
            case 13: cloneHC(op); break;
            case 14: localTop(op); break;
            case 15: rankTop(op); break;
            case 16: verify(op); break;
            case 17: globalTop(op); break;
            case 18: selectPath(op); break;
            case 19: causalConv(op); break;
            case 20: recurrent(op); break;
            case 21: ngram(op); break;
            case 22: pleGate(op); break;
            case 23: pleConv(op); break;
            case 26: indexPrepare(op); break;
            case 27: indexPool(op); break;
            case 28: indexSort(op); break;
            case 29: indexMerge(op); break;
            case 30: mainQKV(op); break;
            case 31: gatherKV(op); break;
            case 32: softmax(op); break;
            case 33: mainGate(op); break;
            case 34: concatFeatures(op); break;
            case 35: draftContext(op); break;
            case 36: draftQKV(op); break;
            case 37: draftWindow(op); break;
            case 38: draftConv(op); break;
            case 39: residual(op); break;
            case 40: proposalRows(op); break;
            case 41: commit(op); break;
            case 42: checkInputs(op); break;
            }
            if (!check) SyncAll<true>();
        }
        if (check) {
            // Preserve the full rendezvous and the common early-exit path
            // at every peer publication and before the first embedding.
            SyncAll<false>();
            IP error = (IP)op[3];
            fresh(error);
            if (error[0]) return;
        }
    }
    if ASCEND_IS_AIV {
        if (trace && GetBlockIdx() == 0) ((LP)trace)[size] = GetSystemCycle();
    }
}

extern "C" __global__ __aicore__ void qwen4_mega_b2(GM_ADDR ops, uint32_t size, GM_ADDR trace, uint32_t epoch) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIV {
        TPipe pipe;
        execute(ops, size, trace, epoch);
    } else {
        execute(ops, size, trace, epoch);
    }
}
