#include "cube.h"
#include "draft.h"
#include "attention.h"
#include "qsa.h"
#include "ple.h"
#include "gdn.h"
#include "sample.h"
#include "tp.h"
#include "moe.h"
using namespace b1;
DEV void execute(GM_ADDR ops, U size, GM_ADDR trace) {
    SetMaskNorm();
    // The peer mailbox records sticky errors so graph callers do not have to
    // copy lengths to the host between steps. Check both rounds' RoPE slack.
    Op first = (Op)ops;
    if (first[0] == 11 && first[6]) {
        IP ids = (IP)first[1];
        flush(ids);
        bool valid = read_scalar((IP)first[6]) <= first[7] - 8
                     && read_scalar((IP)first[8]) <= 3;
        for (U j = 0; j < 4; ++j) valid = valid && U(ids[j]) < 248320;
        if (!valid) {
            if ASCEND_IS_AIV {
                if (GetBlockIdx() == 0) write_one((IP)first[9] + 2, 1);
            }
            return;
        }
    }
    if ASCEND_IS_AIV {
        if (trace && GetBlockIdx() == 0)
            ((__gm__ L*)trace)[size] = GetSystemCycle();
    }
    for (U i = 0; i < size; ++i) {
        Op op = (Op)ops + 16 * i;
        // Two adjacent 128-byte immutable descriptors fill one cache line.
        // Keep the next line resident while the current command runs.
        if (!(i & 1) && i + 2 < size)
            DataCachePreload(gm((__gm__ L*)ops + 16 * (i + 2)), int64_t(0));
        U code = op[0];
        // On long sequences, overlap the local top lists with the next
        // 40960 scores. Keep the original reduction tree and QKV overlap.
        bool waves = code == 25 && i+2 < size && op[16] == 26 && op[32] == 1
                     && read_scalar((IP)op[1]) >= 4*WAVE_KEYS;
        if ASCEND_IS_AIV {
            if (waves) {
                CrossCoreSetFlag<2, PIPE_MTE3>(5);
                index_top(op+16, GetBlockIdx(), true, trace ? ((__gm__ L*)trace)+i : nullptr);
                SyncAll<true>();
                if (trace && GetBlockIdx() == 0)
                    ((__gm__ L*)trace)[i+1] = GetSystemCycle();
                CrossCoreWaitFlag(7);
                if (trace && GetBlockIdx() == 0)
                    ((__gm__ L*)trace)[i+2] = GetSystemCycle();
                i += 2;
                continue;
            }
        }
        // Top-512 uses only the scan scores, not the independent main QKV.
        // Preserve the two timestamps: T6 owns the overlap, T7 the exposed tail.
        if (code == 26 && i+1 < size && op[16] == 1) {
            if ASCEND_IS_AIV {
                CrossCoreSetFlag<2, PIPE_MTE3>(5);
                index_top(op, GetBlockIdx());
                SyncAll<true>();
                if (trace && GetBlockIdx() == 0)
                    ((__gm__ L*)trace)[i] = GetSystemCycle();
                CrossCoreWaitFlag(7);
                if (trace && GetBlockIdx() == 0)
                    ((__gm__ L*)trace)[i+1] = GetSystemCycle();
                ++i;
                continue;
            }
            ++i;
            op += 16;
            code = 1;
        }
        bool cube = code == 35 || code == 1 || code == 34 || code == 25 || code == 29 || code == 31;
        // A vector-only edge never waits for an idle AIC. A projection
        // crosses engine types in each direction exactly once. The producer
        // barrier is global within its engine type before pair notification.
        if ASCEND_IS_AIC {
            if (!cube) continue;
            if (code != 1 && code != 34 && code != 35) CrossCoreWaitFlag(5);
            if (code == 1) {
                if (op[7] && op[5] == 256 && op[6] == 2048) project<128, 256>(op);
                else project<>(op);
            }
            if (code == 35) project<16, 1024, true>(op);
            if (code == 34) project<16, 1024>(op);
            if (code == 25) index_scan(op, waves);
            if (code == 29) qk(op);
            if (code == 31) pv(op);
            PipeBarrier<PIPE_ALL>();
            CrossCoreSetFlag<0, PIPE_FIX>(6);
            CrossCoreWaitFlag(6);
            CrossCoreSetFlag<2, PIPE_MTE3>(7);
        }
        if ASCEND_IS_AIV {
            if (cube) {
                CrossCoreSetFlag<2, PIPE_MTE3>(5);
                CrossCoreWaitFlag(7);
            } else {
                U id = GetBlockIdx();
                switch (op[0]) {
                    case 2: norm(op, id); break;
                    case 3: activate(op, id); break;
                    case 4: mix(op, id); break;
                    case 5: router(op, id); break;
                    case 6: compact(op, id); break;
                    case 7: swiglu(op, id); break;
                    case 8: combine(op, id); break;
                    case 9: publish(op, id); break;
                    case 10: reduce_pair(op, id); break;
                    case 11: embed(op, id); break;
                    case 12: shortlist(op, id); break;
                    case 13: local_top(op, id); break;
                    case 14: verify(op, id); break;
                    case 15: merge_top(op, id); break;
                    case 16: select_step(op, id); break;
                    case 17: causal_conv(op, id); break;
                    case 18: recurrent(op, id); break;
                    case 19: gated_norm(op, id); break;
                    case 20: replicate(op, id); break;
                    case 21: ngram(op, id); break;
                    case 22: ple_gate(op, id); break;
                    case 23: ple_conv(op, id); break;
                    case 24: index_prepare(op, id); break;
                    case 26: index_top(op, id); break;
                    case 27: qkv_prepare(op, id); break;
                    case 28: gather(op, id); break;
                    case 30: softmax(op, id); break;
                    case 32: output_gate(op, id); break;
                    case 33: grouped_conv(op, id); break;
                }
                SyncAll<true>();
            }
            if (trace && GetBlockIdx() == 0)
                ((__gm__ L*)trace)[i] = GetSystemCycle();
        }
    }
}

extern "C" __global__ __aicore__ void qwen4_mega_b1(GM_ADDR ops, uint32_t size, GM_ADDR trace) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIV {
        TPipe pipe;
        execute(ops, size, trace);
    } else {
        execute(ops, size, trace);
    }
}
