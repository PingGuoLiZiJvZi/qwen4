// SPDX-License-Identifier: Apache-2.0
// One global entry per source file: CANN 9.3 keys all kernel metadata by source group.
// CMake annotates the generated global wrapper with __schedmode__(1).
#include "batch_impl.h"

extern "C" __global__ __aicore__ void qwen4_gdn_independent_batch_chain_v1(
    GM_ADDR x, GM_ADDR history, GM_ADDR cw, GM_ADDR b, GM_ADDR g,
    GM_ADDR s, GM_ADDR ix, GM_ADDR a, GM_ADDR bias, GM_ADDR z, GM_ADDR nw,
    GM_ADDR recur, GM_ADDR out, GM_ADDR lengths,
    uint64_t stateStride, uint64_t historyStride, uint64_t slots) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    if ASCEND_IS_AIV {
        run_batch<false>(x, history, cw, b, g, s, ix, a, bias, z, nw,
                         recur, out, lengths, stateStride, historyStride, slots);
    }
}

