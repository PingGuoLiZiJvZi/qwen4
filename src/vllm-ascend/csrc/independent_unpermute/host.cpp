// SPDX-License-Identifier: Apache-2.0
#include <cstddef>
#include "acl/acl.h"

// Generated registered entry, with persistent caller-owned overflow storage.
uint32_t launch_and_profiling_independent_rows_unpermute(
    uint64_t key, uint32_t blocks, void* stream, void** arguments, uint32_t size);
namespace {
struct UnpermuteArguments {
    void* tokens;
    void* indices;
    void* probabilities;
    void* output;
    uint32_t rows;
    uint32_t permutedRows;
    void* overflow;
};
static_assert(sizeof(UnpermuteArguments) == 48, "CANN argument ABI changed");
static_assert(offsetof(UnpermuteArguments, rows) == 32, "CANN scalar ABI changed");
static_assert(offsetof(UnpermuteArguments, permutedRows) == 36, "CANN row ABI changed");
static_assert(offsetof(UnpermuteArguments, overflow) == 40, "CANN overflow ABI changed");
}
extern "C" int independent_unpermute_launch(
    void* stream, void* tokens, void* indices, void* probabilities, void* output,
    void* overflow, uint32_t rows, uint32_t permutedRows)
{
    if ((rows != 2 && rows != 4 && rows != 8) || permutedRows == 0 ||
        permutedRows > rows * 8 || !tokens || !indices || !probabilities || !output || !overflow)
        return ACL_ERROR_INVALID_PARAM;
    UnpermuteArguments arguments{tokens, indices, probabilities, output, rows, permutedRows, overflow};
    return launch_and_profiling_independent_rows_unpermute(
        0, rows * 4, stream, reinterpret_cast<void**>(&arguments), sizeof(arguments));
}
