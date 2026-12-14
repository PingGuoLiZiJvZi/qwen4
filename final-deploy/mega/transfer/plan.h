#pragma once
// Entries 0..29 are GDN, 30 PLE, 31..40 QSA and 41 DFlash.
// Each metadata vector is (address, byte stride, element size, bound).
constexpr uint32_t ENTRY = 40;
constexpr uint32_t HEAD = 128 * 128;
constexpr uint32_t STATE = 16 * HEAD;
constexpr uint32_t CORES = 40;
// Offsets in 16-bit words. The first cache line holds emitted IDs.
// Keep the maximum batch stride so both plans can reuse one allocation.
constexpr uint32_t SAVED_GDN = 128;
constexpr uint32_t SAVED_CONV = SAVED_GDN + 30 * 2 * 4 * STATE;
constexpr uint32_t SAVED_PLE = SAVED_CONV + 30 * 2 * 7 * 4096;
constexpr uint32_t SAVED_KV = SAVED_PLE + 2 * 13 * 8192;
constexpr uint32_t STAGING_BYTES = 124 * 1024 * 1024;
static_assert(2 * (SAVED_KV + 10 * 2 * 4 * 512) <= STAGING_BYTES);
