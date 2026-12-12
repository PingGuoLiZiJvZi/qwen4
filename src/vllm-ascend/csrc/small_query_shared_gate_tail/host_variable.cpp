// SPDX-License-Identifier: Apache-2.0
// CPU-only wrapper around the already built, pinned AscendC launch provider.
// The caller owns the provider DSO and keeps it alive through all launches.
#include <atomic>
#include <cstdint>
#include <dlfcn.h>

namespace {
using Provider = uint32_t (*)(uint64_t, uint32_t, void*, void**, uint32_t);
std::atomic<Provider> bound_provider{nullptr};
struct Arguments {
    void *source, *weight, *shared, *routed, *output, *overflow;
};
static_assert(sizeof(Arguments) == 48, "CANN argument ABI changed");
}

extern "C" uint32_t batch_shared_gate_tail_host_version() { return 1; }

extern "C" int32_t batch_shared_gate_tail_launch(
    void* provider_entry, void* stream, void* source, void* weight,
    void* shared, void* routed, void* output, void* overflow, uint32_t rows) {
    if (!provider_entry || !source || !weight || !shared || !routed || !output || !overflow)
        return -1;
    if (rows != 2 && rows != 3 && rows != 4 && rows != 8)
        return -2;
    Arguments args{source, weight, shared, routed, output, overflow};
    // All state is per call; no mutable global provider or argument storage.
    auto provider = reinterpret_cast<Provider>(provider_entry);
    return static_cast<int32_t>(provider(
        0, rows * 8, stream, reinterpret_cast<void**>(&args), sizeof(args)));
}

// Resolve the pinned C++ provider in C++, once before capture. Python consumes
// only the stable C bind/launch ABI below. The caller keeps the provider DSO alive.
extern "C" int32_t m3_shared_gate_tail_bind_provider(void* library_handle) {
    if (!library_handle) return -1;
    auto entry = reinterpret_cast<Provider>(dlsym(
        library_handle, "_Z40launch_and_profiling_m3_shared_gate_tailmjPvPS_j"));
    if (!entry) return -3;
    Provider expected = nullptr;
    if (!bound_provider.compare_exchange_strong(expected, entry,
            std::memory_order_release, std::memory_order_acquire) && expected != entry)
        return -4;
    return 0;
}

extern "C" int32_t m3_shared_gate_tail_launch_rows(
    void* stream, void* source, void* weight, void* shared, void* routed,
    void* output, void* overflow, uint32_t rows) {
    auto provider = bound_provider.load(std::memory_order_acquire);
    if (!provider) return -3;
    return batch_shared_gate_tail_launch(reinterpret_cast<void*>(provider),
        stream, source, weight, shared, routed, output, overflow, rows);
}

// Preserve the historical seven-pointer entry in this host DSO too. Production
// Python still uses the original provider DSO's proven M3 entry for rows==3.
extern "C" int32_t m3_shared_gate_tail_launch(
    void* stream, void* source, void* weight, void* shared, void* routed,
    void* output, void* overflow) {
    return m3_shared_gate_tail_launch_rows(
        stream, source, weight, shared, routed, output, overflow, 3);
}
