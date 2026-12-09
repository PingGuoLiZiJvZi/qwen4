#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <thread>
#include <vector>
#include <algorithm>
#include "acl/acl.h"

#define CHK(expr) do { aclError e=(expr); if(e!=ACL_SUCCESS){ printf("FAIL %s -> %d\n", #expr, (int)e); return -1; } } while(0)

static double now_s() {
    using namespace std::chrono;
    return duration_cast<duration<double>>(steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    size_t mb = argc > 1 ? (size_t)atoll(argv[1]) : 64;
    int iters = argc > 2 ? atoi(argv[2]) : 5;
    int sel_a = argc > 3 ? atoi(argv[3]) : -1;   // logical dev filter, -1 = all pairs
    int sel_b = argc > 4 ? atoi(argv[4]) : -1;
    int do_bidir = argc > 5 ? atoi(argv[5]) : 0;

    CHK(aclInit(nullptr));
    uint32_t cnt = 0;
    CHK(aclrtGetDeviceCount(&cnt));
    size_t bytes = mb * 1024ULL * 1024ULL;
    std::vector<int> phys(cnt, -1);
    std::vector<void*> buf(cnt, nullptr);

    for (uint32_t d = 0; d < cnt; ++d) {
        aclError e = aclrtSetDevice(d);
        if (e != ACL_SUCCESS) { printf("setDevice %u failed %d\n", d, (int)e); continue; }
        int64_t v = -1;
        if (aclrtGetDeviceInfo(d, ACL_DEV_ATTR_SMP_ID, &v) == ACL_SUCCESS) phys[d] = (int)v;
        e = aclrtMalloc(&buf[d], bytes, ACL_MEM_MALLOC_HUGE_FIRST);
        if (e != ACL_SUCCESS) { printf("malloc dev %u failed %d\n", d, (int)e); return -1; }
        if (aclrtMemset(buf[d], bytes, 0, bytes) != ACL_SUCCESS) { printf("memset dev %u failed\n", d); }
    }
    printf("# logical_to_phys:"); for (uint32_t d = 0; d < cnt; ++d) printf(" %u->%d", d, phys[d]); printf("\n");
    printf("# size=%zuMB iters=%d\n", mb, iters);

    auto group_of = [&](int logical) {
        int p = phys[logical];
        return (p == 1 || p == 3 || p == 5 || p == 7) ? 0 : 1;
    };

    auto enable_peers = [&]() {
        for (uint32_t a = 0; a < cnt; ++a) {
            for (uint32_t b = 0; b < cnt; ++b) {
                if (a == b) continue;
                if (aclrtSetDevice(a) != ACL_SUCCESS) continue;
                aclError e = aclrtDeviceEnablePeerAccess(b, 0);
                (void)e; // already-enabled errors are fine
            }
        }
    };
    enable_peers();

    auto copy_bytes = [&](int cur, void* dst, void* src, size_t n) -> aclError {
        return aclrtMemcpy(dst, n, src, n, ACL_MEMCPY_INTER_DEVICE_TO_DEVICE);
    };

    aclError last_err = ACL_SUCCESS;
    auto measure_uni = [&](int src, int dst) -> double {
        if (aclrtSetDevice(dst) != ACL_SUCCESS) return -1;
        for (int w = 0; w < 2; ++w) { aclError e = copy_bytes(dst, buf[dst], buf[src], bytes); if (e) { printf("copy err w=%d: %d\n", w, (int)e); last_err = e; } }
        aclError se = aclrtSynchronizeDevice(); if (se) printf("sync err: %d\n", (int)se);
        double t0 = now_s();
        for (int i = 0; i < iters; ++i) { aclError e = copy_bytes(dst, buf[dst], buf[src], bytes); if (e) { printf("copy err i=%d: %d\n", i, (int)e); last_err = e; break; } }
        se = aclrtSynchronizeDevice(); if (se) printf("sync err2: %d\n", (int)se);
        double t1 = now_s();
        if (last_err) return -1;
        return (double)bytes * iters / (t1 - t0) / 1e9;
    };

    auto measure_bidir = [&](int a, int b) -> double {
        auto worker = [&](int cur, int other) {
            aclrtSetDevice(cur);
            for (int i = 0; i < iters; ++i) copy_bytes(cur, buf[cur], buf[other], bytes);
            aclrtSynchronizeDevice();
        };
        worker(a, b); // warmup
        worker(b, a);
        double t0 = now_s();
        std::thread t1(worker, a, b);
        std::thread t2(worker, b, a);
        t1.join(); t2.join();
        double t1t = now_s();
        return (double)bytes * iters * 2 / (t1t - t0) / 1e9;
    };

    for (uint32_t a = 0; a < cnt; ++a) {
        for (uint32_t b = 0; b < cnt; ++b) {
            if (a == b) continue;
            if (sel_a >= 0 && (int)a != sel_a) continue;
            if (sel_b >= 0 && (int)b != sel_b) continue;
            double bw = measure_uni(a, b);
            printf("UNI  %u->%u phys %d->%d %s %.3f GB/s\n", a, b, phys[a], phys[b],
                   group_of(a) == group_of(b) ? "INTRA" : "INTER", bw);
            fflush(stdout);
        }
    }

    if (do_bidir) {
        for (uint32_t a = 0; a < cnt; ++a) {
            for (uint32_t b = a + 1; b < cnt; ++b) {
                if (sel_a >= 0 && (int)a != sel_a) continue;
                if (sel_b >= 0 && (int)b != sel_b) continue;
                double bw = measure_bidir(a, b);
                printf("BIDIR %u<->%u phys %d<->%d %s %.3f GB/s aggregate\n", a, b, phys[a], phys[b],
                       group_of(a) == group_of(b) ? "INTRA" : "INTER", bw);
                fflush(stdout);
            }
        }
    }

    for (uint32_t d = 0; d < cnt; ++d) { aclrtSetDevice(d); if (buf[d]) aclrtFree(buf[d]); }
    aclFinalize();
    return 0;
}
