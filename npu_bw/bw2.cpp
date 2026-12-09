#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <thread>
#include <vector>
#include <algorithm>
#include <cmath>
#include "acl/acl.h"

static double now_s() {
    using namespace std::chrono;
    return duration_cast<duration<double>>(steady_clock::now().time_since_epoch()).count();
}
static int fails = 0;
#define TRY(x) do { aclError e=(x); if(e!=ACL_SUCCESS){ printf("ERR %s -> %d\n", #x, (int)e); ++fails; } } while(0)

int main(int argc, char** argv) {
    size_t mb = argc > 1 ? (size_t)atoll(argv[1]) : 256;
    int iters = argc > 2 ? atoi(argv[2]) : 5;
    int mode  = argc > 3 ? atoi(argv[3]) : 0;   // 0 uni-all, 1 bidir-all, 2 single pair
    int pa_dev = argc > 4 ? atoi(argv[4]) : 0;
    int pb_dev = argc > 5 ? atoi(argv[5]) : 1;
    int pair_bidir = argc > 6 ? atoi(argv[6]) : 0;

    TRY(aclInit(nullptr));
    uint32_t cnt = 0;
    TRY(aclrtGetDeviceCount(&cnt));
    size_t bytes = mb * 1024ULL * 1024ULL;
    std::vector<int> phys(cnt, -1);
    std::vector<void*> buf(cnt, nullptr);
    for (uint32_t d = 0; d < cnt; ++d) {
        TRY(aclrtSetDevice(d));
        int64_t v = -1;
        if (aclrtGetDeviceInfo(d, ACL_DEV_ATTR_SMP_ID, &v) == ACL_SUCCESS) phys[d] = (int)v;
        TRY(aclrtMalloc(&buf[d], bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        TRY(aclrtMemset(buf[d], bytes, (int)(0x11 + d), bytes));
        for (uint32_t o = 0; o < cnt; ++o)
            if (o != d) TRY(aclrtDeviceEnablePeerAccess(o, 0));
    }
    printf("# ACL logical -> NPU id:");
    for (uint32_t d = 0; d < cnt; ++d) printf(" %u->%d", d, phys[d]);
    printf("\n# size=%zuMB iters=%d mode=%d\n", mb, iters, mode);
    fflush(stdout);

    auto same_group = [&](int x, int y) {
        // groups as reported by npu-smi topo: {1,3,5,7} and {8,9,10,11}
        auto g = [](int p) { return (p == 1 || p == 3 || p == 5 || p == 7) ? 0 : 1; };
        return g(phys[x]) == g(phys[y]);
    };

    auto bc = [&](int cur, int other) -> aclError {
        return aclrtMemcpy(buf[cur], bytes, buf[other], bytes, ACL_MEMCPY_DEVICE_TO_DEVICE);
    };

    auto uni = [&](int src, int dst) -> double {
        TRY(aclrtSetDevice(dst));
        for (int w = 0; w < 2; ++w) TRY(bc(dst, src));
        TRY(aclrtSynchronizeDevice());
        double t0 = now_s();
        for (int i = 0; i < iters; ++i) TRY(bc(dst, src));
        TRY(aclrtSynchronizeDevice());
        double t1 = now_s();
        return (double)bytes * iters / (t1 - t0) / 1e9;
    };

    auto bidir = [&](int a, int b) -> double {
        auto worker = [&](int cur, int other) {
            aclrtSetDevice(cur);
            for (int i = 0; i < iters; ++i) bc(cur, other);
            aclrtSynchronizeDevice();
        };
        worker(a, b); worker(b, a);
        TRY(aclrtSynchronizeDevice());
        double t0 = now_s();
        std::thread t1(worker, a, b);
        std::thread t2(worker, b, a);
        t1.join(); t2.join();
        double t1t = now_s();
        return (double)bytes * iters * 2 / (t1t - t0) / 1e9;
    };

    auto stats = [&](const char* tag, std::vector<double>& v) {
        if (v.empty()) return;
        double sum = 0, mn = 1e30, mx = 0;
        for (double x : v) { sum += x; mn = std::min(mn, x); mx = std::max(mx, x); }
        printf("# SUMMARY %s n=%zu avg=%.2f min=%.2f max=%.2f GB/s\n", tag, v.size(), sum / v.size(), mn, mx);
    };

    std::vector<double> vintra, vinter;

    if (mode == 2) {
        double bw = pair_bidir ? bidir(pa_dev, pb_dev) : uni(pa_dev, pb_dev);
        printf("%s %d->%d (NPU %d->%d) %s: %.3f GB/s\n",
               pair_bidir ? "BIDIR" : "UNI", pa_dev, pb_dev, phys[pa_dev], phys[pb_dev],
               same_group(pa_dev, pb_dev) ? "INTRA" : "INTER", bw);
    } else if (mode == 0) {
        for (uint32_t a = 0; a < cnt; ++a) {
            for (uint32_t b = 0; b < cnt; ++b) {
                if (a == b) continue;
                double bw = uni(a, b);
                bool intra = same_group(a, b);
                (intra ? vintra : vinter).push_back(bw);
                printf("UNI  %u->%u (NPU %d->%d) %-5s %.3f GB/s\n", a, b, phys[a], phys[b], intra ? "INTRA" : "INTER", bw);
                fflush(stdout);
            }
        }
        stats("INTRA-uni", vintra);
        stats("INTER-uni", vinter);
    } else if (mode == 1) {
        for (uint32_t a = 0; a < cnt; ++a) {
            for (uint32_t b = a + 1; b < cnt; ++b) {
                double bw = bidir(a, b);
                bool intra = same_group(a, b);
                (intra ? vintra : vinter).push_back(bw);
                printf("BIDIR %u<->%u (NPU %d<->%d) %-5s %.3f GB/s aggregate\n", a, b, phys[a], phys[b], intra ? "INTRA" : "INTER", bw);
                fflush(stdout);
            }
        }
        stats("INTRA-bidir", vintra);
        stats("INTER-bidir", vinter);
    }

    for (uint32_t d = 0; d < cnt; ++d) { aclrtSetDevice(d); if (buf[d]) aclrtFree(buf[d]); }
    aclFinalize();
    printf("# failures=%d\n", fails);
    return fails ? 2 : 0;
}
