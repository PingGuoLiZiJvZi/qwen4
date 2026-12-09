#include <cstdio>
#include <cstdlib>
#include "acl/acl.h"

#define CHK(expr) do { aclError e=(expr); if(e!=ACL_SUCCESS){ printf("FAIL %s -> %d\n", #expr, (int)e); return -1; } } while(0)

int main() {
    CHK(aclInit(nullptr));
    uint32_t cnt = 0;
    CHK(aclrtGetDeviceCount(&cnt));
    printf("device_count=%u\n", cnt);
    for (uint32_t dev = 0; dev < cnt; ++dev) {
        aclError e = aclrtSetDevice(dev);
        if (e != ACL_SUCCESS) { printf("dev %d: setDevice failed %d\n", dev, (int)e); continue; }
        int32_t cur = -1;
        aclrtGetDevice(&cur);
        int64_t chip = -1, smp = -1;
        aclError e1 = aclrtGetDeviceInfo(dev, ACL_DEV_ATTR_PHY_CHIP_ID, &chip);
        aclError e2 = aclrtGetDeviceInfo(dev, ACL_DEV_ATTR_SMP_ID, &smp);
        printf("dev %u: cur=%d phy_chip_id=%ld(e=%d) smp_id=%ld(e=%d)\n", dev, cur, (long)chip, (int)e1, (long)smp, (int)e2);
        aclrtResetDevice(dev);
    }
    // peer access matrix
    for (uint32_t a = 0; a < cnt; ++a) {
        for (uint32_t b = 0; b < cnt; ++b) {
            if (a == b) continue;
            aclError e = aclrtSetDevice(a);
            if (e != ACL_SUCCESS) continue;
            int32_t can = -1;
            aclError e2 = aclrtDeviceCanAccessPeer(&can, a, b);
            printf("peer %u->%u can=%d (e=%d)\n", a, b, can, (int)e2);
            aclrtResetDevice(a);
        }
    }
    aclFinalize();
    return 0;
}
