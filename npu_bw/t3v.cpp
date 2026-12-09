#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>
#include "acl/acl.h"
#define CHK(x) do{aclError e=(x); if(e){printf("FAIL %s -> %d\n",#x,(int)e); return 1;}}while(0)
static double now_s(){using namespace std::chrono;return duration_cast<duration<double>>(steady_clock::now().time_since_epoch()).count();}
int main(int argc,char**argv){
  size_t mb=argc>1?atoll(argv[1]):64; int iters=argc>2?atoi(argv[2]):5;
  int a=argc>3?atoi(argv[3]):0,b=argc>4?atoi(argv[4]):1;
  aclInit(nullptr);
  size_t n=mb*1024ULL*1024ULL;
  void *pa=nullptr,*pb=nullptr,*h=nullptr;
  CHK(aclrtSetDevice(a)); CHK(aclrtMalloc(&pa,n,ACL_MEM_MALLOC_HUGE_FIRST));
  CHK(aclrtSetDevice(b)); CHK(aclrtMalloc(&pb,n,ACL_MEM_MALLOC_HUGE_FIRST));
  CHK(aclrtMallocHost(&h,n));
  CHK(aclrtSetDevice(a)); CHK(aclrtDeviceEnablePeerAccess(b,0));
  CHK(aclrtSetDevice(b)); CHK(aclrtDeviceEnablePeerAccess(a,0));

  // verify D2D cross-device copy correctness, both current devices
  std::vector<char> pat(n); for(size_t i=0;i<n;i++) pat[i]=(char)(i*7+3);
  CHK(aclrtSetDevice(a)); CHK(aclrtMemcpy(pa,n,pat.data(),n,ACL_MEMCPY_HOST_TO_DEVICE));
  CHK(aclrtSetDevice(b)); CHK(aclrtMemset(pb,n,0,n));
  for(int cur=0;cur<2;cur++){
    int c=cur?b:a;
    CHK(aclrtSetDevice(c));
    CHK(aclrtMemcpy(pb,n,pa,n,ACL_MEMCPY_DEVICE_TO_DEVICE));
    CHK(aclrtSynchronizeDevice());
    memset(h,0,n);
    CHK(aclrtMemcpy(h,n,pb,n,ACL_MEMCPY_DEVICE_TO_HOST));
    CHK(aclrtSynchronizeDevice());
    size_t bad=0; for(size_t i=0;i<n;i++) if(((char*)h)[i]!=pat[i]){bad++; if(bad<3) printf("  mismatch at %zu: %d vs %d\n",i,(int)((signed char*)h)[i],(int)(signed char)pat[i]);}
    printf("verdict cur=%d: %s (bad=%zu)\n",c,bad?"WRONG":"OK",bad);
    CHK(aclrtMemset(pb,n,0,n));
  }
  // bandwidth loop, a->b
  for(int cur=0;cur<2;cur++){
    int c=cur?b:a;
    CHK(aclrtSetDevice(c));
    for(int w=0;w<2;w++) CHK(aclrtMemcpy(pb,n,pa,n,ACL_MEMCPY_DEVICE_TO_DEVICE));
    CHK(aclrtSynchronizeDevice());
    double t0=now_s();
    for(int i=0;i<iters;i++) CHK(aclrtMemcpy(pb,n,pa,n,ACL_MEMCPY_DEVICE_TO_DEVICE));
    CHK(aclrtSynchronizeDevice());
    double t1=now_s();
    printf("D2D cross a->b %zuMB iters=%d cur=%d: %.3f GB/s (%.3f ms/copy)\n",mb,iters,c,n*iters/(t1-t0)/1e9,(t1-t0)*1000/iters);
  }
  // b->a
  for(int cur=0;cur<2;cur++){
    int c=cur?b:a;
    CHK(aclrtSetDevice(c));
    for(int w=0;w<2;w++) CHK(aclrtMemcpy(pa,n,pb,n,ACL_MEMCPY_DEVICE_TO_DEVICE));
    CHK(aclrtSynchronizeDevice());
    double t0=now_s();
    for(int i=0;i<iters;i++) CHK(aclrtMemcpy(pa,n,pb,n,ACL_MEMCPY_DEVICE_TO_DEVICE));
    CHK(aclrtSynchronizeDevice());
    double t1=now_s();
    printf("D2D cross b->a %zuMB iters=%d cur=%d: %.3f GB/s (%.3f ms/copy)\n",mb,iters,c,n*iters/(t1-t0)/1e9,(t1-t0)*1000/iters);
  }
  aclrtSetDevice(a); aclrtFree(pa); aclrtSetDevice(b); aclrtFree(pb); aclrtFreeHost(h);
  aclFinalize();
}
