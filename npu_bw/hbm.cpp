#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>
#include "acl/acl.h"
#define CHK(x) do{aclError e=(x); if(e){printf("FAIL %s -> %d\n",#x,(int)e); return 1;}}while(0)
static double now_s(){using namespace std::chrono;return duration_cast<duration<double>>(steady_clock::now().time_since_epoch()).count();}
int main(int argc,char**argv){
  int dev=argc>1?atoi(argv[1]):0; size_t mb=argc>2?atoll(argv[2]):1024; int iters=argc>3?atoi(argv[3]):10;
  size_t n=mb*1024ULL*1024ULL;
  CHK(aclInit(nullptr)); CHK(aclrtSetDevice(dev));
  void *src=nullptr,*dst=nullptr;
  CHK(aclrtMalloc(&src,n,ACL_MEM_MALLOC_HUGE_FIRST));
  CHK(aclrtMalloc(&dst,n,ACL_MEM_MALLOC_HUGE_FIRST));
  CHK(aclrtMemset(src,n,0x5a,n)); CHK(aclrtMemset(dst,n,0,n));
  CHK(aclrtSynchronizeDevice());
  // correctness check on 1MB
  {
    void* h=nullptr; CHK(aclrtMallocHost(&h,1<<20));
    CHK(aclrtMemcpy(h,1<<20,src,1<<20,ACL_MEMCPY_DEVICE_TO_HOST));
    unsigned char* p=(unsigned char*)h; size_t bad=0; for(size_t i=0;i<(1<<20);i++) if(p[i]!=0x5a) bad++;
    printf("src pattern check bad=%zu\n",bad); aclrtFreeHost(h);
  }
  for(int w=0;w<2;w++) CHK(aclrtMemcpy(dst,n,src,n,ACL_MEMCPY_DEVICE_TO_DEVICE));
  CHK(aclrtSynchronizeDevice());
  double t0=now_s(); for(int i=0;i<iters;i++) CHK(aclrtMemcpy(dst,n,src,n,ACL_MEMCPY_DEVICE_TO_DEVICE)); CHK(aclrtSynchronizeDevice());
  double t1=now_s();
  printf("HBM D2D copy (read+write) %zuMB x%d: %.1f GB/s (%.3f ms/copy)\n",mb,iters,2.0*n*iters/(t1-t0)/1e9,(t1-t0)*1000/iters);
  for(int w=0;w<2;w++) CHK(aclrtMemset(dst,n,0,n));
  CHK(aclrtSynchronizeDevice());
  t0=now_s(); for(int i=0;i<iters;i++) CHK(aclrtMemset(dst,n,0,n)); CHK(aclrtSynchronizeDevice());
  t1=now_s();
  printf("HBM memset (write-only) %zuMB x%d: %.1f GB/s (%.3f ms/copy)\n",mb,iters,1.0*n*iters/(t1-t0)/1e9,(t1-t0)*1000/iters);
  aclrtFree(src); aclrtFree(dst); aclFinalize(); return 0;
}
