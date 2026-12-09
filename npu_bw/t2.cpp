#include <cstdio>
#include <cstdlib>
#include <vector>
#include "acl/acl.h"
static const char* S(aclError e){ static char b[32]; snprintf(b,sizeof b,"%d",(int)e); return b; }
int main(){
  aclInit(nullptr);
  uint32_t cnt=0; aclrtGetDeviceCount(&cnt);
  printf("cnt=%u\n",cnt);
  int a=0,b=1; size_t n=4ULL<<20;
  for (int pol=0; pol<2; ++pol){
    aclrtMemMallocPolicy P = pol? ACL_MEM_MALLOC_HUGE_FIRST_P2P : ACL_MEM_MALLOC_HUGE_FIRST;
    void *pa=nullptr,*pb=nullptr;
    aclError e;
    e=aclrtSetDevice(a); printf("pol=%d setA=%s\n",pol,S(e));
    e=aclrtMalloc(&pa,n,P); printf("  mallocA=%s ptr=%p\n",S(e),pa);
    e=aclrtSetDevice(b); printf("  setB=%s\n",S(e));
    e=aclrtMalloc(&pb,n,P); printf("  mallocB=%s ptr=%p\n",S(e),pb);
    if(!pa||!pb) continue;
    e=aclrtSetDevice(a); e=aclrtDeviceEnablePeerAccess(b,0); printf("  enA->B=%s\n",S(e));
    e=aclrtSetDevice(b); e=aclrtDeviceEnablePeerAccess(a,0); printf("  enB->A=%s\n",S(e));
    int32_t st=-1; e=aclrtDevicePeerAccessStatus(a,b,&st); printf("  statusA->B=%s st=%d\n",S(e),st);
    e=aclrtDevicePeerAccessStatus(b,a,&st); printf("  statusB->A=%s st=%d\n",S(e),st);
    for(int cur=0;cur<2;++cur){
      int c = cur? b:a, o = cur? a:b;
      e=aclrtSetDevice(c); if(e){printf("  cur=%d set=%s\n",c,S(e));continue;}
      e=aclrtMemcpy(cur? pa:pb, n, cur? pb:pa, n, ACL_MEMCPY_INTER_DEVICE_TO_DEVICE);
      printf("  cur=%d dst=%s copy INTER=%s\n",c,cur?"A":"B",S(e));
      aclError se=aclrtSynchronizeDevice(); printf("    sync=%s\n",S(se));
      e=aclrtMemcpy(cur? pa:pb, n, cur? pb:pa, n, ACL_MEMCPY_DEVICE_TO_DEVICE);
      printf("  cur=%d copy D2D=%s\n",c,S(e));
      se=aclrtSynchronizeDevice(); printf("    sync=%s\n",S(se));
    }
    aclrtSetDevice(a); aclrtFree(pa);
    aclrtSetDevice(b); aclrtFree(pb);
  }
  aclFinalize();
}
