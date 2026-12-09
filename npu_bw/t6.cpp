#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "acl/acl.h"
static const char* S(aclError e){static char b[32];snprintf(b,sizeof b,"%d",(int)e);return b;}
static void dump(const char* tag, void* h, size_t n){
  unsigned char* p=(unsigned char*)h; printf("  %s first8:",tag); for(int i=0;i<8;i++)printf(" %02x",p[i]); printf("\n");
}
int main(int argc,char**argv){
  int a=argc>1?atoi(argv[1]):0, b=argc>2?atoi(argv[2]):4;
  size_t n=16ULL<<20;
  aclInit(nullptr);
  void *pa=nullptr,*pb=nullptr,*h=nullptr;
  aclrtStream sa=nullptr, sb=nullptr;
  aclError e;
  e=aclrtSetDevice(a); printf("setA %s\n",S(e));
  e=aclrtMalloc(&pa,n,ACL_MEM_MALLOC_HUGE_FIRST); printf("mallocA %s\n",S(e));
  e=aclrtCreateStream(&sa); printf("streamA %s\n",S(e));
  e=aclrtSetDevice(b); printf("setB %s\n",S(e));
  e=aclrtMalloc(&pb,n,ACL_MEM_MALLOC_HUGE_FIRST); printf("mallocB %s\n",S(e));
  e=aclrtCreateStream(&sb); printf("streamB %s\n",S(e));
  e=aclrtMallocHost(&h,n); printf("host %s\n",S(e));
  int32_t can=0; e=aclrtDeviceCanAccessPeer(&can,a,b); printf("can A->B %s can=%d\n",S(e),can);
  int32_t st=-1; e=aclrtDevicePeerAccessStatus(a,b,&st); printf("status A->B %s st=%d\n",S(e),st);
  e=aclrtSetDevice(a); e=aclrtDeviceEnablePeerAccess(b,0); printf("enable A->B %s\n",S(e));
  e=aclrtSetDevice(b); e=aclrtDeviceEnablePeerAccess(a,0); printf("enable B->A %s\n",S(e));
  int32_t st2=-1; e=aclrtDevicePeerAccessStatus(b,a,&st2); printf("status B->A %s st=%d\n",S(e),st2);

  std::vector<unsigned char> pat(n);
  for(size_t i=0;i<n;i++) pat[i]=(unsigned char)(i*7+3);
  e=aclrtSetDevice(a);
  e=aclrtMemcpy(pa,n,pat.data(),n,ACL_MEMCPY_HOST_TO_DEVICE); printf("H2D A %s\n",S(e));
  e=aclrtSynchronizeStream(sa); printf("sync A %s\n",S(e));
  memset(h,0,n); e=aclrtMemcpy(h,n,pa,n,ACL_MEMCPY_DEVICE_TO_HOST); printf("D2H A %s\n",S(e)); dump("A",h,n);

  auto resetB=[&](){ e=aclrtSetDevice(b); e=aclrtMemset(pb,n,0,n); e=aclrtSynchronizeStream(sb); };
  auto checkB=[&](const char* tag){ sleep(1);
    memset(h,0,n); e=aclrtSetDevice(b); e=aclrtMemcpy(h,n,pb,n,ACL_MEMCPY_DEVICE_TO_HOST); e=aclrtSynchronizeStream(sb);
    size_t bad=0; for(size_t i=0;i<n;i++) if(((unsigned char*)h)[i]!=pat[i]) bad++;
    printf("  CHECK %s bad=%zu ",tag,bad); dump(tag,h,n);
  };

  printf("--- SYNC aclrtMemcpy D2D, cur=A ---\n");
  resetB(); e=aclrtSetDevice(a); e=aclrtMemcpy(pb,n,pa,n,ACL_MEMCPY_DEVICE_TO_DEVICE); printf("copy=%s\n",S(e)); e=aclrtSynchronizeDevice(); printf("syncDevA=%s\n",S(e)); checkB("sync-curA");
  printf("--- SYNC aclrtMemcpy D2D, cur=B ---\n");
  resetB(); e=aclrtSetDevice(b); e=aclrtMemcpy(pb,n,pa,n,ACL_MEMCPY_DEVICE_TO_DEVICE); printf("copy=%s\n",S(e)); e=aclrtSynchronizeDevice(); printf("syncDevB=%s\n",S(e)); checkB("sync-curB");
  printf("--- ASYNC aclrtMemcpyAsync D2D streamB ---\n");
  resetB(); e=aclrtSetDevice(b); e=aclrtMemcpyAsync(pb,n,pa,n,ACL_MEMCPY_DEVICE_TO_DEVICE,sb); printf("copy=%s\n",S(e)); e=aclrtSynchronizeStream(sb); printf("syncStreamB=%s\n",S(e)); checkB("asyncB");
  printf("--- ASYNC aclrtMemcpyAsync D2D streamA ---\n");
  resetB(); e=aclrtSetDevice(a); e=aclrtMemcpyAsync(pb,n,pa,n,ACL_MEMCPY_DEVICE_TO_DEVICE,sa); printf("copy=%s\n",S(e)); e=aclrtSynchronizeStream(sa); printf("syncStreamA=%s\n",S(e)); checkB("asyncA");
  printf("--- ASYNC aclrtMemcpyAsync INTER streamB ---\n");
  resetB(); e=aclrtSetDevice(b); e=aclrtMemcpyAsync(pb,n,pa,n,ACL_MEMCPY_INTER_DEVICE_TO_DEVICE,sb); printf("copy=%s\n",S(e)); e=aclrtSynchronizeStream(sb); printf("syncStreamB=%s\n",S(e)); checkB("interB");
  aclrtSetDevice(a); aclrtFree(pa); aclrtDestroyStream(sa);
  aclrtSetDevice(b); aclrtFree(pb); aclrtDestroyStream(sb);
  aclrtFreeHost(h); aclFinalize();
}
