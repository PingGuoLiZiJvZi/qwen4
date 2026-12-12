#include "acl/acl.h"
#include "aclrtlaunch_qwen4_batch_fd_schedule.h"
extern "C" int qwen4_batch_fd_schedule_launch(void* stream,void* source,void* destination,
 void* counts,void* lengths,void* cu,uint32_t rows) {
 if(rows!=2&&rows!=4&&rows!=8)return -1;
 if(source==destination)return -2;
 return ACLRT_LAUNCH_KERNEL(qwen4_batch_fd_schedule)(1,stream,(uint8_t*)source,(uint8_t*)destination,
   (uint8_t*)counts,(uint8_t*)lengths,(uint8_t*)cu,rows);
}
