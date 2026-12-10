#include "acl/acl.h"
#include "aclrtlaunch_single_qsa_metadata_v2.h"
extern "C" int single_qsa_metadata_v2_launch(void*s,void*starts,void*lengths,void*common,void*table,
 void*req,void*position,void*visible,void*slot,void*work,
 uint32_t storage,uint32_t ratio,uint32_t circular,uint32_t columns,uint32_t table_stride,uint32_t mapped,uint32_t has_work,uint32_t common_element_bytes) {
 if(common_element_bytes!=4 && common_element_bytes!=8) return (int)ACL_ERROR_INVALID_PARAM;
 return ACLRT_LAUNCH_KERNEL(single_qsa_metadata_v2)(1,s,(uint8_t*)starts,(uint8_t*)lengths,(uint8_t*)common,(uint8_t*)table,
  (uint8_t*)req,(uint8_t*)position,(uint8_t*)visible,(uint8_t*)slot,(uint8_t*)work,
  storage,ratio,circular,columns,table_stride,mapped,has_work,common_element_bytes);
}
