// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <array>
#include <cstdint>
#include <tuple>

extern "C" int small_query_draft_gather_launch(void*,void*,void*,void*,void*,void*,void*,void*,void*,uint64_t,uint64_t,uint32_t,uint32_t);
extern "C" int single_token_rope_v2_launch(void*,void*,void*,void*,void*,void*,void*,void*,uint64_t,uint64_t,uint64_t,uint32_t);
extern "C" int small_query_rope_v3_launch(void*,void*,void*,void*,void*,void*,void*,void*,uint64_t,uint64_t,uint64_t,uint32_t,uint32_t);
namespace {
void device_and_contiguous(const at::Tensor& tensor,const at::Tensor& reference) {
    TORCH_CHECK(tensor.device()==reference.device() && tensor.device().type()==c10::DeviceType::PrivateUse1,
                "small-query queue tensors must share the NPU device");
    TORCH_CHECK(tensor.is_contiguous(),"small-query queue input must be contiguous");
}
std::tuple<at::Tensor,at::Tensor> gather(
    const at::Tensor& ids,const at::Tensor& positions,const at::Tensor& indices,
    const at::Tensor& mapping,const at::Tensor& local,const at::Tensor& prefill) {
    const auto rows=indices.numel();
    TORCH_CHECK(rows==1 || rows==3,"small-query gather supports M1/M3");
    for(const auto& t: {ids,positions,indices,mapping,local,prefill}) {
        device_and_contiguous(t,ids);TORCH_CHECK(t.dim()==1,"small-query gather requires vectors");
    }
    TORCH_CHECK(ids.scalar_type()==at::kInt && positions.scalar_type()==at::kLong && indices.scalar_type()==at::kLong,
                "small-query gather token/position/index dtype mismatch");
    TORCH_CHECK(mapping.scalar_type()==at::kInt || mapping.scalar_type()==at::kLong,"signed mapping32/64 required");
    TORCH_CHECK(local.scalar_type()==at::kInt && prefill.scalar_type()==at::kInt,"local/prefill INT32 required");
    TORCH_CHECK(ids.numel()>0 && ids.numel()==positions.numel() && prefill.numel()>0 &&
                mapping.numel()==rows && local.numel()==rows,"small-query gather size mismatch");
    auto tokens=at::empty({rows},ids.options());
    auto out_positions=at::empty({rows},positions.options());
    // NPUStream captures identity only. Resolve its raw stream exclusively in the ordered PTA callback.
    const auto task_stream=c10_npu::getCurrentNPUStream(ids.get_device());
    const std::array<at::Tensor,8> owners={ids,positions,indices,mapping,local,prefill,tokens,out_positions};
    const uint64_t input_elements=ids.numel(),request_elements=prefill.numel();
    const uint32_t row_count=rows,mapping_bytes=mapping.element_size();
    auto submit=[owners,task_stream,input_elements,request_elements,row_count,mapping_bytes]() -> int {
        const int rc=small_query_draft_gather_launch(task_stream.stream(false),owners[0].data_ptr(),owners[1].data_ptr(),
            owners[2].data_ptr(),owners[3].data_ptr(),owners[4].data_ptr(),owners[5].data_ptr(),
            owners[6].data_ptr(),owners[7].data_ptr(),input_elements,request_elements,row_count,mapping_bytes);
        TORCH_CHECK(rc==0,"queued small-query gather launch failed: ",rc);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("SmallQueryDraftGather",submit);
    return {tokens,out_positions};
}
bool rope(const at::Tensor& output,const at::Tensor& prefill,const at::Tensor& delta,
    const at::Tensor& mapping,const at::Tensor& starts,const at::Tensor& lengths,const at::Tensor& source,
    int64_t out_stride,int64_t req_stride,int64_t axis_stride,int64_t abi_version,int64_t rows) {
    TORCH_CHECK((abi_version==2 && rows==1) || (abi_version==3 && (rows==1 || rows==3)),"unsupported RoPE ABI/rows");
    if(!(output.device().type()==c10::DeviceType::PrivateUse1 && output.dim()==2 && output.size(0)==3 &&
        output.size(1)>=rows && output.stride(1)==1 && output.stride(0)==out_stride && out_stride>=rows))return false;
    for(const auto& t:{output,prefill,delta,mapping,starts,lengths,source}) {
        if(t.device()!=output.device())return false;
        const auto format=at_npu::native::get_npu_format(t);
        if(format!=0 && format!=2)return false;
    }
    for(const auto& t:{prefill,delta,mapping,starts,lengths,source})if(!t.is_contiguous())return false;
    if(output.scalar_type()!=at::kLong || source.scalar_type()!=at::kLong)return false;
    for(const auto& t:{prefill,delta,starts,lengths})if(t.scalar_type()!=at::kInt)return false;
    if(mapping.scalar_type()!=at::kInt && mapping.scalar_type()!=at::kLong)return false;
    if(!(axis_stride>0 && req_stride==3*axis_stride && prefill.numel()>=delta.numel()*req_stride &&
        starts.numel()>=2 && mapping.numel()>=1 && source.numel()>=rows))return false;
    const auto task_stream=c10_npu::getCurrentNPUStream(output.get_device());
    const std::array<at::Tensor,7> owners={output,prefill,delta,mapping,starts,lengths,source};
    const uint32_t mapping64=mapping.scalar_type()==at::kLong;
    auto submit=[owners,task_stream,out_stride,req_stride,axis_stride,abi_version,rows,mapping64]() -> int {
        const auto stream=task_stream.stream(false);
        int rc;
        if(abi_version==2)rc=single_token_rope_v2_launch(stream,owners[0].data_ptr(),owners[1].data_ptr(),owners[2].data_ptr(),
            owners[3].data_ptr(),owners[4].data_ptr(),owners[5].data_ptr(),owners[6].data_ptr(),out_stride,req_stride,axis_stride,mapping64);
        else rc=small_query_rope_v3_launch(stream,owners[0].data_ptr(),owners[1].data_ptr(),owners[2].data_ptr(),
            owners[3].data_ptr(),owners[4].data_ptr(),owners[5].data_ptr(),owners[6].data_ptr(),out_stride,req_stride,axis_stride,mapping64,rows);
        TORCH_CHECK(rc==0,"queued small-query RoPE launch failed: ",rc);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("SmallQueryRopePrepare",submit);
    return true;
}
}
TORCH_LIBRARY_FRAGMENT(vllm_ascend,m) {
    m.def("small_query_draft_gather_queue(Tensor input_ids, Tensor positions, Tensor logits_indices, Tensor expanded_idx_mapping, Tensor expanded_local_pos, Tensor prefill_len) -> (Tensor, Tensor)");
    m.def("small_query_rope_prepare_queue(Tensor(a!) output, Tensor prefill, Tensor delta, Tensor mapping, Tensor starts, Tensor lengths, Tensor source, int out_stride, int req_stride, int axis_stride, int abi_version, int rows) -> bool");
}
TORCH_LIBRARY_IMPL(vllm_ascend,PrivateUse1,m) {
    m.impl("small_query_draft_gather_queue",&gather);
    m.impl("small_query_rope_prepare_queue",&rope);
}
