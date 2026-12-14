#include "acl/acl.h"
#include "aclrtlaunch_qwen4_commit.h"
#include "plan.h"
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

namespace {
// Drain the host submit queue, not the NPU. The next raw ACL launch must
// follow all state writes and the receipt event already submitted by PTA.
int64_t orderedStream(const at::Tensor& on_device) {
    auto stream = c10_npu::getCurrentNPUStream(on_device.get_device());
    return reinterpret_cast<int64_t>(stream.stream(true));
}

void commit(const at::Tensor& plan, const at::Tensor& error,
            int64_t batch, int64_t row, int64_t delta, int64_t len0, int64_t len1, int64_t req0, int64_t req1,
            const c10::optional<at::Tensor>& device_row, const c10::optional<at::Tensor>& emitted,
            const c10::optional<at::Tensor>& sampled, const c10::optional<at::Tensor>& staging,
            int64_t count, bool stage, bool alternate, bool defer) {
    TORCH_CHECK(batch == 1 || batch == 2, "Expected B1 or B2");
    if (staging) {
        TORCH_CHECK(staging->device() == plan.device() && staging->is_contiguous()
                    && staging->scalar_type() == at::kByte && staging->numel() >= STAGING_BYTES
                    && count >= 2 && count <= 4, "Invalid Mega staging allocation or prefix length");
    }
    if (stage) {
        TORCH_CHECK(staging && emitted && emitted->device() == plan.device() && emitted->is_contiguous()
                    && emitted->scalar_type() == at::kInt && emitted->numel() == batch * 4,
                    "Expected emitted IDs and a staging allocation");
    }
    const auto stream = c10_npu::getCurrentNPUStream(plan.get_device());
    // Resolve stream(false) inside the ordered PTA callback. Metadata writes,
    // the commit and the next reader of vLLM state stay on one stream.
    auto submit = [=]() -> int {
        int rc = ACLRT_LAUNCH_KERNEL(qwen4_commit)(40, stream.stream(false),
            static_cast<uint8_t*>(plan.data_ptr()), static_cast<uint8_t*>(error.data_ptr()),
            uint32_t(batch), uint32_t(row), uint32_t(delta), uint32_t(len0), uint32_t(len1), uint32_t(req0), uint32_t(req1),
            device_row ? static_cast<uint8_t*>(device_row->data_ptr()) : nullptr,
            emitted ? static_cast<uint8_t*>(emitted->data_ptr()) : nullptr,
            sampled ? static_cast<uint8_t*>(sampled->data_ptr()) : nullptr,
            staging ? static_cast<uint8_t*>(staging->data_ptr()) : nullptr,
            uint32_t(count), uint32_t(stage), uint32_t(alternate), uint32_t(defer));
        TORCH_CHECK(rc == 0, "Mega commit launch failed with status ", rc);
        return rc;
    };
    at_npu::native::OpCommand::RunOpApiV2("Qwen4MegaCommit", submit);
}
}

TORCH_LIBRARY(qwen4_transfer, m) {
    m.def("ordered_stream(Tensor on_device) -> int");
    m.def("commit(Tensor plan, Tensor(a!) error, int batch, int row, int delta, int len0, int len1, "
          "int req0, int req1, Tensor? device_row, Tensor? emitted, Tensor(b!)? sampled, "
          "Tensor(c!)? staging, int count, bool stage, bool alternate, bool defer) -> ()");
}
TORCH_LIBRARY_IMPL(qwen4_transfer, PrivateUse1, m) {
    m.impl("ordered_stream", &orderedStream);
    m.impl("commit", &commit);
}
