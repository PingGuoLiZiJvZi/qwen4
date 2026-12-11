# Qwen4Exp PLE 历史准备

`vllm_ascend/ops/triton/qwen4_exp/ngram_context.py::prepare_ngram_context`服务于AscendQwen4ExpModelState的非PCP输入准备。它将按request映射读取当前computed length、生成最近ngram_size-1个位置、gather历史token、负位置填EOS、清理未使用请求容量合为一次Vector kernel。保持GPU长度更新及rollback语义，不依赖CPU的滞后长度。

输入context是固定地址[capacity, context_width] INT32缓冲，request_indices为INT32/INT64映射，computed_lengths是GPU请求长度，history是二维INT32/INT64 token表。输出原地写context并返回同一tensor，其余输入不变。内维连续，允许外维有padding，所有输入在同一设备。0个live request也会将容量填EOS；0容量不启动kernel。PCP与dummy继续使用原路径。

kernel每block处理128个context元素，使用64位request/history地址，无效request和history位置在地址计算前转成范围内的安全索引，掩码决定这些行最终输出EOS。Ascend expandable-segments分配下，仅给负history位置附加load mask仍可能触发基址前未映射cache line的scalar GM访问；不能依赖mask单独保证地址安全。batch1只需一次小kernel，消除原Python组合的Index、Cast、Clamp、Where及拷贝和中间结果。grid仅由context容量决定，live request、width和stride为运行时标量；实际服务capacity固定。无主机读取、临时device张量或运行时JIT变体来源。

参考为上游Qwen4ExpModelState._prepare_ngram_context；整数结果要求逐元素精确相等。真实NPU测试包括空请求、单请求、请求重排、长度0/1/4K/8K、context宽度1/2/4、外维padding，以及NPUGraph replay后长度前进和rollback。回归还覆盖1M-token历史表、capacity=1/4/8首块空历史、padding行、长度0→1→4→0，以及没有live request的空历史。

```bash
PYTORCH_NPU_ALLOC_CONF=expandable_segments:True python3 -m pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_ngram_context.py
```

硬件依据：Ascend Vector执行地址/逐元素处理、Cube用于矩阵计算，见[官方基础架构](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_10_0008.html)。该算子通过减少launch与中间读写改善低有效计算强度的准备阶段；性能数字以本机实测记录为准。
