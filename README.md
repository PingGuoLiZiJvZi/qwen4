2026-12-12：B1 历史请求输出分叉已定位并修复：QSA selector 两组重叠 MTE3 写缺少完成屏障，造成有效 sparse ID 偶发被 -1 覆盖。补丁已部署；生产 4096+4096 请求输出与私有修复版完整 token-ID 哈希一致，服务保留运行。此前性能验收的 B1/B2/B4/B8 时延目标仍未达；依用户要求停止优化，不作全路径“无 bug”签署。详见[根因与验收](deployment/optimization/batch-no-mtp/r137-numerical-causality/b1-full-replay/run-006/B1-root-cause.md)。

本轮目标为 **关闭 MTP、BF16 TP2、并发上限64**，为 **1、2、4、8、16、24、32、48、64** 分别捕获独立 decode 图，并将区间内并发向上 pad 到最小档。完整步目标依次为 **7.14、8.31、10.56、14.68、21.63、27.18、31.64、38.24、42.79 ms**，包含图外准备、forward、LM head、采样及调度/输出间隙。

历史 2026-12-11 bundle-6／R137 测量（该容器已由上述正确性修复替换）：九档27/27组、199条主请求全部4096输入＋4096输出；容器 `92a5c6da056e`、缓存 `source-13988c3323cb31a1` 保持Running/health200。B1/2/4/8/16/24/32/48/64近4K完整步依次为 **7.513/9.791/11.841/15.015/20.564/24.418/27.207/33.050/37.744 ms**，时延未达目标档位为 [1, 2, 4, 8]；有效AI保守下界依次为 1.028353/1.636436/2.479593/3.731660/5.535155/6.650228/7.846433/9.446001/10.993960，AI未达参考档位为 [1, 2]。GDN双rank各30个实际owner、B1每步joint30且旧main/BA0；B2/B4保留自研unpermute40，B8原生40、自研0。配置和42个算子库保持；1..64向上padding及九档图逐rank证据齐全。相对R136全部输出逐token一致：False，首差如实保存。运行验收通过与性能全部达标是独立结论。本轮测量已封存；当时B1/2/4/8时延目标及B1整网数值疑点未解决。数值疑点现已按首页修复记录闭合；性能目标仍未全部达到，当前无继续优化作业。 完整结果见[最后一轮报告](deployment/optimization/r131-no-mtp-batch-graphs/bundle-6-final/full-result.md)。

历史 2026-12-11 bundle-5／R136 已完成九档27/27组：199条主请求均4096输入＋4096输出，并分别采集trace和物理HBM。该次测量容器 `9fba9cd0d6b3`、缓存 `source-c1175a711b310848`，收尾保留服务Running/health200，96份完整快照SHA匹配。B1/2/4/8/16/24/32/48/64近4K完整步为 **7.397/10.451/12.074/15.072/20.733/24.591/27.142/33.126/37.900 ms**；B16–64达标，B1/2/4/8仍未达到；连续有效HBM窗口的AI保守下界B1为1.018036、B2为1.635209，其余档过参考。原B1两卡约0.20GB差异来自不合格采样间隔，不能作为缓存收益；重算使用已有原始数据，不改变完整步时延。QSA整数尾链已在B2/4/8每步命中10次，B8 FD16每步命中1次；GDN21仍为0，保存的动态FX图在首次M=2048编译时排除了联合分支，修复已通过真实NPU局部合同，待集中部署，不能给它记本轮收益。B2本轮10.451ms含长尾和调用间停顿，B1 trace导出未覆盖其主热窗口；不能以另一次profile约9.59ms替代主成绩。完整表、阶段账本和数值边界见[本轮完整结果](deployment/optimization/r131-no-mtp-batch-graphs/bundle-5/full-result.md)。该次仍有目标未达，随后由bundle-6执行最后一轮。

历史 bundle-4／R135 已完成九档27/27组测量：每档4096＋4096及独立trace/HBM，完整请求共199条。该次容器 `14ff856c6551`、缓存 `source-ab9808de06d6569c`，收尾时Running/health200，42个安装文件SHA一致。B1/2/4/8/16/24/32/48/64近4K完整步为 **7.406/9.818/12.237/15.648/20.579/24.903/27.303/32.999/37.494 ms**；B16以上时延达标，B1/2/4/8仍需优化；AI保守下界B1为1.023924，B2以上过参考。六项候选四项真实命中：GDN21和整数尾链当时因准入条件错误未命中，不能将当前版本差值归因于它们。B8 Unpermute整网trace单项有负收益，已如实保留。功能、分解、缺口和数值边界见[本轮完整结果](deployment/optimization/r131-no-mtp-batch-graphs/bundle-4/full-result.md)。该容器已由bundle-5替换，保留结果作历史对照。

2026-12-11 bundle-3 已完成九档27/27组验收（每档4096＋4096及独立trace/HBM），该次容器 `d3ba0c0670da`、缓存 `source-139d56548b13b8eb` 已由bundle-4集中部署替换；以下为其保留实绩。B1/2/4/8/16/24/32/48/64近4K完整步为 **7.456/10.218/12.496/16.058/20.907/24.506/27.241/33.182/38.033 ms**；B16以上时延达标，B1/2/4/8仍待优化。有效AI保守下界B1为1.024534，B2以上均过参考。B2两卡起点偏斜已由约1ms降至几微秒，剩余主图约9.276ms仍需压缩。五项统一改动、每卡分解、实际1–64向上padding和数值边界见[本轮完整结果](deployment/optimization/r131-no-mtp-batch-graphs/bundle-3/full-result.md)。实机原生CANN已持续达到1.308TB/s物理HBM；SDK800GB/s不能作硬上限。

2026-12-11 九档版本 bundle-2 已完成全部27组验收：每档4096输入＋4096输出，并另采trace与物理HBM。该次测量容器 `ba984834b803`、源码缓存 `source-c0f0c3ebc6f814dd`，MTP关闭，九档独立图均已捕获，原生运行日志覆盖实际并发1–64且向上padding均正确。近4K完整步，B1/2/4/8/16/24/32/48/64分别为 **7.370/12.969/12.621/16.322/20.556/24.385/27.390/33.013/37.858 ms**；B16及以上达到时长目标，B1/2/4/8仍未达到。B1为135.686tps，实际命中独立图1；每卡HBM约3.83GB/token，有效AI保守下界1.027，仍低于1.05；B2以上AI均过参考值。B2较上版11.340ms退步，已保留并继续排查图外准备与rank偏斜。完整表、测量边界与未解决事项见[bundle-2完整结果](deployment/optimization/r131-no-mtp-batch-graphs/bundle-2/full-result.md)。

新增B1保留原单行算子；实际长度≤32768使用安全短域，超出时在dispatch前走完整1M generic/eager路径，B2以上保持原1M图。32769-token边界请求完成后已恢复图1短请求。跨版本及同版本不同阶段的输出ID存在差异，整网逐token一致性尚未验收。该版本已为bundle-3统一部署停止；其完整结果保留作本批对照。上一版B1 pad到B2的12.021ms只作历史过渡值，不是当前独立B1成绩。

历史正式最佳 r130 是 MTP K=2、batch1、4096＋4096 的227.212616tps；它的输出严格由同一32-token片段重复128次组成，不能用作真实聊天或本轮无MTP批处理的性能预期。历史结果见[r130记录](deployment/optimization/r130-mtp-k2-batched-prepare/结果.md)。

# Qwen4 部署、测试与性能分析

模型：`/home/apo/qwen4/Qwen4-35B-A3B-Uncensored`。按 `方案` 使用 BF16 权重、Engram、KV；TP=2，物理 NPU 10、11；ngram 表卸载到主机内存。

接口：`http://127.0.0.1:8000/v1`。容器名：`qwen4-bf16-tp2`。

2026-12-11 稳定性修复：修复了自研 n-gram 历史准备内核在 expandable segments 下对空历史/padding形成基址前地址的问题；设备真实首错为 `_prepare_ngram_context_kernel`，异步队列随后才在PLE conv报错。36项NPU回归、21220-token Anthropic请求、8并发、Claude Code/Codex实际读改跑工作流及4096＋4096已通过。当时验收配置为1M上下文上限、并发上限8、BF16 TP2和MTP K=2，固定负载热测221.317tps；这是本轮改为无MTP批处理之前的历史结果，详见[修复与验收记录](deployment/stability/20261211/调查记录.md)。


完整方案与证据汇总见 [吞吐优化方案与Profile报告](吞吐优化方案与Profile报告.md)：保留实现、两卡decode时间组成、有效计算强度/HBM/流水计数、失败方案和复现入口。报告主体为r31历史快照，后续记录单独链接；r130为历史单请求MTP结果，本轮目标是下述无MTP多batch完整decode步时长。

历史 r113 正式结果为 **r113：BF16 TP2、MTP K=2、batch1、4096输入＋4096输出，204.926tps，TTFT971.2ms**，固定冷1热1、冷请求排除，较r108提高4.312%；prompt及冷热4096输出ID全同r01。K2共1408轮，平均推进2.90838token/轮，两个草稿位置累计接受率100.000%、90.838%。目标250tps尚未达到。合入M3 selection尾/prepare、provider-owned原生GBSA、原GMM sparse2描述及shared expert gate尾融合；各项整网收益未单独分离。详见[r113合批记录](deployment/optimization/r113-mtp-k2-native-fusions-batch/说明.md)及[正式结果](deployment/optimization/r113-mtp-k2-native-fusions-batch/result-summary.json)。

历史 r113 唯一窗口：6周期、18实际输出，AIC/AIV并集4.227/4.221ms/token（含通信与内部等待），显式peer约0.441/0.436ms/轮仍未隐藏。配对投影强度HC down/up约2.408/2.940、GMM约1.407FLOPs/可见GM B，无低于1的当前投影样本；GM含L2，物理HBM未计。详见[r113时间组成](deployment/optimization/r113-mtp-k2-native-fusions-batch/phase-attribution.md)。

上版r108唯一联合时间线/MemoryAccess窗口：5完整周期、15实际输出，AIC/AIV并集4.743/4.744ms/token（含通信/内部等待），显式peer约0.435–0.437ms/轮仍未隐藏；末draft→下一target约0.396ms、主机提前提交。可见GM约6.82GB/轮，物理HBM未计。详见[r108时间组成](deployment/optimization/r108-mtp-k2-hc-sampling-batch/phase-attribution.md)。

上次正式 **r102：MTP K=2**，目标是 **4096输入/4096输出、batch1达到210tps**。本批唯一启动后固定冷1热1，正式热请求 **180.115tps、TTFT962.4ms**；原生K2共1409次verify，平均 **2.9063token/轮**，两个草稿位置的累计接受率为 **100.000%、90.632%**。prompt及冷/热4096输出ID全同r01。本批合入完整target metadata准备图和M3原生投影；正式计时不能拆出两项单独收益。210tps/计算5ms及其余开销隐藏的整体目标仍待完成，详见[r102记录](deployment/optimization/r102-mtp-k2-full-prepare-batch/说明.md)、[正式结果](deployment/optimization/r102-mtp-k2-full-prepare-batch/result-summary.json)和[STATUS](deployment/optimization/STATUS.md)。

上次r102唯一8步窗口确认完整metadata图、embedding图各重放8次，每target有30个M3原生投影。6个稳态周期实际17输出token，AIC/AIV引擎并集5.207/5.264ms/token；它包含通信及内部等待。末draft到下一target约0.363ms，主机已提前提交，尚不能声称其它开销全隐藏。详见[r102时间组成](deployment/optimization/r102-mtp-k2-full-prepare-batch/phase-attribution.md)。

此前K3的r96正式114.739tps、平均接受3.0177token/轮、67.26%合计接受率是历史；八步时间线确认所有模型图完整replay，但末draft到下一target约9ms无设备任务覆盖，具体主机原因待K1联合窗口收窄。用户已停止K3专属方向，见[r96历史记录](deployment/optimization/r96-mtp-k3/说明.md)。

此前未启用MTP的r90正式冷1热1为136.198tps、TTFT896.8ms，4K窗口设备计算约6.58ms/token；它仍是非MTP历史基线，不能当成当前MTP成绩。六项改动和profile见[r90完整结果](deployment/optimization/r90-decode-pipeline-batch/结果.md)。目录另有20261210T135455的三热请求记录138.857tps，属于不同请求轮数的已有观测。


历史 r99 MemoryAccess K2窗口：原GMM已复用专家权重，复合域投影强度约1.531FLOPs/GM B，已可见GM读写约6.87GB/轮；目标任务L2命中率无有效数据，不能称物理HBM计数。详见[r103硬件账本](deployment/optimization/r103-m3-hc-moe-structure/模型与结论.md)。r52/r59的0.983396FLOPs/GM B仅为更早单token历史，见[r59](deployment/optimization/r59-current-intensity/当前强度与选择.md)。

## B8 FD16 候选（默认关闭）

`additional_config.enable_b8_gbsa_fd16` 默认 `false`。该候选只适用关闭 MTP 的 BF16、TP2、PCP/DCP/DP/PP=1、普通 physical B8 q1 准备图，复用原 CANN GBSA consumer；B1/B2/B4、M3、prefill 及不支持的配置保留原路径。它替换共享 metadata signature 原有的一次持久 copy，十层不重复生产调度。

保留 1M 上下文和 8195 列原页表，主机不把实际长度限制为 4K。每次图重放在设备核验原签名、counts=512、2048≤实际长度≤1048576、cu_q=[0..8] 和原 FD-off 调度；短请求、padding、不匹配签名均逐字复制原 metadata。持久 KV 布局、原 producer 的身份和所有权不变；临时 FD workspace 继续使用原来的 partial O/LSE dtype、stride 和容量24，启用时写16个 partial 并由原 combine 归约。

该候选改变 FD softmax 归约次序，不承诺 bitwise 一致。隔离的原 producer→准备→10层完整链五组配对平均节省0.211895ms，BF16输出最大绝对误差0.000244141、最大归一化RMSE0.002209；R136统一测量中B8完整步15.071680ms，较R135减少0.576676ms；双rank每步重写器1次、原consumer10次。GBSA任务和分别减少约0.269/0.260ms，另有整数尾链等同期变化，不能将完整步差值全部归因于FD16；整网逐token一致性没有验收。B2/B4隔离实验不安装。详细证据及候选补丁见 [B8 FD16 集成包](deployment/optimization/batch-no-mtp/gbsa-independent-batch-model/fixed-20-20-16/integration/README.md)。

合入源码后，`./qwen4.sh rebuild --jobs 2` 会通过现有构建流程安装 `libqwen4_batch_fd_schedule.so` 并核验稳定 C 符号；该入口会停止服务；bundle-5已统一安装该候选，后续单独重编译并非当前服务运行所必需。开发模式可在 `config.env` 的开发模式 `ADDITIONAL_CONFIG` 中加入 `"enable_b8_gbsa_fd16":true`，使用新的源码/DSO缓存身份；默认配置不会启用。

## 命令入口

在 `/home/apo/qwen4` 下运行：

```bash
./qwen4.sh source          # 从固定镜像导出源码；已有源码时拒绝覆盖
./qwen4.sh start           # 创建并启动镜像基线容器
./qwen4.sh dev             # 创建开发容器，加载当前目录 src/ 下的源码
./qwen4.sh logs            # 持续查看日志；Ctrl+C 只退出查看
./qwen4.sh status          # 查看容器状态和退出码
./qwen4.sh stop            # 停止服务、释放 NPU，保留容器和文件
./qwen4.sh remove          # 删除已停止的容器，保留模型、源码和结果
./qwen4.sh shell           # 进入运行中的容器进行调试
./qwen4.sh rebuild         # 重编译 AscendC/C++ 算子；成功后恢复原来运行的服务为开发模式
./qwen4.sh trace collect --help # DFlash训练特征采集：独立teacher，显式开启
./qwen4.sh chat            # 终端多轮对话，每轮显示TTFT/TPS，不保存记录
./qwen4.sh test            # 固定 1 遍冷启动预热 + 1 遍热请求，仅统计热请求
./qwen4.sh test 3          # 固定 1 遍冷启动预热 + 3 遍串行热请求
./qwen4.sh batch           # 无MTP，9档并发的4096输入＋4096输出批处理测试
./qwen4.sh batch --plan    # 只查看批处理测试计划，不发送请求
./qwen4.sh profile start   # 为后续请求启用采集，按配置跳过/限制 step 数
./qwen4.sh profile stop    # 停止采集并导出时间线
./qwen4.sh profile decode  # 自动短预热、基准测量、稳定 decode 采集及解析
./qwen4.sh profile memory  # 短请求decode期间采集两卡HBM/LLC系统计数
./qwen4.sh profile python  # decode首token后采集两worker的Python栈，默认2秒，无需重启
```

`start`、`dev` 都会创建容器；已有同名容器时需要先 `stop`、`remove`，再选择启动方式。基线和开发模式共用 NPU 10、11，不能同时运行。纯 Python 改动通常需要重启服务；编译算子修改需要重新编译。

启动入口会在`config.env`的编译缓存目录下自动选择子目录：`dev`按两份Python包源码、Ascend包顶层本地算子`.so`及启动配置的内容生成指纹，`start`按实际镜像ID及启动配置生成指纹。源码、这些本地库或配置变化会使用新的编译缓存，未改变时复用；基线与开发图缓存互不混用。这样可避免重编译后继续读出旧执行图。

## DFlash 训练 trace

完整训练与部署规划见 [Qwen4-DFlash训练全流程方案](Qwen4-DFlash训练全流程方案.md)：当前采集器验收、HC 适配、数据与容量预算、Ascend 训练、导出部署及分阶段验收。文中明确区分已有能力与拟开发项。

采集器已添加独立入口 `./qwen4.sh trace collect/replay/verify`，默认关闭，正常聊天不落盘。它生成真实 teacher 回答后按精确 token 回放，导出指定层物化后的 HC、最终 head 输入、mask、位置及版本指纹；采用独立卡和容器，不重启在线服务。用法、字段契约、存储预算和训练读取示例见 [采集器说明](deployment/dflash_trace/README.md)。 已通过46项CPU回归及真实双卡采集验收（2条、398 tokens、4个chunk），包含HC边界、head回读和跨chunk监督检查；在线服务未重启。详见 [采集验收记录](deployment/dflash_trace/validation/README.md)。

```bash
./qwen4.sh trace collect --devices 8,9 --input prompts.jsonl --output deployment/traces/train-v1
./qwen4.sh trace verify --output deployment/traces/train-v1
```

## 配置与修改入口

| 内容 | 文件 |
|---|---|
| 上下文、并发、profiler 配置 | `config.env` |
| MTP开关、图档位、上下文和并发上限 | `config.env` |
| 模型启动参数与 BF16/TP/Engram 设置 | `deployment/serve.sh` |
| 容器、设备、端口和目录挂载 | `deployment/start.sh` |
| 性能测试实际输入/输出长度 | `deployment/benchmark.py` 顶部 `INPUT_TOKENS`、`OUTPUT_TOKENS` |
| vLLM 模型和调度实现 | `src/vllm/` |
| Ascend 后端和算子实现 | `src/vllm-ascend/` |
| 镜像摘要和源码版本 | `deployment/versions.json` |
| 镜像与宿主直接安装方式评估 | `deployment/方式评估.md` |

源码已从镜像导出，保留 Git 信息；可用 `git -C src/vllm status`、`git -C src/vllm-ascend status` 查看修改。

常用优化位置：

- `src/vllm-ascend/vllm_ascend/models/qwen4_exp/model.py`：Ascend 模型适配。
- `src/vllm-ascend/vllm_ascend/models/qwen4_exp/qsa.py`：QSA 注意力。
- `src/vllm-ascend/vllm_ascend/models/qwen4_exp/ple_embedding.py`：Engram/PLE 主机表及访问。
- `src/vllm-ascend/vllm_ascend/ops/triton/qwen4_exp/`：Qwen4 Triton 算子。
- `src/vllm-ascend/csrc/direct_expert_gemv/`：单token原生Cube专家GEMV；`enable_cube_moe`默认关闭，当前dev开启，沿用`./qwen4.sh rebuild`编译。Python入口为`vllm_ascend/ops/direct_expert_gemv.py`。
- `src/vllm-ascend/vllm_ascend/ops/linear.py`：dense权重加载布局；`bf16_dense_nz_shapes`默认空，当前dev选择`[[2048,2048],[256,2048],[2048,640],[2048,6144]]`（输入宽度、输出宽度）。不改变三维MoE布局；修改配置后重新创建dev容器。
- `src/vllm-ascend/csrc/single_token_balanced_dense_gemv/`：BF16 单行 2048→6144 的20核 K96原生投影；typed `enable_single_token_balanced_dense_gemv` 默认关闭，复用加载期唯一NZ权重。其他形状和prefill仍走现有路径；`./rebuild.sh --jobs 4` 构建并校验独立库符号，按该入口原语义操作服务。
- `src/vllm-ascend/csrc/small_query_dense_gemm/`：已验证 BF16 M=2/3/4、2048→6144 的原生投影；typed `enable_small_query_dense_gemm` 默认关闭，复用加载期唯一NZ，无额外权重副本。M1与其他行数/形状/布局沿原分发；独立库 `libdense_small_query.so`，`./rebuild.sh --jobs 4` 构建并校验导出。
- `src/vllm-ascend/vllm_ascend/worker/v2/`：Ascend 模型执行。

## test：测试次数和统计口径

`./test.sh [热请求次数]` 等同 `./qwen4.sh test [热请求次数]`。参数必须是正整数，无参数时为 1。

每次启动测试都先发送固定 1 个冷启动预热请求，不计入汇总；然后串行发送指定次数的热请求，batch=1、n=1。这里的“冷启动”是首个预热请求，不会重启模型容器。

当前代码中的实际长度是 **4096 输入 token、4096 输出 token**。输入经服务端 tokenizer 编码后精确截取；输出通过 `min_tokens`、`max_tokens`、`ignore_eos` 强制到指定长度，并校验服务端 usage 和流式 token ID 数量。修改长度请编辑 `deployment/benchmark.py` 顶部常量；终端会显示实际长度。

每遍请求使用独立 cache salt，防止命中前一遍 prefix cache，确保热请求仍执行完整 prefill。测试期间应避免其他请求，以保持实际 batch=1。

统计只使用热请求：

- **prefill 平均 TTFT**：各热请求从客户端发出到收到首个生成 token 的时间的算术平均，包含 prefill、调度和本机传输。
- **decode 吞吐**：`sum(输出 token 数 - 1) / sum(末 token 到达时间 - 首 token 到达时间)`，单位 tokens/s。
- JSON 同时保存逐遍吞吐的算术平均，以便比较。

MTP由`config.env`中的`MTP_TOKENS`控制，默认`0`：启动时省略`--speculative-config`，每请求每步生成1个主模型token。设为`2`可在下一次创建服务时恢复K2，并启用详细speculative指标；启动脚本会继承该值，编译缓存也包含该值的指纹。K2时一轮最多推进3 tokens，SSE事件数不能当接受轮数；本轮批处理验收要求MTP保持关闭。

`config.env`配置decode请求网格`[1,2,4,8,16,24,32,48,64]`和最大64个decode tokens，不混用deprecated的`cudagraph_capture_sizes`。关闭MTP时每请求1个query token；例如并发3→图4、并发17→图24、并发49→图64，padding行不得写入有效请求的KV／GDN状态。LM head与采样目前位于forward图外，完整decode步计时必须包含它们。本轮无MTP配置复用现有开关：`enable_embedding_graph`启动时捕获八档embedding准备子图；`enable_small_query_metadata_graph`同时捕获八档QSA原生元数据和RoPE行查表子图，运行期只重放，设备长度、位置、页表和padding仍逐步更新。子图不包括MRoPE轴生成、QSA lengths builder、PLE或GDN准备；这些成本仍计入完整步。每档用固定输出storage，新增模型存储变化时应重新加载。`enable_small_query_hc_nz`在batch2/3/4/8使用已验证NZ分解，batch16及以上保留原生融合。`enable_small_query_sparse_expert_groups`覆盖batch2/3/4；`enable_small_query_shared_gate_tail`覆盖batch2/3/4/8，复用原AscendC device binary与新增稳定C host接口。上述扩展已经集中合入，九档完整测试已完成；剩余小batch性能差距见顶部结果。以下K2单request路径属于历史MTP实现：`enable_small_query_embedding_graph`同样默认关闭、本任务dev开启，将固定三位置target文本embedding及TP SUM作为准备图重放，每轮动态token IDs经独立staging写入；draft embedding保持原模型图内路径。`enable_speculative_metadata_graph`默认关闭、本批dev开启，当前只接纳固定K2 target M3；每轮staging当前request mapping，原accepted/state/page/slot更新留在完整准备图内。`enable_small_query_dense_gemm`默认关闭、本任务dev开启，当前覆盖已局部实测通过的M2/3/4投影。旧单tokenRoPE marker分析不适用于MTP周期。

结果保存到 `deployment/benchmarks/*.json`。`cold_run` 保存预热请求，`runs` 保存热请求，`summary` 汇总热请求；包含逐 chunk 到达时间和实际 token 数。按 Ctrl+C 会中断测试，保存未完成状态，不会停止模型服务。

## batch：无MTP多并发测试

服务按当前`config.env`就绪后，运行`./qwen4.sh batch`，默认依次测试1、2、4、8、16、24、32、48、64并发，每请求4096输入和4096输出。每个请求使用不同的确定性非重复输入与独立cache salt；记录逐请求TTFT/TPS、所有请求共同decode的窗口及实际上下文范围。仅约4K窗口用于对照本轮目标，全长平均跨越4K—8K，单独报告。

```bash
./qwen4.sh batch --plan
./qwen4.sh batch --batch-sizes 1,2,4,8,16,24,32,48,64 --runs 1
./qwen4.sh batch --batch-sizes 3,5,9,17,25,33,49,63 --runs 1
# 九档完整基线；每档另做独立的512输出trace与物理HBM采集
./qwen4.sh batch --runs 1 --profile --profile-output-tokens 512 --hardware-hbm \
  --output-dir deployment/batch_decode/results/new-nine-grid
```

默认本机入口可以直接运行：若`/server_info`返回404，脚本只读核验当前`qwen4-bf16-tp2`的容器ID、StartedAt、PID、运行状态及API端口映射，再从该次启动的真实EngineCore配置、启动参数、各TP rank图捕获完成日志和`/v1/models`生成本轮`service-config-evidence.json`。容器在核验期间变化、端口不对应或证据不全时会拒绝测试。不会使用`config.env`推断线上配置；容器重建后自动生成新证据。容器名称不同时可用`--service-container`指定。远程URL不自动套用本机配置，须提供真实`/server_info`或带精确`base_url`的`--service-config-evidence`；显式文件也必须通过当前容器身份校验。

上述含采集的入口逐档串行运行，共9个4096+4096基线、9个512输出trace请求组和9个512输出HBM请求组。`client-results.json`持续保存逐请求结果，`*-hbm/`保存原始HBM采集与匹配token/step窗口；trace位于现有`deployment/profiles/trace/`中，按case key对应。含采集的吞吐不并入完整基线。

脚本连接现有服务，校验MTP已关闭、并发容量和图档位；不创建或重启容器。配置里的预期pad映射不代表实际命中图，验收还需配对`--cudagraph-metrics`日志。`QWEN4_GRAPH_METRICS`与`QWEN4_ITERATION_TIMING`在`config.env`中控制图命中统计和完整worker步计时；后者打开逐步聚合计数。首轮基线因上游CUDA-only gate未启用NPU事件，完整步采用公共decode窗口的客户端步进，并以独立trace分解；该gate已在本轮集中修复，后续worker非阻塞事件覆盖execute_model到sample_tokens，客户端完整步仍另外包含调度/输出间隙。逐步日志不记录对话内容。

`deployment/batch_decode/analyze.py`可离线读取client结果、服务日志和已有profile，分别报告完整步与forward图；物理HBM字节、可见GM字节、数学工作估算分开，不把padding执行FLOPs算成有效模型工作。完整使用方式与结果见[r131记录](deployment/optimization/r131-no-mtp-batch-graphs/README.md)。

## chat：终端对话

服务启动就绪后运行 `./qwen4.sh chat`，输入一行并回车即可流式对话。客户端连接现有服务，不启动或重启容器。多轮上下文仅保存在进程内存；`/clear` 清空上下文，`/exit`、Ctrl+D 或 Ctrl+C 退出（生成中 Ctrl+C 同样退出）。请求失败或中断的轮次不加入上下文。

```bash
./qwen4.sh chat
./qwen4.sh chat --max-tokens 8192 --temperature 0.6
```

默认每轮最多4096输出token、temperature=0.6；正常EOS会结束生成。`test`使用temperature=0，若需对齐采样条件可运行`./qwen4.sh chat --temperature 0`，但输入内容、上下文长度及输出仍与固定基准不同，不能保证相同接受率或吞吐。可用 `--base-url http://127.0.0.1:8000/v1` 和 `--model` 指定服务及模型。思考内容以 `<think>` 显示，后续上下文保留用户输入和最终回答。

每轮显示客户端TTFT（发出请求至首个生成token到达）、decode TPS及实际输入/输出token数；服务返回时另显示MTP K、平均推进量（含主模型token）、draft接受率和verify轮数。启动时显示实际temperature。按服务返回的真实token IDs计数，包含思考和控制token；TPS为首批到达后新增token数除以末批与首批的到达时间差，MTP一个事件中的多个token均计数，角色/空事件不计。只有一个token批次时显示N/A；缺失完整token IDs/usage时说明统计不可用，不以字符数估算。正常首批为1 token时与test的decode口径一致。多轮允许服务复用prefix cache，TTFT不能直接与固定长度test比较。

客户端不保存对话、统计、token IDs或结果文件，也不使用输入历史文件；服务端现有的访问日志和缓存策略仍由服务配置控制。

## profile：固定配置与采集入口

`config.env` 的 `PROFILER_CONFIG` 是固定配置，当前设置如下：

```bash
PROFILER_CONFIG='{"profiler":"torch","torch_profiler_dir":"/deployment/profiles/trace","torch_profiler_with_stack":false,"ignore_frontend":true,"delay_iterations":4,"max_iterations":8}'
```

服务启动后提供 `/start_profile`、`/stop_profile` 接口；没有调用 start 时不采集。默认跳过 4 个 worker step，再采集 8 个 step，随后自动停止；手动 stop 也可提前停止。

正常开始/停止采集无需重启。修改 `PROFILER_CONFIG` 后，需要重新创建服务容器才能应用新配置。将其设为空字符串，可在下次启动时禁用采集能力。

`./qwen4.sh profile decode` 调用 `deployment/profile_decode.py`：默认 4096 输入，先做 32 输出预热、64 输出未采集基准，随后采集 8 个稳定 decode step。该入口的负载独立于 `test`。

```bash
./qwen4.sh profile decode --metric MemoryAccess --l2-cache  # 约4K上下文的访存计数
./qwen4.sh profile decode --metric Memory                    # 访存带宽计数（本机该列尚未校准）
./qwen4.sh profile decode --metric MemoryAccess --l2-cache --decode-offset 2048  # 同一4K prompt生成到约6K
./qwen4.sh profile decode --metric MemoryAccess --l2-cache --decode-offset 4080  # 接近8K
```

`--device-only --metric AiCoreNone`仅采设备时间线，省去CPU活动和AiC PMU采集，用于减少观测扰动（仍应与未采样吞吐对照）。`--input-tokens` 默认4096，`--steps` 默认8，`--decode-offset` 默认0。offset表示采集前生成多少个decode token；不是增加prompt长度。每次请求独立cache salt、串行batch=1。计数器通过已有 `/start_profile` 的 `profiler_kwargs` 传递（`aic_metrics`枚举名、`l2_cache`布尔值），每个session独立前缀，切换这些采集参数无需重启。旧镜像基线未包含这项源码扩展；请使用开发模式。

`decode` 完成后自动在运行容器中离线解析。可用 `./qwen4.sh profile analyse [前缀]` 重解析；不指定前缀时读取最新采集的manifest。

`./qwen4.sh profile memory --seconds 2`使用运行容器中的`msprof`采集逻辑卡0/1（物理10/11）的系统级HBM/LLC计数，100Hz，默认2秒，允许1–5秒。先短预热，再发送4096输入的单请求，收到首token后启动采集；输出长度为`max(512, (seconds+1)*256)`，不跑4096输出全长测试。等待其他profile结束后运行。结果在`deployment/profiles/memory-*/`，含collector日志、客户端token墙钟时间和工具自动解析数据；分析时只取落在实际decode区间内的样本，不能把请求计时当未采样吞吐。

`./qwen4.sh profile python --seconds 2`默认只发送一次固定4096输入/4096输出请求，跳过额外预热；累计收到2048个输出token后，对两个运行中的TP worker做250Hz、含idle线程的非阻塞Python栈采样，无需重启。默认直接读取r01参考JSON的4096个prompt token IDs，不再重新tokenize。参数：`--output-tokens`默认4096、`--warmup-tokens`默认0（0表示跳过，可显式指定一次额外预热）、`--after-token`默认2048（须满足`1 <= after-token < output-tokens`）、`--rate`默认250、`--seconds`默认2且允许1–5秒；`--reference`可指定含同样4096个prompt IDs的JSON。不与NPU profiler并发。

工具固定为py-spy 0.4.1，首次安装：`python3 -m pip install --target deployment/tools/python-profile -r deployment/tools/python-profile-requirements.txt`。结果在`deployment/profiles/python-*/`，含两worker的speedscope JSON、日志、客户端token时间和自动生成的`python-summary.json`。`client-results.json`还保存每个worker主线程在collector启动前及结束时的只读`/proc/PID/schedstat`快照和runtime/runqueue-wait/timeslices差值；后台线程在采样进程结束时读取，不等4096输出结束。该窗口包含collector启动/退出开销，runqueue wait仅表示可运行但未获CPU的等待，不能单独证明GC，也不包含所有阻塞等待。

本机ARM工具仅采Python栈；非阻塞读取失败的样本会丢弃，汇总只统计有效主线程样本，不能把比例当CPU/设备绝对时间，也不能累加嵌套inclusive占比。请求计时受采样影响，不作为正常吞吐。

采集后自动调用`deployment/analyze_hbm.py`，按每卡所有HBM通道积分并输出`hbm-summary.json`，修剪采样边界，只统计实际decode区间。首次约4K上下文实测每卡3.868/3.857GB/token，整个decode窗口平均约303GB/s；有效数学FLOPs分子仍是估算，尚未严格证明1.05FLOPs/B。

产物：
- `deployment/profiles/<UTC时间>/client-results.json`：参数、未采集基准和采集请求的客户端计时。
- `deployment/profiles/trace/`：各 TP rank 的 Ascend profiler 原始数据、算子统计和时间线。

采集过程可能增加请求耗时，应使用未采集基准衡量实际吞吐，用时间线定位瓶颈。

首次LI参数诊断由`config.env`的`QWEN4_LI_METADATA_DIAGNOSTIC`控制，默认0，当前dev分支为1；下次正常创建容器时生效。每rank至多首单token准备和首prefill两份小数组/descriptor，采值会同步producer并可能改变race，不能当修复。热请求前已取完后不继续复制；详见[r84诊断边界](deployment/optimization/r84-gdn-dense-diagnostic/结果.md)。

## rebuild：一键重编译

`./rebuild.sh` 等同 `./qwen4.sh rebuild`，默认 8 个编译任务。可用 `./rebuild.sh --jobs 16` 调整；`--no-restart` 表示只编译、不恢复服务。

脚本会先停止本任务的运行服务，在匹配镜像内编译 `src/vllm-ascend`，保持依赖版本；成功后将原来运行的服务恢复为开发模式。失败时保持服务停止，日志在 `deployment/rebuild-*.log`。

该入口编译 vllm-ascend 自带的 AscendC/C++ 扩展；Triton Python 算子修改后重启服务，由 JIT 按源码生成缓存。CANN 自带算子包不在该源码树中。完整重编译入口尚未实跑验收；导出源码附带的旧 CMake 缓存路径仍需处理。

本机旧CANN构建工具已复现“同一源文件多个kernel入口的metadata编号重复”问题，会使声明的MIX比例与实际启动不符。新增实验kernel按每入口一个源文件编译；构建后可用[r57 CPU ELF审计](deployment/optimization/r57-gdn-c1v1-control/SDK多入口metadata问题.md)核对函数符号与metadata，性能归因再以实际profile核数为准。不要以源码声明或编译成功代替实际执行比例。

本次 decode 分析见 [性能分析报告](deployment/profiles/分析报告.md)。已经解析的数据可通过 `python3 deployment/analyze_decode_profile.py` 重新汇总；该命令不发送推理请求。

历史r130优化目标为 **MTP K=2、4096-in/4096-out、batch=1、decode 250 tokens/s**（已由本轮无MTP批处理目标替代）：设备计算预算按最终输出token归一化为5ms/token，传输、同步等其他开销目标全部隐藏，target/draft每轮成本单列；不能除以固定4替代实际接受数。TTFT只记录观测值。最近`FULL_DECODE_ONLY`图配置的实际覆盖范围见r102时间线；下文r01起各轮200tps等描述均为当时历史目标/结果。

首轮图执行优化已通过真实权重生成及 128-token greedy 与 eager 精确比对。4096/4096、batch=1、固定冷1热1的热请求实测 decode **51.446 tokens/s**，TTFT **866.28 ms**；结果见 `deployment/benchmarks/20261209T105827.163829Z.json`。目标 200 tokens/s / 88 ms 尚未达到，进度与后续热点见 `deployment/optimization/STATUS.md`。

启动脚本将 Triton 编译缓存固定到 `deployment/cache/triton`（容器内 `/root/.cache/triton`），供后续容器重建复用，避免每轮丢失容器内默认 `~/.triton/cache`。

`config.env` 的 `ADDITIONAL_CONFIG` 已接入启动入口。r03 正在验证静态 kernel 和 Super Kernel（`ascend_compilation_config`），不代表已通过性能验收。r02 HC runtime 全长输出与 r01 的4096个token完全一致，但端到端50.321tps未超过r01最佳51.446tps。

r03静态kernel/SuperKernel完整4096/4096实测51.217tps、TTFT929.49ms，输出与r01全长一致；设备计算降至约11.3ms/token，仍未超过r01端到端最佳成绩。

4K/6K/8K decode访存计数与算术强度口径见 [r04核查记录](deployment/optimization/r04-counters/汇总.md)。三窗口主存读写均约3.99GB/token/rank；设备计算约11.1ms/token，当前大矩阵/MoE以外仍有约4.9ms设备计算，且整网约19.5ms/token。1.05 FLOPs/B参考点按约4K上下文核查，未宣称已经严格验证。CPU绑核对照未证明提速；当前服务维持未绑核，`ADDITIONAL_CONFIG`下次启动显式关闭`enable_cpu_binding`。

[TTFT优化备忘](deployment/optimization/TTFT_NOTES.md)记录padding与有效FLOPs的区别，供后续prefill优化核查；执行FLOP计数提高不等于有效吞吐提升。

profile结果现在保存prompt及输出token IDs，供不同PMU计数组的确定性replay精确配对。`ArithmeticUtilization`的执行计数包含padding/tile工作，不能直接当有效模型FLOPs。真实配对结果见`deployment/optimization/r05-actual-intensity/summary.json`。

r05已加入单token HC残差合并+归一化融合，以及一次kernel完成ngram历史准备。43项单测及23项NPU测试通过。完整4096/4096冷1热1实测 **51.854 tokens/s、TTFT884.41ms**，4096输出ID与r01完全相同；单次较r01高0.79%，短测55tps未在长测保持。设备计算约10.5ms/token，图外metadata准备附近仍有明显间隙；200tps/88ms目标尚未达到。详见`deployment/optimization/r05-hc-combine/full-test-summary.json`及STATUS.md。

隔离算子实验入口为`deployment/optimization/run-ops.sh`，只使用本任务10/11设备，需先停止本任务服务释放设备，运行后按dev入口恢复；请勿与服务测试并发。此入口用于算子实验，不代替正式test。

开发源码的单请求FULL decode已接入QSA metadata准备图缓存（r06候选）：原生LI/GBSA按当前设备长度运行，减少每token Python逐算子提交；输入地址或布局变化会重捕获，其他布局保留原路径。独立准备微基准约1.3ms→0.115ms；4096/256短测59.44tps、TTFT841.18ms，输出与基线相同。尚未对该候选跑4096输出长测，不能当成最终验收吞吐。

r07移除QSA indexer强制Torch元数据路径，复用上游融合Triton kernel（Ascend下CUDA PDL分支被编译剪除）；单token RMSNorm+RoPE同时直接索引位置，消除外部clamp/gather。4096/256热短测 **69.37tps**、TTFT880.71ms，256输出ID与基线全部相同；同长度较r06高约16.7%。8步设备采样内部步间隔约14.85ms，计算约9.8–10.0ms、collective约3.6–3.9ms、未覆盖间隙约1.0–1.4ms，各rank分别统计。未跑新的4096输出长测，最后完整结果仍为r05的51.854tps。详见[本轮记录](deployment/optimization/r07-qsa-indexer/结果.md)。

r08将`config.env`的`HCCL_OP_EXPANSION_MODE`设为`HOST_TS`，启动脚本永久传递该官方HCCL参数；修改后需重建容器生效。同机两卡4KB图内通信加缩放微测约18us，原AIV约46us。4096/256热短测 **78.56tps**、TTFT903.70ms，256输出ID与基线全部一致，较r07提高13.3%；尚未重跑4096输出长测。当前shared-expert多流仍关闭，下一组单独比较。详见[通信核查](deployment/optimization/r08-overlap/通信核查.md)及`result-summary.json`。

r09让固定缓冲区QSA后端省略空图参数更新及其update-stream等待，其他后端默认保留原流程。三项针对性单测通过；4096/256热短测 **83.69tps**、TTFT810.98ms，全部输出与基线一致。采样内部间隔约12.72–12.80ms，设备计算约9.9–10.0ms，仍无计算/通信重叠。另已验证CANN跨进程P2P映射与Vector核读取，但尚未实现或启用自定义all-reduce。详见[当前候选说明](deployment/optimization/r09-fixed-replay/实现说明.md)及`result-summary.json`。最后完整4096/4096结果仍为r05的51.854tps，200tps/88ms目标未达。

r10将单row BF16的MoE尾部相加换为单Vector程序，保留其他形状/布局的Foreach回退。真实采样确认40次旧Foreach全部消失，新kernel合计约0.043ms/token，原来约0.49ms；设备计算约9.5ms/token。5项NPU测试通过，4096/256热短测84.59tps、TTFT841.76ms、全部输出ID一致，但与上一轮的短测差异较小，未证明稳定整网提速。当前使用独立`compile-r10-moe-tail`缓存；首次复用旧内层缓存未生效的结果已单独记录并排除。详见[本轮记录](deployment/optimization/r10-moe-tail/结果.md)。未做新的全长测试。


r11的shared-expert多流对照形成约0.52–0.55ms计算重叠，但计算/collective重叠仍为0，未证明端到端收益，已关闭。恢复对照后4096/256短测约73.97tps；设备计算仍约9.5ms，下降主要体现为图外准备及跨rank等待，不能把历史84.59tps当当前稳定性能。r12关闭TorchNPU提交队列为73.46tps，没有收益，恢复默认`TASK_QUEUE_ENABLE=1`。启动入口支持该官方bootstrap参数，需要在导入TorchNPU前设置；正常使用保持默认。

r13新增默认关闭的`ADDITIONAL_CONFIG.enable_peer_all_reduce`，用于同机TP=2、连续BF16小张量的无量化SUM（最多8192元素）。基于CANN IPC内存和发布/读完两次Notify握手，不使用缓存标志软件轮询；其他payload保持原路径。默认提交队列下4KB独立图微测约6.3–6.6us，对照HCCL约17.5us；7/2048/8192元素随机输入、更新后图重放均与HCCL精确一致。整网4096/256热短测78.43tps、TTFT856.48ms，全部输出一致；独立64输出基准80.28tps。4步采样确认每token的82次all-reduce均被替换；合并设备Notify等待后，两卡计算约9.68/9.55ms、通信约1.70/0.68ms、其余未覆盖间隙约1.33/2.47ms，仍几乎没有计算/通信重叠。未超过历史短测峰值84.59，未做新全长验收。当前dev显式开启该候选；config.env在镜像模式不添加源码专属字段，以兼容固定镜像schema。开关需重建服务生效，且不支持独立并发流上的collective调用；见[本轮记录](deployment/optimization/r13-peer-notify/结果.md)。


r14新增默认关闭的`ADDITIONAL_CONFIG.enable_small_batch_gmm`，只选择无bias/LoRA/EP remap、全部专家本地的单token BF16 MoE down投影（8行、K256/N2048），其余保持native GMM。当前dev候选启用，固定镜像模式不添加新字段。第二次GMM的主存计数约8.59MB/次，有效强度约0.98FLOPs/B；Vector实现约14.2us，对照native设备约28.4us。将动态索引映射与SuperKernel拆分成本纳入后，完整MLP静态微测56.4→51.5us，微测不等同整网提速。数值、动态图更新和fallback检查已通过。整网4096/256热短测81.61tps、TTFT827.65ms，全部输出ID一致；独立64输出基准81.58tps。4步CPU+NPU采样确认每token40次新GEMV，两卡设备计算降至9.30/9.19ms，较r13减少约0.36–0.38ms；仍无明显计算/通信重叠。未超过历史84.59短测峰值，未跑新全长测试，5ms/200tps目标未达。见[本轮记录](deployment/optimization/r14-moe-gemv/结果.md)。


r15将Qwen4单token embedding查表/掩码/TP通信捕获为准备图，默认关闭的`enable_embedding_graph`在当前dev启用；固定输入暂存避免地址改变时重捕获，权重地址改变则eager回退。另为采样增加设备温度分支，greedy跳过无用RNG/CDF；随机和cache语义保持。两卡动态输入/权重检查、旧采样器对照和4项针对性采样测试通过。4096/256热短测 **84.54tps、TTFT863.39ms**，全部输出ID一致；独立64输出基准83.71tps。4步采样确认embedding和82次peer/token均在图内，采样kernel合计约14–15us/token；设备计算仍约9.2ms，计算/通信重叠接近0。结果接近历史84.59短测，未认定稳定新纪录，也未跑新全长。图外准备与跨rank等待仍明显，详见[本轮记录](deployment/optimization/r15-embedding-sampling/结果.md)。


r16恢复QSA模型中已有的GDN metadata组间复用：QSA明确声明其准备回调只依赖QSA所有者，未知回调仍保留完整map；GDN各组物理状态索引继续分别刷新。6项分组/阶段检查及32项重绑定对照通过。4步采样确认完整GDN准备从3次/token降为1次，并用1次批量graph-state更新followers。热4096/256分别 **85.53/87.82tps**，输出全同；独立64输出94.99tps不作为稳定吞吐。采样中rank0图外间隙约3.37→1.79ms、rank1peer等待3.39→1.83ms，设备计算仍约9.2ms、计算/通信几乎无重叠。未新跑全长，目标未达；详见[本轮记录](deployment/optimization/r16-host-preparation/结果.md)。

r17 的 MoE gate/up + SwiGLU 融合候选未接入：包含 routing 和输出恢复的静态微测约58.40→70.58μs，普通 Vector gate/up 替换也未取得完整 pipeline 收益。短 MemoryAccess 采样发现融合 kernel 的 GM 读写约33.90MB，有效 GEMM 强度仅0.495FLOPs/B；普通 Vector gate/up 约17.08MB、0.982FLOPs/B。下一步应优先解决读取放大，不能以减少 kernel 数或抬高 padding FLOPs 判定收益；GM 口径不等于物理HBM流量。本轮生产源码/配置未变，原r16服务已恢复，16输出恢复检查与基线一致；没有追加整网性能或全长测试。详见[本轮记录](deployment/optimization/r17-moe-gate-swiglu/结果.md)。

r18新增默认关闭的`ADDITIONAL_CONFIG.enable_single_token_moe`，当前dev候选开启。它仅在AllGather/EP=1、全部专家本地、单token/top8、H2048/I256且无bias/LoRA/EPLB/重映射/激活截断时，直接按专家ID读取输入和BF16权重，省去排序、输入复制和计数映射，并直接加权恢复输出。保留原生SwiGLU、BF16舍入、TP prepare/finalize和多流milestones；其余情况沿用原路径，包括已启用的small GMM。开关仅dev传入、固定镜像省略，修改后需重建容器。轮换全256专家的静态pipeline微测56.10→47.68μs；实际wrapper的gate/up与down有效GEMM/GM强度为0.983/0.979FLOPs/B，未出现上一轮读取放大（GM不等同物理HBM）。3项NPU检查和9项回退检查通过。4096/256热短测 **90.09tps、TTFT839.10ms**，输出IDs全同；独立64输出96.13tps不当作稳定吞吐。4步采样确认80次直接GEMV、40次加权恢复/token，旧topk映射消失；两卡计算约8.87/8.78ms，较r16减少0.37/0.47ms，计算/通信重叠仍近0。未做新的全长测试，200/88及5ms目标未达。详见[本轮记录](deployment/optimization/r18-single-token-moe/结果.md)。

r19 的 HC 分块与 up+gate mix 融合微测均未超过原路径，保持 HC 生产源码不变。随后单独复测已有 `multistream_overlap_shared_expert=true` 与 r18 的 Vector MoE、peer 通信组合：热4096/256为89.77tps、输出全同，未优于r18的90.09；虽有约0.97–0.98ms跨stream计算重叠，gross任务总时长也增加约1ms，设备计算覆盖仍约8.8ms，计算/通信重叠仍近0。采样中80次SwiGLU合计约0.202→0.651ms，router/topk标签也变化；r20核查表明增量集中在shared辅助流，标签变化不足以证明全部静态执行丢失。多流已关闭，原r18容器/配置恢复且16输出检查一致；未新跑全长。下一步优先核查每条stream内部的静态执行，而非直接删除跨stream作用域保护。详见[本轮记录](deployment/optimization/r19-hc-up-mix/结果.md)。

r20新增默认关闭的`enable_shared_expert_gate_fusion`，当前dev开启：把BF16单token共享gate点积、sigmoid、乘法和本地routed相加合成一个Vector kernel，保留三次BF16舍入和原final TP SUM。仅EP=DP=1、非SP、匹配TP partial且无scale/transform/hidden padding时选用；prefill/不支持的gate保持原生门控算术。完整shared MLP微测14.64→11.89μs，真实采样门控尾部约0.215→0.074ms/token，40次新kernel替代旧gate矩阵乘/门控/尾加，82次peer/token保持。热4096/256 **87.56tps、TTFT855.15ms**，IDs全同，未证明端到端提速；两卡计算约8.62/8.69ms，图外metadata仍明显，目标未达。25项CPU和2项NPU针对性检查通过，BF16归约按项目2^-6标准；无新全长测试。多流保持关闭。r19归因已校正：routed SwiGLU仍约2.53μs，增长集中辅助stream，单纯恢复SK没有整段收益。详见[本轮记录](deployment/optimization/r20-stream-static/结果.md)。


r21融合单请求FULL decode的PLE metadata：一个Vector核直接更新图固定状态索引和初始状态标记，动态长度/物理槽逐步刷新，其他batch/prefill/PCP保持原builder。15项CPU、2项NPU检查通过，覆盖4K/8K页边界和graph动态换槽；原生builder微测1059.68→143.90μs，图内设备20.58→1.86μs。热4096/256 **99.11tps、TTFT930.55ms**，256IDs全同；较r20单次短测提高约13.2%，尚无全长验收。采样命中1次新kernel/token、metadata窗口38→24任务，两卡计算仍8.64/8.61ms、通信重叠近0。另4-step访存核查：HC down有效GEMM强度0.898 FLOPs/GM B（排除12行padding），router投影分量0.854、indexer QK分量约0.617；后两者不当完整算子精确FLOPs，GM不等于物理HBM。后续优先优化这些阶段，5ms/200tps/88ms目标未达。服务健康，当前缓存source-c729cd1c7afff221，详见[本轮记录](deployment/optimization/r21-ple-metadata/结果.md)。


r22新增默认关闭的`enable_single_token_indexer`，当前dev开启：单请求BF16四个128维query head共用paged key，Vector评分后接原生top-k及已有宽/紧凑打包，动态长度/物理页仍走设备输入，保留最大长度32768，其余形状/PCP回退LI-v2。13项CPU及确认命中新wrapper的2项NPU检查通过；首次误走回退的检查已排除。热4096/256 **103.58tps、TTFT843.25ms**，256IDs全同，较r21单次短测高4.5%；无新全长。完整评分/top-k/内部Cast/打包GM约1.71→0.70MB/次，QK分量强度0.61→1.50 FLOPs/GM B；整段任务约0.359→0.331ms/token，INT64打包变慢抵消部分评分收益，不能把全部端到端差额归因于此。两卡计算仍约8.53ms、通信重叠近0。后试的40程序循环调度明显退化，提前INT32打包无可靠收益，均已撤回；原r22源码指纹c8d239f592d83b14/容器恢复、16输出检查一致、服务健康。1GiB流式读实测物理HBM约746GB/s，属已观察能力而非峰值上限；GM与物理流量仍分开。5ms/200tps/88ms目标未达，下一阶段重点比较MoE完整pipeline的连续K布局。详见[本轮记录](deployment/optimization/r22-indexer/结果.md)。


r23新增默认关闭、当前dev开启的`enable_contiguous_k_moe`：保留原始物理NK专家权重，仅安装逻辑KN转置view，无第二份常驻拷贝，模型显存仍34.24GiB/卡。完整轮换微测47.43→40.73us；真实gate/up合计约1.123→0.875ms/token，down约0.60ms持平。但GM有效强度从0.981→0.936（gate/up）、0.974→0.958（down），不能称强度提高；两卡总计算仍8.47/8.42ms，通信重叠近0。独立物理HBM采样约3.86GB/token/卡、整段约370GB/s，不将GM/L2流量当HBM。7项CPU及1项NPU检查通过，热4096/256为99.36tps、TTFT883.10ms、输出全同，未优于上一轮单次103.58，不宣称整网提速。服务健康、缓存source-685a7c0d27286606；没有新全长测试，200tps/5ms/88ms目标仍未达。后续调整连续K分块以压低重复访问，详见[本轮记录](deployment/optimization/r23-moe-contiguous-k/结果.md)。


r24在连续K路径上融合gate/up与SwiGLU，明确保留投影BF16舍入，其他布局仍原生激活；没有新开关或权重拷贝。完整轮换微测40.74→37.85us，但真实gate+activation只少约0.018/0.051ms/token，不能外推微测收益；40次独立SwiGLU被消除，共享专家40次保留。短GM采样未出现读取放大，gate+activation GEMM/GM强度约0.937→0.938，基本持平；强度更高但更慢的分块未采用。1项动态graph/重载NPU检查通过，热4096/256为98.36tps、TTFT912.33ms、输出全同，未证明整网提速。设备计算8.30/8.40ms、通信重叠近0；一次2秒Python栈仍显示metadata构建开销。服务健康，缓存source-fb0d516496010928。无新全长，200tps/5ms/88ms目标未达；下一步处理新indexer仍生成的原生LI调度及单token metadata。详见[本轮记录](deployment/optimization/r24-moe-k-tiles/结果.md)。


r25减少QSA准备开销：新indexer不再获取无用原生LI调度，实际回退时仍按当前输入生成；严格单token builder省去CPU分类tensor，保留原设备metadata kernel和动态页表/长度；共享metadata的storage签名在单步内去重。49项不同CPU及2项NPU检查通过（一次补充CPU运行被停容器中断，已重跑，不计为通过）。builder微测主机提交+完成351→209us，设备时间基本不变。热4096/256 **105.79tps、TTFT865.65ms、256 IDs全同**，较r24单次98.36高7.55%，不是全长验收。4步确认LI Metadata 1→0，窗口24→23任务，设备计算仍8.24/8.30ms，通信重叠近0；没有新全长，200tps/5ms/88ms目标未达。服务健康、缓存source-4d77c6acaf11ad1d，详见[本轮记录](deployment/optimization/r25-decode-metadata/结果.md)。


r26/r27的多流和控核候选未保留。当前版本完整局部链虽有多流收益，但整网热4096/256仅101.12tps，低于r25的105.79；约0.92ms跨stream重叠被额外任务耗时抵消。32/38个Vector program把单核共享激活从约12.5us缩至2.6us，完整链仍更慢；与shared提前执行组合也无收益。全部实验代码留在独立目录，生产源码未改、config逐字恢复，多流false。原r25容器/source-4d77c6acaf11ad1d已恢复、health200、16输出恢复检查一致，没有新热测/全长验收。证据见[r26](deployment/optimization/r26-shared-overlap/结果.md)、[r27](deployment/optimization/r27-vector-core-budget/结果.md)。下一步核查完整单token metadata准备图，200tps/5ms/88ms目标继续。


r28新增默认关闭、dev开启的`enable_single_token_metadata_graph`，把普通单token PLE/GDN/QSA及GBSA调度准备合为一张图。保留当前GPU长度/物理页/slot更新、精确输入视图key、最多两张交替图；其他布局回退并失效host分类，无浮点数学变化。45项CPU及1项组合NPU检查通过，相关缓存扩展后针对性重跑通过。初版因无用idx_mapping每token换地址而持续回退，已从普通无spec路径key中移除并重建验证；真实使用的输入仍检查地址/shape/stride。最终热4096/256 **106.35tps、TTFT892.26ms、256 IDs全同**，仅较r25单次高0.52%，不宣称稳定整网提速。CPU栈prepare_attn样本明显减少，设备计算仍8.25–8.28ms、通信重叠近0；profile内部间隔约9.18ms不代替无采样吞吐。当前服务健康/source-2688197a4dc8140c，无layout-limit回退。没有新全长，200tps/5ms/88ms目标未达，详见[本轮记录](deployment/optimization/r28-metadata-graph/结果.md)。
