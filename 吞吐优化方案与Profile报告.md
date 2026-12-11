当前正式最佳单次为 **r130：BF16 TP2、MTP K=2、batch1、4096输入＋4096输出，227.212616tps，TTFT961.664ms**（2026-12-11 UTC）。固定冷1热1、冷请求排除，prompt及冷热4096输出ID全同参考；较r125的224.131458tps提高1.375%。六项组件保持开启，target/MTP GBSA缓存与metadata对象隔离的启动故障已修复，服务保留运行。第一/第二草稿接受率100%/90.703%，engine平均接受长度2.907026。250tps尚差1.165910ms/轮；优化按用户要求暂停。详见[r130完整结果](deployment/optimization/r130-mtp-k2-batched-prepare/结果.md)与[启动故障修复](deployment/optimization/r130-mtp-k2-batched-prepare/启动故障与修复.md)。本版未新增profile，最近设备时间组成仍见[r125记录](deployment/optimization/r125-mtp-k2-full-vocab/profile-时间组成.md)。

基准负载限制（2026-12-11离线核查）：r130正式热请求的4096个输出token只有29种token ID，整个输出严格由同一32-token片段重复128遍组成（lag32一致率100%）。输入本身也是重复工程文本的续写。该负载的MTP高接受率和227.212616tps只代表此固定重复负载，不能直接代表聊天或其它内容；与参考ID完全一致不等于生成内容质量已验证。此结论来自已有结果的离线分析，没有重新推理，也没有保存聊天内容。

# Qwen4 BF16 TP2：当前吞吐优化方案与 Profile 报告

> 历史 r113 正式结果为 **r113：BF16 TP2、MTP K=2、batch1、4096输入＋4096输出，204.926tps，TTFT971.2ms**，固定冷1热1、冷请求排除，较r108提高4.312%；prompt及冷热4096输出ID全同r01。K2共1408轮，平均推进2.90838token/轮，两个草稿位置累计接受率100.000%、90.838%。目标250tps尚未达到。合入M3 selection尾/prepare、provider-owned原生GBSA、原GMM sparse2描述及shared expert gate尾融合；各项整网收益未单独分离。详见[r113记录](deployment/optimization/r113-mtp-k2-native-fusions-batch/说明.md)。

> r113当前唯一profile：6周期18实际输出，AIC/AIV并集4.227/4.221ms/token含通信与内部等待；peer约0.441/0.436ms/轮仍暴露，可见GM6.75GB/轮不是物理HBM。HC down/up约2.408/2.940、GMM约1.407F/GM B；完整细分和边缘/末输出裁切对账见[r113时间组成](deployment/optimization/r113-mtp-k2-native-fusions-batch/phase-attribution.md)。

> 上次r108正式结果（2026-12-11 UTC）：MTP K=2，固定4096＋4096、batch1，冷1热1的热请求 **196.456tps/TTFT951.8ms**，比r102提高9.072%，prompt及冷热4096输出ID全同r01。完整M3 HC NZ链＋设备greedy resampling合批；平均接受2.9029token/轮。用户最新目标已升为250tps；当前196.456tps，唯一联合窗口5周期15输出，设备任务并集4.743/4.744ms/token（含通信/内部等待），显式peer约0.435ms/轮仍未隐藏；可见GM约6.82GB/轮，物理HBM未计。见[r108时间组成](deployment/optimization/r108-mtp-k2-hc-sampling-batch/phase-attribution.md)。见[r108记录](deployment/optimization/r108-mtp-k2-hc-sampling-batch/说明.md)。

> 上次正式目标更新（2026-12-11 UTC）：MTP K=2，4096＋4096达到210tps。r102唯一合批启动后正式热请求180.115tps/TTFT962.4ms，平均2.9063token/轮，累计接受率100.000%、90.632%；冷热4096输出ID全同r01。本批包含完整target metadata准备图及M3原生投影，保留此前K2和小查询embedding图，各项单独整网收益未分离；本批唯一8步窗口确认完整准备图与M3原生投影命中，6周期17实际输出token的AIC/AIV并集5.207/5.264ms/token（包含通信/内部等待），轮间设备gap约0.363ms、主机已提前提交。r97 K1、r96 K3及r90非MTP结果均为历史。详见[r102记录](deployment/optimization/r102-mtp-k2-full-prepare-batch/说明.md)及[STATUS](deployment/optimization/STATUS.md)。

整理日期：2026-12-10（UTC）。覆盖 r01–r31 已完成工作，以及暂停前已完成的 r32 PipeUtilization 采集。本报告只整理现有源码、配置和结果；整理期间没有启动新请求、采集或算子实验，也没有重启容器。

后续更新：以下编号主体保留r31时点的历史口径。r33已补完整4096/4096记录110.41–111.10tps，QSA存储融合版110.73tps，见[r33记录](deployment/optimization/r33-comm-fusion/结果.md)。性能目标随后恢复active；r35已进入AscendC AIC/AIV混合算子实验，完整链未超过当前实现，尚未接入生产，见[r35记录](deployment/optimization/r35-hc-mixed/结果.md)。r36进一步拆出底层Cube：原链7.89us，只换Cube后9.11us，混合14.31us；退步归因及设备异常后实验的证据边界见[r36记录](deployment/optimization/r36-hc-direct/结果.md)，没有采用这些候选。r43正式4096/4096为112.135tps、计算约8.20ms，见[r43记录](deployment/optimization/r43-native-decode/结果.md)。用户最新goal已聚焦decode，不再将后续TTFT88ms当本轮交付要求。

最近非MTP正式历史r90：**4096输入/4096输出、batch1为136.198tps，TTFT896.8ms**，较此前正式最好r86提高 **5.411%**，prompt及冷/热4096输出ID全同r01。一次六项合批启动后直接冷1热1；设备计算约 **6.58ms/token**，任务1110→1040，均衡6144、packed GDN、MoE完整尾部、owned GBSA及INT32 metadata全部命中，HC up唯一NZ转置方向已从CSV确认。计算/通信重叠仍仅约2.5µs，未新增当前HBM/有效强度计数。详见[r90完整结果与profile](deployment/optimization/r90-decode-pipeline-batch/结果.md)。200tps、计算5ms及其余开销隐藏仍未达，goal active，进度见[STATUS](deployment/optimization/STATUS.md)。

| 最新完整目标负载 | Decode吞吐 | 客户端TTFT | 结果性质 |
|---|---:|---:|---|
| r130，MTP K2，4096/4096，BF16 TP2 batch1 | **227.212616tps** | 961.664ms | 当前正式最高单次；全部ID同参考，250未达，优化暂停 |
| r125，MTP K2，同负载 | 224.131458tps | 1008.353ms | 上次正式；ID全同 |
| r113，MTP K2，4096/4096，BF16 TP2 batch1 | **204.926tps** | 971.2ms | 历史正式单次；五项原生融合，ID全同 |
| r108，MTP K2，4096/4096，BF16 TP2 batch1 | **196.456tps** | 951.8ms | 历史正式单次；M3 HC＋greedy，ID全同 |
| r102，MTP K2，4096/4096，BF16 TP2 batch1 | **180.115tps** | 962.4ms | 上次正式单次；完整准备图＋M3投影，ID全同，仍未达210 |
| r99，MTP K2，同负载 | 175.790tps | 920.6ms | 切换前正式；ID全同 |
| r90，4096/4096，BF16 TP2 batch1 | **136.198tps** | 896.8ms | 非MTP历史正式；6项命中，ID全同，计算6.58ms |
| r86，4096/4096，BF16 TP2 batch1 | 129.207tps | 895.6ms | 上一正式最好；ID全同，长尾收窄 |
| r84，4096/4096，BF16 TP2 batch1 | 115.773tps | 871.0ms | 历史单次；计算6.92ms，长尾更重 |
| r64，4096/4096，BF16 TP2 batch1 | 124.064tps | 900.8ms | 此前正式最好；ID全同，GDN保护性回退 |
| r52，同负载 | 117.060tps | 879.5ms | 上一正式单次；ID全同 |
| r48，同负载 | 118.908tps | 969.2ms | 先前正式最好，非多轮稳定区间 |
| r43，同负载 | 112.135tps | 909.6ms | 先前完整单次对照 |

下面第1–11节中的“当前”均指r31历史快照，其后续待验证方向也按当时状态保留；最新状态以本页首条r130说明及[STATUS](deployment/optimization/STATUS.md)为准。

切换前r99新MemoryAccess账本：当前K2原GMM已按专家复用权重，union均值17.6；复合SK投影强度约1.531F/GM byte，全周期可见GM读写约6.87GB。该窗口无有效目标任务L2 hit rate或物理HBM计数，不能把GM称HBM，详见[r103模型](deployment/optimization/r103-m3-hc-moe-structure/模型与结论.md)。当前r102细分见[r102 profile](deployment/optimization/r102-mtp-k2-full-prepare-batch/phase-attribution.md)。

最近一次历史版本配对MemoryAccess见[r59](deployment/optimization/r59-current-intensity/当前强度与选择.md)：364矩阵投影有效0.983396 FLOPs/GM B，HC down约0.898、joint约0.99，全部任务GM约3.904GB/token/card。GM→L1膨胀与main GM/物理HBM严格分开；未提供伪精确完整模型AI。GDN阶段流水控制和数学校准分别见[r57](deployment/optimization/r57-gdn-c1v1-control/结果与接续条件.md)与r58目录，仍未形成完整融合净收益，不计入正式成绩。

最近一次历史HC链物理HBM补证见[r64隔离HC采样](deployment/optimization/r64-native-chain-batch/hc-hbm/结果.md)：原down＋激活＋up＋gate链，132份权重、工作集超过1GB，四通道独立采样读均值572.299GB/s；图event有效权重带宽602.821GB/s。它不包含已存在的combine/RMSNorm输入准备，不能由2秒平均拆出down/up内部峰值。HC跨AIC/AIV的GM交接仍未解决；唯一重排＋配对流水的控制预算见[r63模型](deployment/optimization/r63-gm-bridge-review/配对交接控制成本.md)。

## 1. 当前结论与成绩口径

**当前保留方案是 r31：完整 decode 图执行、准备图、TP2 peer 通信、单 token 专家直接寻址、AscendC Cube GEMV、QSA indexer 复用，以及按形状预打包 dense NZ 权重。** 当前短请求约 106.75 tokens/s；尚未达到 4096 输入、4096 输出、batch=1 的 200 tokens/s 目标。

| 结果类别 | 版本/负载 | Decode 吞吐 | 客户端 TTFT | 正确性与适用范围 |
|---|---|---:|---:|---|
| 历史最高单次热短测 | r30，4096/256 | 106.91523 tokens/s | 846.082 ms | 256 个输出 ID 与基线一致；单次结果 |
| 当前保留版本热短测 | r31，4096/256 | 106.74864 tokens/s | 992.269 ms | 256 个输出 ID 与基线一致；与 r30 差距约 −0.16%，不足以认定稳定优劣 |
| 最后一次完整目标负载测试 | r05，4096/4096 | 51.85412 tokens/s | 884.407 ms | 4096 个输出 ID 与 r01 全部一致；旧版本成绩 |
| 首轮图执行完整测试 | r01，4096/4096 | 51.44636 tokens/s | 866.28 ms | 后续输出一致性参考 |
| 原始用户测试 | 优化前，4096/4096 | 3.871 tokens/s | 292.3 ms | 来自任务初始终端记录，不作为后续严格配对 A/B |

**“当前保留方案”与“历史最高单次观测”并不完全相同。** r31 三类投影的局部任务时间下降，但整网尚未体现稳定收益；保留为可关闭候选，不宣称刷新整网最佳。短测不能替代 4096 输出验收，r31 没有新的全长成绩。

最新低扰动设备时间线显示，每卡每 token 约 **8.14–8.19 ms 设备计算、0.50–0.55 ms 通信、0.47 ms 未覆盖间隙**。计算/通信重叠仅约 2.5 μs。达到目标仍需要把计算压至 5 ms，并隐藏传输和同步开销；单独消除目前约 1 ms 的其他开销也不够。

原始依据：[r30 汇总](deployment/optimization/r30-ascendc-gemv/result-summary.json)、[r31 汇总](deployment/optimization/r31-projection-layout/result-summary.json)、[r05 全长汇总](deployment/optimization/r05-hc-combine/full-test-summary.json)、[逐轮状态](deployment/optimization/STATUS.md)。

## 2. 硬件、模型与固定约束

### 2.1 硬件和软件基线

| 项目 | 本任务采用的条件 |
|---|---|
| 设备 | Ascend 910B4-1；物理 NPU 10、11，对应容器逻辑 0、1 |
| 并行 | TP=2；单请求、batch=1 的优化负载 |
| 核结构 | 已有硬件核查记录：20 Cube / 40 Vector，UB 192 KiB |
| 显存与互联 | 板卡约 64 GB HBM；两卡 PCIe PIX 拓扑，无 HCCS |
| 工具链 | CANN 9.3.0.P253；宿主驱动 25.5.6 |
| 框架 | 镜像记录 torch 2.10.0+cpu，torch_npu 2.10.0.post7，transformers 5.19.0；实际设备后端为 torch_npu |
| 镜像 | `qwen4-ascend:baseline`；固定 arm64 manifest SHA256 为 `79911ba10303695677c1996ba67faddfb40383457fd47ac81fad61ae45c5e22e` |
| 导出源码基点 | vLLM `65ada0c40e18d1100deee9c3deb351326a309e82`；vLLM Ascend `1557e5b953862b938509cefaa8bfd7b03fa17524`；当前包含本地修改 |

本地 soc 配置曾给出 L2 168 MiB、HBM 容量/带宽等参数，但其中容量与实际板卡不一致。不能把这组配置直接视为整张板卡的厂家峰值证明。本文优先使用本机实际路径测量；20/40 核与 UB 信息用于算子设计约束。

详见[版本记录](deployment/versions.json)、[r29 硬件路径核查](deployment/optimization/r29-cube-moe/结果.md)、[r27 控核记录](deployment/optimization/r27-vector-core-budget/结果.md)。

### 2.2 模型与服务条件

- 权重、Engram 表、KV/SSM cache 保持 BF16；没有引入量化或降低精度。
- Engram/ngram 表 offload 到主机内存；模型服务使用固定模型目录挂载 `/model`。
- `max_model_len=32768`，`max_num_seqs=4`；测试串行发送，使实际 batch=1。
- `max_num_batched_tokens=2048`；4K prompt 通常涉及两个 prefill chunk，不能直接按单个 M4096 GEMM解释客户端 TTFT。
- `gpu_memory_utilization=0.90`；此前启动记录的模型权重约 34.24 GiB/card，r30 图约 0.19 GiB，均不是进程总占用。
- 当前来源缓存为 `source-c299b30a96d54393`，运行容器名 `qwen4-bf16-tp2`。

配置权威入口：[方案](方案)、[config.env](config.env)、[serve.sh](deployment/serve.sh)。

## 3. Roofline、有效计算强度和带宽口径

### 3.1 初始 200 tokens/s 预算如何使用

按初始假设，单卡带宽约 700 GB/s、FP16 算力约 280 TFLOPs，4K 上下文有效强度约 1–1.05 FLOPs/B。转折点约为：

```text
280 TFLOPs/s ÷ 700 GB/s ≈ 400 FLOPs/B
```

batch=1 的权重 GEMV 远低于这一转折点，首先应关注 HBM 数据路径与冗余搬运，而不是提高 padding 后的算术执行量。

已有逐权重模型估算：每卡每 token 理想读权重约 3.722 GB，在 700 GB/s 下约 5.317 ms，权重读取单项约 188.08 tokens/s。它与“接近 200 tokens/s”的预算一致，但不是含 KV、激活、Engram、通信与调度的严格可达证明。该估算假设每个矩阵只从 HBM 读取一次，不能直接用于解释所有 PMU 字节。[估算原始数据](deployment/optimization/roofline-weight-traffic.json)

目标保持为 200 tokens/s，不因微测或当前实现较慢而下调；同时，所有下界都必须明确其流量、带宽和上下文假设。

### 3.2 必须区分的三种量

| 指标 | 分子/分母 | 能回答的问题 | 主要限制 |
|---|---|---|---|
| 有效数学 FLOPs / GM B | 模型实际需要的数学量 ÷ CANN 主存访问计数 | 算子是否存在重复访问、padding、较低数据复用 | GM 包含 L2 路径，不能当物理 HBM 字节 |
| 有效数学 FLOPs / 物理 HBM B | 同一窗口有效数学量 ÷ HBM 控制器积分字节 | 实际 HBM 算术强度 | 需要同范围、同版本、同窗口的可靠分子和分母 |
| 硬件执行 FLOPs / GM B | PMU 执行计数 ÷ GM 计数 | 硬件执行活动与无效工作线索 | 包含 tile/padding；不代表有效工作增加 |

有效 GEMM 使用 `2×M×N×K`，只计算模型需要的区域。**padding 会抬高硬件 FLOP 计数，却不增加有效工作。** 对 M1 使用物理 M16 tile，不能把有效 FLOPs 乘 16；HC 的 272 行中只用 260 行，也不能把另外 12 行算成有效投影。

r05 在确定性配对的两个 PMU 采集中测到约 139.13 GFLOPs/token/card 的 Cube 执行量，GM 约 3.985 GB，对应约 34.91 执行 FLOPs/B；模型有效数学量仅约 4 GFLOPs/token/card。这不是有效强度已达到 34.91 的证据，也不能将差额全部未经核查归为 padding。[配对计数](deployment/optimization/r05-actual-intensity/summary.json)

**目前仍不能宣称严格验证了全模型实际有效强度为 1.05 FLOPs/HBM B。** 已知主要投影分子约 3.72 GFLOPs，完整 QSA/GDN/激活等未形成与当前物理 HBM 窗口严格配对的总分子；r31 也没有新增全模型 MemoryAccess 或物理 HBM 采样。

### 3.3 本机 Cube 与 Vector 的实际读取能力不同

r29 在同一张卡、无模型并发、同进程中轮换两份 BF16 `[124160,2048]` 权重，真实工作集约 1.017 GB，图内交替读取。每种路径只做一次 2 秒、100 Hz、四通道 HBM 采样，并去掉边界样本。

| 路径 | event 中位数/调用 | 逻辑字节/时间 | 物理 HBM 读均值 |
|---|---:|---:|---:|
| 原生 Cube GEMV | 0.358247 ms | 1419.58 GB/s | 1375.15 GB/s |
| Vector 8192 元素读归约 | 0.677345 ms | 750.81 GB/s | 743.92 GB/s |

约 746 GB/s 是特定 Vector 路径的观测值，不能当整卡只读上限；1375 GB/s 也是单卡、特定大矩阵路径的观测能力，不能直接外推到所有小 GEMV、两卡同时读取或整网吞吐。将模型总流量直接除以 1375 得出“实际可达吞吐”同样缺少依据。[带宽测量和全部样本](deployment/optimization/r29-cube-moe/bandwidth-summary.json)

此前 r23 模型 decode 物理 HBM 窗口读写合计约 3.868/3.861 GB/token/card、整段约 370.26/369.85 GB/s。窗口包含计算、通信和空档，不是单算子瞬时带宽，也不是当前 r31 的直接测量。[r23 物理窗口](deployment/optimization/r23-moe-contiguous-k/result-summary.json)

## 4. 当前保留方案的配置和实现

### 4.1 图执行、静态 kernel 和缓存

当前图配置为 `FULL_DECODE_ONLY`，capture/request size 均为 `[1]`；开启 npugraph_ex、static kernel 和 Super Kernel。CPU binding 关闭。模型图之外还保留单 token embedding 图和完整 metadata 准备图，避免每步 Python 提交多个小任务。

当前 dev 额外开关如下。源码中新增性能开关默认关闭，固定镜像启动不传镜像尚不支持的字段；完整优化需要 `dev` 模式。

| 开关 | 当前 dev | 作用和关系 |
|---|---|---|
| `enable_peer_all_reduce` | true | 同机 TP2 小 BF16 SUM，82 次/token 命中 |
| `enable_small_batch_gmm` | true | 合适单 token down 的回退优化；当前主 MoE 路径由 direct Cube 取代 |
| `enable_embedding_graph` | true | 捕获 embedding 查表/掩码/TP 通信 |
| `enable_single_token_moe` | true | 直接按 top8 设备专家 ID 寻址 |
| `enable_contiguous_k_moe` | true | 权重物理 NK、逻辑 KN view，保持 K 连续 |
| `enable_cube_moe` | true | 在上述守卫满足时使用原生 AscendC Cube GEMV |
| `bf16_dense_nz_shapes` | `[[2048,2048],[256,2048],[2048,640]]` | 选定二维 BF16 dense 权重加载为 NZ；顺序为输入/输出宽度 |
| `enable_shared_expert_gate_fusion` | true | 共享门控与尾加融合 |
| `enable_single_token_indexer` | true | QSA 多 query head 复用 key 读取 |
| `enable_single_token_metadata_graph` | true | 捕获完整单 token PLE/GDN/QSA 准备 |
| `multistream_overlap_shared_expert` | false（默认） | 多轮完整模型比较未获收益，保持关闭 |

另保留 `HCCL_OP_EXPANSION_MODE=HOST_TS`、默认 TorchNPU 提交队列 `TASK_QUEUE_ENABLE=1`。新用户配置统一放入 typed additional config；不通过随处分散的新环境变量控制算子。

启动缓存按源码、配置及 Ascend 包顶层 `.so` 内容指纹分目录，避免重编译本地算子后复用旧执行图。当前 cache 标识不是 Git commit；仅恢复 Git 基点不足以恢复当前实现。[缓存入口](deployment/compilation-cache.py)

### 4.2 TP2 peer all-reduce

适用范围：同机两个 rank、连续 BF16 小 tensor、最多 8192 元素、无量化 SUM；不支持的 payload 走原通信路径。

实现依赖 CANN IPC 显存映射和设备 Notify：publish 输入，arrival 握手，读取 peer 并求和，再通过 read-complete 握手保护 slot 复用。没有软件轮询缓存标志。Torch 主机提交队列必须在原生 Notify 提交前正确排空；获取当前 `.npu_stream` 是排空主机队列，不是同步设备完成。

独立 4KB 图微测：默认提交队列下 peer 约 6.3–6.6 μs，HCCL 约 17.5 μs。这个最小微测值不能直接乘 82 当模型最终通信时间。整网当前仍含 Notify 等待和 rank 到达差；82 次 peer 后还保留 1 次 logits all-gather。

通信字节与通信覆盖时间需分开理解：模型hidden_size=2048，典型单token隐藏向量为2048×2=4096B（4KiB），且每个生成token有82次peer调用，并非整token只交换一次约1KiB。即使某个子模块payload约1KiB，启动/同步成本也不会按字节同比缩小。每次当前协议包含两个小kernel和两组Notify握手。r31 rank0的0.546ms通信覆盖中，publish任务和约0.07938ms、sum任务和约0.19684ms，加入Notify后peer覆盖0.53050ms，另有HCCL约0.01550ms。Notify新增覆盖约0.25428ms；它包含协议和等待，不可直接称纯物理传输时间。peer总覆盖均摊82次约6.47μs/次，说明当前主要问题是细粒度调用/同步的累积和串行依赖，而不是数据总量耗尽链路带宽；不能把82次简单合成一次而忽略层间计算依赖。

代码：[peer_all_reduce.py](src/vllm-ascend/vllm_ascend/distributed/device_communicators/peer_all_reduce.py)。协议、graph 更新检查及整网证据：[r13](deployment/optimization/r13-peer-notify/结果.md)。本机 PCIe 条件下，不能直接套用要求 A2 HCCS all-mesh 的融合 mm-allreduce 路径。

### 4.3 图外准备与采样

准备阶段优化形成了连续几层收益：

1. QSA metadata 图与固定缓冲区 replay：避免空图更新及其额外等待。
2. embedding 准备图：稳定暂存输入，捕获查表、掩码和通信；权重地址变化保留回退。
3. GDN 组间复用：完整准备从 3 次/token 降为 1 次，另批量刷新 followers 的图状态。
4. PLE 单 token metadata 融合：在设备更新动态状态索引/初始标记，窗口任务数从 38 降到 24。
5. 新 indexer 分支不生成无用 LI 调度，单 token QSA builder 减少 CPU 分类，窗口任务再降到 23。
6. r28 捕获模型专属完整准备图，最多缓存两种实际输入布局；保持每步 GPU 长度、物理页、slot 和状态更新，不冻结动态数据。

完整准备图严格限制普通单请求、单 token、FULL decode、无 padding/spec/LoRA/复杂并行等条件；未知布局回退原流程。初版将每步新分配但普通无 spec 路径不读取的 `idx_mapping` 放入 key，导致回退，已修正；实际使用输入仍检查 storage/offset/shape/stride。

Python 栈对照中，outer `prepare_attn` 占有效主线程样本由约 36.8%/35.2% 降至 4.7%/1.4%。这是不同轮次的 inclusive 有效样本比例，不是绝对 CPU wall time 或严格相邻 A/B；说明热点迁移，不能直接折算成节省多少 ms。

greedy 采样另跳过无用 RNG/CDF，仍保留设备温度分支与随机采样语义。当前采样准备约 10 μs、采样约 3.5 μs 量级。

入口：[model_state.py](src/vllm-ascend/vllm_ascend/models/qwen4_exp/model_state.py)、[r28 结果](deployment/optimization/r28-metadata-graph/结果.md)、[r25 结果](deployment/optimization/r25-decode-metadata/结果.md)、[r15 结果](deployment/optimization/r15-embedding-sampling/结果.md)。

### 4.4 MoE：直接设备 ID、连续 K 和原生 Cube GEMV

当前实际条件是每层本地 256 专家、激活 top8、H2048、I256，每 token 40 个 routed MLP。单 token 路径直接读设备 top-k ID，消除排序、输入复制、256 计数扫描/映射和 unpermute。完整链仍保留投影、激活、概率加权的 BF16 舍入语义及原 TP prepare/finalize。

权重使用原 checkpoint 物理 `[E,N,K]` 存储，发布逻辑 `[E,K,N]` view，K 连续；不创建第二份常驻专家权重。保留 Parameter/loader/storage 身份与 checkpoint 更新能力。

r30 原生 AscendC kernel 使用 A 的 `CubeFormat::VECTOR` 专用 M1 GEMV 格式、B 转置 ND。这里的 VECTOR 是 Cube GEMV 输入格式，**并非 Vector 读归约实现**。单核 N256，baseM16/N64/K256，最多 20 Cube 核循环分配 expert/N 任务。实际 tiler 返回值已核查，不能把被 API 拒绝的分块请求当性能证据。

每设备 engine 持有两份只读 tiling，每条 torch stream 独立 workspace；设备动态 INT32/INT64 ID 直接寻址，支持图捕获和权重/输入/专家变化后的 replay。当前 gate/up 输出 BF16 后仍调用原生 SwiGLU，down 输出 BF16 后执行原有 combine；没有宣称 gate/up、激活和 down 已全部融合。

| 完整专家链微测 | Vector 路径 | 最终 Cube 公开入口 |
|---|---:|---:|
| 设备 event 中位数 | 37.830 μs | 34.798 μs |
| GM 读写/调用 | 26.653564 MB | 25.422000 MB |
| gate/up 含激活 GM | 17.878080 MB | 16.896896 MB |
| gate/up 有效 GEMM FLOPs/GM B | 0.938424 | 0.992917 |
| 完整链有效 GEMM FLOPs/GM B | 0.944182 | 0.989923 |

工作集轮换全 256 专家、约 768 MiB，避免反复只用 8 个专家造成 L2 假收益；每图 32 条完整链，3 次预热/3 组 event。有效分子固定为 gate/up 16,777,216 FLOPs、down 8,388,608 FLOPs，不乘物理 M16；上表完整链分子不含激活/加权运算。

真实模型 r28→r30 中，gate+激活减少约 0.059/0.087 ms/token，down 减少约 0.035/0.054 ms；整卡计算仅减少约 0.044/0.061 ms。微测改善不应直接外推到整网吞吐。

实现：[C++/AscendC](src/vllm-ascend/csrc/direct_expert_gemv/)、[Python 公开入口](src/vllm-ascend/vllm_ascend/ops/direct_expert_gemv.py)、[r30 完整记录](deployment/optimization/r30-ascendc-gemv/结果.md)。编译输出 `libdirect_expert_gemv.so` 的记录 SHA256 为 `d78d3a6318d2f9a6647d290a30642535ff235e657b79036ffa34cf5dd4c950f0`，r31 沿用。

### 4.5 共享门控、HC 与 QSA indexer

共享专家门控把点积、sigmoid、BF16 乘法和 routed 尾加融合，保留中间 BF16 舍入与最终 TP SUM。真实门控尾部任务由约 0.215 降至 0.074 ms/token。匹配 EP/DP/TP、非 SP、无特殊变换/padding 等条件才走融合，其余保留原实现。[r20](deployment/optimization/r20-stream-static/结果.md)

HC（Hyper-Connection）残差合并/归一化、down 后激活注入等已做部分融合；仍存在独立 HC up/down dense 投影和 gate mix。不能把所有 HC 计算统称为一个归一化 kernel，后续逐形状分析需要保留这些阶段边界。[r05 HC](deployment/optimization/r05-hc-combine/结果.md)、[r31 形状分析](deployment/optimization/r31-projection-layout/结果.md)

QSA indexer 单 token 评分让四个 query head 共用每个 paged key tile，后接原生 top-k 与现有索引打包。完整选择链 GM 约 1.71→0.70 MB/调用，QK 分量有效强度约 0.614→1.502 FLOPs/GM B；整段任务约 0.359→0.331 ms/token，INT64 打包抵消部分收益。这里分子只包含 QK，不包括排序、打包和全部激活，不是完整算子的严格总 FLOPs/B。[r22](deployment/optimization/r22-indexer/结果.md)

### 4.6 r31：按真实 dense 形状选择 NZ

加载时只对指定的正、16 对齐二维 BF16 权重准备 NZ，参数身份与 loader 属性保持；无第二份 ND 常驻副本。已有卷积、显式 skip、非匹配 dtype/shape 保留原行为；三维 MoE 不受此字段影响。

| 逻辑 K→N | 调用/token | 当前行为 | r30→r31 task sum，rank0/rank1 |
|---|---:|---|---|
| 2048→2048 | 40 | 新选择 NZ | 0.45820/0.47116 → 0.40074/0.38874 ms |
| 256→2048 | 40 | 新选择 NZ | 0.20102/0.19058 → 0.17576/0.20100 ms |
| 2048→640 | 10 | 新选择 NZ | 0.06300/0.05948 → 0.05342/0.05658 ms |
| 三项合计 | 90 | — | 0.72222/0.72122 → 0.62992/0.64632 ms |

初版按输出宽度≤2048转换，把 2048→32 的 BA 投影拖慢约35%，已撤回该粗筛选。最终显式选择三个形状，BA32 和 shared up512 保持 ND。其他形状仍沿用原有 NZ 策略，不能说只有这三个矩阵使用 NZ。

代价也已记录：M2048 代表性 prefill 微测，N2048 的 ND/NZ 为 78.890/83.2875 μs；N6144 为 215.275/225.9675 μs，后者未纳入新增选择。局部 NZ 约有5%耗时代价；正式 r31 TTFT 992.269ms，并未证明改善。不能用几个孤立 GEMM 的差额解释全部 TTFT 波动。[微测与加载生命周期](deployment/optimization/r31-projection-layout/结果.md)

若后续要对照历史最高单次短测方案，可关闭这项新增选择（将`bf16_dense_nz_shapes`设为`[]`），保留其余dev开关；这会恢复该新增功能关闭时的布局选择，但属于待运行的对照配置，不能自动认领r30的历史成绩。精确源码回溯还可使用r31目录的`linear.py.before`、`ascend_config.py.before`及`config-before.env`；这些为r30快照，不能在运行worker中直接替换。本文整理没有执行回退。

## 5. 当前 decode 时间组成

### 5.1 时间线采样范围与归因

主时间依据为 r31 的 4-step、NPU-only、`AiCoreNone` 采集：

```text
decode4096_offset0_AiCoreNone_20261209T233632.272683Z
```

按相邻 `_prepare_rope_positions_kernel` 起点切 token，4 个 marker 得到3个区间，去掉首尾后仅保留一个内部区间。计算和通信分别取区间并集，peer 包含设备 `NOTIFY WAIT/RECORD`。这种短窗口用于定位，不是稳定多样本统计，也不是正常请求时延。

| 每 token 指标 | rank0 | rank1 | 解释 |
|---|---:|---:|---|
| 设备计算覆盖 | 8.14400 ms | 8.18700 ms | 分类为非通信设备任务的区间并集；不等于纯 Cube MAC 时间 |
| peer 含 Notify | 0.53050 ms | 0.48825 ms | 含等待和发布/读取/求和 |
| 剩余 HCCL | 0.01550 ms | 0.01600 ms | 主要是1次 logits all-gather |
| 通信覆盖合计 | 0.54600 ms | 0.50425 ms | 每卡独立统计，不把两卡等待相加 |
| 计算/通信重叠 | 0.00250 ms | 0.00250 ms | 仅约2.5 μs |
| 未覆盖间隙 | 0.47375 ms | 0.47475 ms | 无上述任务覆盖；不能自动归为 CPU、HBM 或网络 |
| 内部步间隔 | 9.16125 ms | 9.16350 ms | 计算+通信−重叠+未覆盖 |

例如 rank0：`8.144 + 0.546 - 0.0025 + 0.47375 = 9.16125 ms`。9.16 ms 的倒数约109 tokens/s，只用于检查时间线自洽，不能替代无采样短测106.75或完整测试成绩。

依据：[两卡时间汇总](deployment/optimization/r31-projection-layout/profile-shapes-summary.json)、[原始时间采集日志](deployment/optimization/r31-projection-layout/profile-time-shapes.log)。

### 5.2 主要设备任务与算子范围

下面均为同一内部 token 中的任务时长之和。它们与上表的时间并集口径不同；dense 子项包含在 MatMulV2 总项中，不能重复累加。

| 任务范围 | 次数/token | rank0 | rank1 |
|---|---:|---:|---:|
| MatMulV2 全部 dense | 364 | 3.28130 ms | 3.28298 ms |
| 原生专家 gate/up + down（不含 SwiGLU） | 80 | 1.34204 ms | 1.36462 ms |
| SuperKernel 全部组合 scope | 160 | 1.05070 ms | 1.05762 ms |
| 其中 Conv1d→RecurrentGatedDeltaRule | 30 | 0.41634 ms | 0.41434 ms |
| 其中 router 投影→MoeGatingTopK | 40 | 0.38660 ms | 0.39326 ms |
| 其中 SwiGLU | 80 | 0.19142 ms | 0.19264 ms |
| GenericBlockSparseAttention | 10 | 0.48060 ms | 0.46754 ms |
| HC gate mix | 81 | 0.21442 ms | 0.21982 ms |
| HC combine norm | 79 | 0.20290 ms | 0.19980 ms |
| HC down 后激活/注入 | 80 | 0.09512 ms | 0.09370 ms |
| indexer score | 10 | 0.12844 ms | 0.14294 ms |
| indexer top-k | 10 | 0.06790 ms | 0.07094 ms |
| indexer 索引打包 | 10 | 0.13024 ms | 0.13060 ms |
| shared gate tail | 40 | 0.07304 ms | 0.07416 ms |
| peer publish + sum（不含 Notify） | 各82 | 0.27622 ms | 0.27254 ms |

`SuperKernel` 名称通常是一个范围。`CausalConv1d→RecurrentGatedDeltaRule` 不能只叫卷积；`MatMulV3→MoeGatingTopK` 也不能当独立 GEMM，用纯投影分子除整个范围 GM 会低估完整算子强度。

### 5.3 Dense 投影按真实 K/N 分组

| K→N | 次数/token | rank0 | rank1 | 关注点 |
|---|---:|---:|---:|---|
| 2048→6144 | 30 | 0.81460 ms | 0.79606 ms | GDN 输入投影，最大 dense 分组；当前ND |
| 8192→272 | 80 | 0.49614 ms | 0.50706 ms | HC down，有效输出260，物理272 |
| 256→8192 | 81 | 0.48872 ms | 0.48432 ms | HC up；已有NZ |
| 2048→2048 | 40 | 0.40074 ms | 0.38874 ms | r31新选择NZ |
| 2048→124160 | 1 | 0.37804 ms | 0.37438 ms | TP分片LM head；大GEMV参考 |
| 2048→4608 | 10 | 0.18250 ms | 0.18246 ms | dense投影 |
| 256→2048 | 40 | 0.17576 ms | 0.20100 ms | shared down；r31新选择NZ |
| 2048→512 | 40 | 0.16414 ms | 0.16232 ms | shared up；当前ND |
| 2048→32 | 30 | 0.08408 ms | 0.08382 ms | BA小投影；已撤回新增NZ |
| 2048→640 | 10 | 0.05342 ms | 0.05658 ms | r31新选择NZ |
| 2048→10240 | 1 | 0.03572 ms | 0.03882 ms | dense投影 |
| 8192→256 | 1 | 0.00744 ms | 0.00742 ms | 末段HC投影 |

依据：[完整形状、布局和任务对比 JSON](deployment/optimization/r31-projection-layout/model-comparison.json)。原始记录同时保存了NZ物理形状，不能仅看物理四维 shape误认逻辑矩阵尺寸。

## 6. 访存、低强度算子与流水证据

### 6.1 最近的全模型 GM 计数来自 r30

4-step MemoryAccess 前缀：`decode4096_offset0_MemoryAccess_20261209T223625.076353Z`。

| 每卡每 token | rank0 | rank1 |
|---|---:|---:|
| 已测 GM 读写 | 3.935014 GB | 3.934985 GB |
| 专家 gate/up 含激活 GM | 0.677381 GB | 约0.677382 GB |
| 专家 down GM | 0.339649 GB | 约0.339651 GB |
| gate/up 有效 GEMM / GM | 0.990711 FLOPs/B | 0.990710 FLOPs/B |
| down 有效 GEMM / GM | 0.987916 FLOPs/B | 0.987910 FLOPs/B |

两个 AICPU 任务缺少 GM，未擅自填补。因此这里是“已测总量”，不是无遗漏物理 HBM 总字节。当前 r31 改布局后没有新采 GM，不能把上述数字标为 r31 实测。[模型 GM 归因](deployment/optimization/r30-ascendc-gemv/model-comparison.json)

重分组r30数据还可看到：HC down约0.898、2048→32约0.918、2048→640约0.961、2048→512约0.964、256→2048约0.966有效GEMM/GM B；这些仅计投影分子。较早r21的router投影分量约0.854，但它是旧版组合scope的部分分子，不能当当前完整router强度。低于1是排查入口，需结合对应阶段时长、真实有效数学和物理HBM解释。[r30已有数据重分组](deployment/optimization/r31-projection-layout/input-profile.json)

### 6.2 HC down 约0.898强度的解释

HC down 物理矩阵是272×8192 BF16，有效输出为256 low-rank + 4 injection=260行。单次有效 GEMM 量是 `2×8192×260=4,259,840 FLOPs`。

旧 MemoryAccess 实测单次 GM 为4,745,081.6 B，下面的流量模型与它仅差约0.2%：

| 组成 | 字节 |
|---|---:|
| 一次物理272行权重 | 4,456,448 |
| 17核各读一份8192 BF16输入 | 278,528 |
| 输出272 BF16 | 544 |
| 合计 | 4,735,520 |

这是一项接近测量的解释模型，**不是逐核 PMU 证明**。输入只有16KiB，多个核可以命中L2；GM中重复记录输入访问，并不等于同一权重从HBM被重复读取。因此不能看到有效GM强度不足1，就直接判定HBM权重读取放大。

逻辑裁掉12行的NZ微测约5.566→5.553μs，无实质收益。NZ仍以16行物理分块，裁逻辑shape不自动减小物理访问。[流量模型](deployment/optimization/r31-projection-layout/hc-traffic-model.json)

### 6.3 已完成的 PipeUtilization 补充采集

暂停前启动的采集已自行结束，两个rank均完成解析，`/stop_profile`返回200；整理文档时只做CPU离线汇总，没有重采。前缀：

```text
decode4096_offset0_PipeUtilization_20261209T235944.426634Z
```

同样4步、一个内部区间。PMU采集内部步间隔9.512/9.51175ms，不能与主时间线的9.16ms当作版本性能差异。此入口另含32输出预热、64输出基准和28输出采样请求；64输出未采样基准100.31tps，采样请求22.48tps，直观说明短请求/采样扰动，不能将22.48当正常吞吐。[采集日志](deployment/optimization/r32-pipeline-prefetch/profile-pipeline.log)

下表是rank0按组汇总的 `sum(pipe_time)/sum(reported_core_time)`，不是全卡wall time占比，也不是各流水独占时间。多个流水可重叠，比例不可相加。

| 片段 | 主流水 | MAC/Vector | Scalar | MTE1 | MTE2 | Fixpipe |
|---|---|---:|---:|---:|---:|---:|
| 2048→6144 | AIC | 19.85% | 9.99% | 38.42% | 80.56% | 2.25% |
| HC down8192→272 | AIC | 17.54% | 7.68% | 42.64% | 83.02% | 54.75% |
| 2048→2048 NZ | AIC | 12.22% | 3.11% | 29.63% | 69.90% | 26.07% |
| 专家gate/up | AIC | 11.74% | 47.10% | 32.55% | 78.76% | 66.77% |
| 专家down | AIC | 7.61% | 62.45% | 21.09% | 61.74% | 66.83% |
| Conv1d→GDN组合 | AIV | 34.20% | 44.39% | — | 12.79% | — |
| indexer score | AIV | 15.91% | 20.95% | — | 16.00% | — |

rank1同样表现为：大GDN投影MTE2约81.95%、HC down约82.54%；专家gate/up Scalar约46.34%、down约64.03%。两卡方向一致，支持优先核查权重搬运链、专家kernel Scalar/调度开销和写回流水。

边界必须明确：MTE2活跃并不直接证明HBM控制器已跑满；Scalar比例高也不能直接推导可节省同等比例的时间。它们可能与其他流水重叠，仍需完整链微测验证收益。router→topk为混合scope，不能将其AIC/AIV比例简单拼成一个独立router计算占比。

两卡分组和原始CSV路径：[离线汇总数据](deployment/optimization/report/profile-data.json)。可复算脚本：[analyze_existing.py](deployment/optimization/report/analyze_existing.py)。该脚本只读已有采集，不调用服务或NPU。

## 7. 已拒绝方案与可复用经验

| 方向 | 已有证据 | 当前决定 |
|---|---|---|
| shared/routed简单多流 | r19出现约0.98ms计算区间重叠，但gross任务增加约1ms；r26热短测101.12低于r25的105.79 | 关闭；“有重叠”不等于有净收益 |
| 32/38 Vector核预算 | shared辅助流激活约12.5→2.6μs，但完整链更慢；与提前shared执行组合也无收益 | 不接入 |
| 恢复每stream静态scope | 显式scope方案确实形成SK，但完整微链9.896→15.794μs | 不通过删保护强行融合跨stream节点 |
| 早期gate/up+SwiGLU融合 | GM约17.08→33.90MB，投影分量强度0.982→0.495，完整链变慢 | 拒绝读取放大；保留失败数据供后续编译分析 |
| HC更细分块/up+mix融合 | 完整HC链未胜原生；部分tile超过192KiB UB，编译拒绝 | 保持当前HC路径 |
| 更宽Vector tile或直接Triton Cube | r29完整MoE链均未胜基线；M16 padding尤其不能当有效FLOPs | 不接入；后续改为r30原生Cube专用M1 |
| r31通用dense Cube原型 | 部分GDN投影有微测收益，但attn输出/router/HC多数慢于原生 | 未替代生产dense；代码留在实验目录 |
| r31按输出宽度粗筛NZ | BA32投影慢约35% | 改为三个显式形状 |
| 关闭Torch提交队列 | r12热短测73.46，对照73.97，无收益 | 恢复默认queue1 |
| CPU绑核 | 既有对照未证明收益 | 当前关闭 |

相关原始记录：[r17](deployment/optimization/r17-moe-gate-swiglu/结果.md)、[r19](deployment/optimization/r19-hc-up-mix/结果.md)、[r26](deployment/optimization/r26-shared-overlap/结果.md)、[r27](deployment/optimization/r27-vector-core-budget/结果.md)、[r29](deployment/optimization/r29-cube-moe/结果.md)、[r31](deployment/optimization/r31-projection-layout/结果.md)。

对于batch=1 HBM-bound优化，优先压缩低有效强度片段的重复搬运并提高可持续读取能力；但不能只以强度数字排序。GM含L2、融合后分子范围变化、padding和调度开销都会影响判断。最终保留条件仍是有效工作不减、完整链更快，并以实际请求核实。

## 8. 性能演进中的主要里程碑

| 阶段 | 主要变化 | 当轮热短测4096/256 | 说明 |
|---|---|---:|---|
| r06 | QSA准备图 | 59.44tps | 首个明显图外准备改善 |
| r07 | 融合indexer metadata、单token位置处理 | 69.37tps | 设备计算约9.8–10ms |
| r08 | HOST_TS通信 | 78.56tps | 4KB图微测约46→18μs |
| r09/r10 | 固定buffer replay、MoE尾加 | 83.69/84.59tps | 部分后续对照回落，不能当稳定平台值 |
| r13–r16 | peer、embedding图、greedy采样、GDN复用 | r16为85.53/87.82tps | 短测有波动；64输出94.99不作稳定成绩 |
| r18 | 单token专家直接寻址 | 90.09tps | 计算约8.8ms |
| r21 | PLE metadata融合 | 99.11tps | 准备任务数显著减少 |
| r22 | indexer key复用 | 103.58tps | 降低选择链GM |
| r23/r24 | 连续K与gate/activation融合 | 99.36/98.36tps | 局部更快，但没有整网收益证明 |
| r25 | 避免无用LI调度、单token builder | 105.79tps | 计算仍8.2–8.3ms |
| r28 | 完整metadata准备图 | 106.35tps | Python准备热点明显迁移 |
| r30 | 原生专家Cube GEMV | 106.92tps | 历史最高单次热256 |
| r31 | 指定dense NZ布局 | 106.75tps | 当前保留候选；三投影局部收益、整网基本持平 |

这些数值按轮次记录，不是严格控制其他一切变量、重复统计后的因果链。局部设备时间改善与整网成绩应分别使用；不能将各轮微测收益直接求和。全长性能只有r01–r05阶段的证据，不能把当前短测相对旧全长的倍数当作已验证全长加速。

## 9. 正确性与工程状态

当前方案保持BF16数学边界、TP2、主机Engram表和原模型输出语义。关键验证包括：

- peer：不同小tensor长度、两卡随机输入、链式图调用与更新后replay，对照HCCL精确一致。
- MoE：INT32/INT64专家ID，图后改变source/权重/专家成员与顺序/概率，按BF16项目标准对照完整native链；不支持布局拒绝或回退。
- metadata：4K/8K、动态页表/物理槽、状态更新、两图交替和布局失效重捕获，保持字段更新。
- r31：三项定向用例覆盖参数/loader身份、重复转换不重新分配、M1/M64图后权重更新与形状守卫。
- 实际请求：r30、r31各自256输出ID与r01参考相同；最后4096输出全长一致性仍来自r05。

算子级BF16误差检查不等于任意prompt/全模型全场景精确一致；当前支持边界由运行时守卫控制。没有把少量检查说成完整测试套件，也没有为每个微小变化重跑全量负载。

r31开发过程曾因隔离测试没开启内部格式而失败，修正测试设置后通过；另一次启动因`logger.info_once`接收list触发不可哈希错误，已改字符串并重跑两个生命周期用例。失败启动未记性能成绩。相关日志保留在r31目录。

当前实现含本地Python/C++修改。恢复最佳方案需要本地源码、当前配置和新算子库一起恢复；固定镜像只提供基线，不能仅使用`start`获得完整优化。

## 10. 复现、修改和 Profile 入口

### 10.1 服务与重编译

以下是后续人工操作说明，本次整理没有执行启动、停止、重编译或测试：

```bash
cd /home/apo/qwen4
./qwen4.sh status
./qwen4.sh logs

# 当前目录源码开发模式；同名容器不存在时创建
./qwen4.sh dev

# 修改AscendC/C++算子后使用；会处理服务释放设备并恢复开发模式
./qwen4.sh rebuild
```

`start`使用固定镜像基线，`dev`挂载当前`src/`并验证导入位置。已有同名容器需要先处理；`remove`仅删除已停止的本任务容器，保留模型与源码。Python/config变化也需要重新创建服务才能完整生效。

重要修改入口：

| 内容 | 入口 |
|---|---|
| 当前开关/图/上下文 | [config.env](config.env) |
| 服务启动参数 | [serve.sh](deployment/serve.sh) |
| typed配置和验证 | [ascend_config.py](src/vllm-ascend/vllm_ascend/ascend_config.py) |
| dense NZ准备 | [linear.py](src/vllm-ascend/vllm_ascend/ops/linear.py) |
| MoE权重/分支 | [routed_experts.py](src/vllm-ascend/vllm_ascend/ops/fused_moe/routed_experts.py) |
| Cube专家算子 | [csrc/direct_expert_gemv/](src/vllm-ascend/csrc/direct_expert_gemv/) |
| QSA/metadata | [qsa.py](src/vllm-ascend/vllm_ascend/models/qwen4_exp/qsa.py)、[model_state.py](src/vllm-ascend/vllm_ascend/models/qwen4_exp/model_state.py) |
| 算子实验 | [run-ops.sh](deployment/optimization/run-ops.sh)；必须先释放服务的10/11设备，禁止并发独立NPU进程 |

### 10.2 正式吞吐测试

```bash
./qwen4.sh test       # 固定冷请求1遍，不统计；热请求1遍
./qwen4.sh test 3     # 固定冷请求1遍，不统计；热请求3遍
# ./test.sh [热请求次数] 等价
```

正式入口固定4096输入、4096输出，batch=1，强制输出长度；每个请求使用独立cache salt，确保执行完整prefill。“冷请求”是测试脚本首个预热请求，不会重启服务。

统计口径：

```text
单请求decode_tps = (输出token数 - 1) / (末token到达时间 - 首token到达时间)
多热请求decode_tps = sum(输出token数 - 1) / sum(decode时间)
prefill平均TTFT = 热请求客户端首token等待时间的算术平均
```

TTFT包含调度和本机传输，不是纯prefill设备计算时间。输出长度、usage、流式ID计数一并保存；结果在`deployment/benchmarks/`。优化阶段短测使用独立[probe.py](deployment/optimization/probe.py)，不能修改正式入口负载后仍称全长验收。

### 10.3 少量设备采样与离线复算

```bash
# 后续需要新增采集时，以下入口无需重启服务
./qwen4.sh profile decode --steps 4 --metric AiCoreNone --device-only
./qwen4.sh profile decode --steps 4 --metric MemoryAccess --device-only
./qwen4.sh profile decode --steps 4 --metric PipeUtilization --device-only
./qwen4.sh profile memory --seconds 2
./qwen4.sh profile python --seconds 2

# 仅重算已有数据，无请求或采集
python3 deployment/optimization/report/analyze_existing.py
```

设备计数入口独立于正式test，默认会执行32输出预热、64输出基准及一个短采样请求。`--decode-offset`表示采样前已经生成的token数，不是增加prompt；比较4K附近、6K或8K decode时需要明确这个窗口。`AiCoreNone`仍有采集扰动，只是省掉PMU/CPU活动。

`MemoryAccess`用于GM字节，`PipeUtilization`用于流水活动，`ArithmeticUtilization`用于执行计数。不同计数组不能未经确认就拼成同一物理执行；需要核对prompt、输出ID、版本和窗口。物理HBM系统采样另用memory入口，按有效decode窗口积分；CPU采样只报告有效样本及读取错误，不换算绝对时间。

### 10.4 原始证据索引

| 证据 | 文件/入口 |
|---|---|
| 当前方案、逐轮结论 | [STATUS.md](deployment/optimization/STATUS.md) |
| 当前热256输出与时序 | [r31 hot-256.json](deployment/optimization/r31-projection-layout/hot-256.json) |
| 历史最高单次热256 | [r30 hot-256.json](deployment/optimization/r30-ascendc-gemv/hot-256.json) |
| 最后全长原始请求 | [20261209T124008.142645Z.json](deployment/benchmarks/20261209T124008.142645Z.json) |
| 当前时间并集/Notify统计 | [profile-shapes-summary.json](deployment/optimization/r31-projection-layout/profile-shapes-summary.json) |
| 当前dense形状与任务 | [model-comparison.json](deployment/optimization/r31-projection-layout/model-comparison.json) |
| 最近全模型GM、专家阶段 | [r30 model-comparison.json](deployment/optimization/r30-ascendc-gemv/model-comparison.json) |
| PipeUtilization两卡汇总 | [profile-data.json](deployment/optimization/report/profile-data.json)；每条record含原始CSV路径 |
| 所有原始时间线 | [deployment/profiles/trace/](deployment/profiles/trace/)；按本文前缀筛选，各rank的`ASCEND_PROFILER_OUTPUT/`含`kernel_details.csv`和`trace_view.json` |
| 本机Cube/Vector物理带宽 | [bandwidth-summary.json](deployment/optimization/r29-cube-moe/bandwidth-summary.json) |
| TTFT/padding备忘 | [TTFT_NOTES.md](deployment/optimization/TTFT_NOTES.md) |

## 11. 尚未完成的目标与后续方向

截至本报告，目标核对如下：

| 要求 | 现状 |
|---|---|
| BF16/TP2/CPU Engram约束 | 当前方案保持 |
| 算子融合、图执行 | 已落地多项，仍存在可优化片段 |
| 低于1 FLOPs/B片段核查 | 已定位并改善部分；GM/HBM/有效分子尚未全模型严格配对 |
| 计算5ms/token | 当前约8.14–8.19ms，未达 |
| 传输/同步等全部隐藏 | 计算通信重叠仅2.5μs，未达 |
| 4096/4096达到200tps | 当前版本无全长验收；目标未达 |
| 随后4K TTFT接近88ms | 未进入系统TTFT优化；当前短测约992ms，未达 |

后续有证据支持的方向，按优先级分为：

1. **大投影权重搬运与预取重叠。** 2048→6144、HC down等MTE2活动较高，可研究在GDN/attention计算时预取下一投影权重。仅确认当前torch_npu存在`npu_prefetch` schema，尚未执行、验证图捕获、依赖和收益；不能称已实现预取。必须用完整链验证L2压力及实际隐藏时间。
2. **专家Cube kernel的Scalar/写回开销。** gate/up与down虽已接近1有效GEMM/GM B，但流水中Scalar/Fixpipe活动明显，需按硬件数据路径核查固定tiling、任务循环、短K和结果写回，而不是只继续扩大tile。流水比例不等于可直接扣除的耗时。
3. **8个routed加1个shared的联合MLP。** 同shape下，gate/up任务可由16变18、down由64变72，在20Cube上可能填尾部空槽。只是调度假设；共享权重可能为NZ，必须正确处理两种布局，并保留routed加权、shared门控和最终相加的BF16边界。当前尚未接入。
4. **通信等待与图外间隙继续压缩。** 目前peer链路任务本身已较小，带宽不是解释0.5ms等待的充分依据；应在正确Notify协议下减少到达差并寻找合法重叠，避免再次启用已证明净收益不足的shared多流。
5. **decode达到目标后，再系统优化TTFT。** 核查两个prefill chunk、有效M/N/K、padding、权重布局代价和图外调度；保留有效工作口径，不能以硬件FLOPs增长证明prefill更高效。

这些是后续待验证方向，不是本报告的已完成成果。r31整理时任务曾按用户要求暂停；此段保留当时状态。后续已恢复，当前以顶部r90及STATUS为准。
