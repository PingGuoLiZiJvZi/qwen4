# Qwen4-35B-A3B：DFlash 数据、训练、部署与验收方案

编制日期：2026-12-11 UTC。工作目录：`/home/apo/qwen4`。本方案对应本地 **`/data1/apo/Qwen4-35B-A3B-Uncensored`**，不是泛指任意 Qwen3/Qwen4 35B 权重。用户所称 Qwen4-35A3B 以下均指这一 teacher。

本轮交付是调研和可执行的工程计划，**没有启动正式训练、大批采集、修改模型/服务配置或重启在线服务**。标为“拟开发”的目录、配置键和训练入口是设计交付物，不是当前已有命令。

## 1. 推荐决策与最终目标

以已验收的 **BF16 raw-HC 离线 trace** 为数据源，构建 Qwen4 专用 DFlash adapter；沿用 Speculators 的原始 DFlash `sample_from_anchor=False` 约定，首版使用 **3 个 HC taps `[1,19,37]`、3 层 dense drafter、hidden=2048、block slots B=8（7 个草稿）**，先以 B=4 打通正确性。teacher、原 tokenizer、embedding、LM head 冻结；只训练 HC 投影和 drafter，先 hard CE，再评估 soft 蒸馏是否值得。所有尺寸、超参是首轮候选，不是已证明的最优值。

训练主线建议是**从固定版本 Speculators 中复用 DFlash 结构/attention 语义，增加本地 dataset、HC 和 Ascend adapter**，不直接运行未适配的 upstream CLI。DeepSpec 作为 CE、衰减权重、训练器与验收的第二份参考；不要混用其不同 anchor/label 约定。可先做小规模纯 PyTorch/torch-npu 正确性实现，验证后替换 attention/loss 后端；若 NPU 训练后端投入超出预算，可将相同已冻结的离线 trace 和共享权重转到 CUDA 训练，但 NPU 部署闭环仍不可跳过。

**最先接通采集→训练 mask→运行时 HC/context 的语义闭环，再扩量。** 本地已有通用 Ascend DFlash 推理代码；缺口是 Qwen4 的 HC 边界和宽度等专用适配，不能简单判定“完全不支持”，也不能认为换个 speculative 参数就已支持。

最终产物应包括：可复现数据清单、训练代码/环境锁、checkpoint 与完整状态、导出模型、Qwen4 推理 adapter、严格正确性证据、真实任务的吞吐/延迟/质量报告，以及可回退至当前 MTP K2 的启动配置。

## 2. 当前资产与证据边界

| 项目 | 当前事实 | 不能据此声称什么 |
|---|---|---|
| 采集入口 | `./qwen4.sh trace collect/replay/verify` 已实现；独立 teacher，不读取在线 `config.env` | 不是在线 HTTP 导出 hidden states |
| 默认 cache | schema `qwen4-dflash-hc-v1`，raw HC 三层＋最终 head input | 不是 upstream trainer 的原生缓存格式 |
| 真实采集验收 | 398 tokens、2 条样本、4 chunks，实际验收层 `[0,1,19,37,39]` | 不是大规模/长上下文采集性能验收 |
| HC 数值检查 | 40 组 TP/层/chunk 检查，80 个抽样 HC 行误差0 | 不是每个位置、每种配置逐位等价 |
| head 回读 | 每 rank 8 个抽样行，top1 和对应 logit 零误差 | 不是全词表逐行逐项比较 |
| CPU 回归 | 现有验收记录为46项通过 | 不代表 DFlash trainer 或 NPU backward 已完成 |
| loader smoke | 同 chunk/跨 chunk token 对完成 CE 反传，梯度有限且非零 | 不是 block diffusion attention 或训练质量证明 |
| 推理框架 | vLLM / vllm-ascend 源码有 DFlash、非因果 attention、ACL graph 路径 | Qwen4 selected HC 输出和 staging 还需专门接通 |
| 现有性能基线 | README 的 r130 MTP K2 正式单次 227.212616 tps，4K+4K | 重复 benchmark 的接受率不能代表真实聊天 |

直接证据：[采集器说明](deployment/dflash_trace/README.md)、[双卡验收](deployment/dflash_trace/validation/README.md)、[真实训练读取 smoke](deployment/dflash_trace/validation/train-reader-smoke.json)、[manifest](deployment/dflash_trace/validation/teacher-data/manifest.json)。历史调研见[采集契约](deployment/research/dflash-trace-20261211/调研与采集契约.md)。真实小样本是验收数据，不进入正式训练集。

本轮重新阅读了当前实现与验收文件，未仅依赖会话记忆。数值与接口均以当前文件为准，不能把早期未完成版本当成最终采集器。

## 3. 资料来源、版本与实现选择

使用固定提交进行复现，不声称这些提交就是上游最新版本：

| 来源 | 固定提交 | 对本方案的作用 |
|---|---|---|
| DFlash 作者 z-lab/dflash | `1a3834c3bcadca24a3b996ef102ec8dd957514a0` | 原始 block diffusion、多层 context、推理对齐；快照以推理为主 |
| vllm-project/speculators | `66722712003b270b07ac01af75ac73b3f521ccb6` | 主参考：DFlash backbone/anchor mask、训练/保存契约 |
| deepseek-ai/DeepSpec | `005e03b81cec38b7da6399833d609ee89a2587f2` | 第二参考：hard CE、位置衰减、offline cache、训练管理 |
| 当前本地 vLLM/vllm-ascend | 逐文件指纹，不能仅用 git HEAD 表示本地修改 | NPU 推理接入与 HC 真正运行边界 |

[原资料 URL 与固定提交](deployment/research/dflash-trace-20261211/source-urls.json)、[既有来源校验值](deployment/research/dflash-trace-20261211/evidence-manifest.json)。本轮另下载了固定版本的 [Speculators 训练教程](deployment/research/qwen4-dflash-training-20261211/sources/speculators-train.md) 和 [anchor attention 实现](deployment/research/qwen4-dflash-training-20261211/sources/speculators-attention.py)；下载状态、URL 和 SHA256 见[外部证据](deployment/research/qwen4-dflash-training-20261211/external-evidence.json)。backbone 与论文 HTML 的补充下载未完整成功，未将残缺内容作为证据；不影响从已保存作者模型、完整训练核心和 attention 源码核对方案。

不同实现不能简单拼接：

- Speculators 原始 DFlash 默认 slot0 为已知 anchor，不监督；B slots 产生 B−1 drafts。训练教程示例 lr=3e−4；其 flex attention、编译和 fused loss 不能假定直接适用于 Ascend。
- DeepSpec 的 DFlash 示例为5层、block7、5个 taps、512 anchors、lr=6e−4、10 epochs、gamma=4、CE-only；关闭 Markov/confidence 头。它的标签索引是 anchor+1…anchor+B，不能原样套到本方案的 B slots 定义。
- DFlash2 的卷积/selector 与 DSpark 的 Markov/confidence 分支不属于首版范围。上游 DFlash2 的实验性训练支持不能充当原始 DFlash 的成熟配方。
- 公共 Qwen3/Qwen3.5 的 drafter 可以参考结构或初始化非共享层，但**不能替换本地 teacher 绑定、词表与 HC 投影**；名称接近并不构成兼容证明。

## 4. Qwen4 专用模型契约

当前 checkpoint 配置：40 blocks，hidden_size=2048，HC=4，残差宽8192，词表248320；30 GDN/10 QSA，PLE 在特定层生效，Engram ngram=3；最终 head input 为2048维。teacher attention 的 head_dim=256、Q heads=16、KV heads=2；**这些 teacher 参数不必照抄到 dense drafter**。

### 4.1 HC taps 与 flatten 顺序

默认采集：`target_hc[T,3,4,2048]`。每个 token 按 `layer → HC stream → channel` 展平为24576维，再通过可学习 `P:24576→2048`。不同层号、顺序、归一化定义都会改变模型身份；导出 checkpoint 必须声明。

block output 的定义：本 block 最后一个 MLP 的 HC combine 已完成、下一 block PLE/mixing 尚未发生。当前 decoder 返回 `(hidden_states, block_output, injection)`，第一项不是完整 block output。采集器借用下一模块真实 combine 的物化结果；部署也必须匹配同一边界。不要自行额外 combine 消费 peer 协议。

初版不对4路求平均、不随意保留一路，不在数据生产阶段做可学习压缩。后续若用分层低秩投影或更少 taps，需做模型精度和运行成本消融。

### 4.2 head 和 embedding

训练前仅从 checkpoint index 精确抽取原 text embedding 和 LM head，不加载整35B teacher到训练设备。两者均为 `[248320,2048]`，`tie_word_embeddings=false`，不能把两份权重误绑定。索引键必须在实际 checkpoint 中查询，不能猜文件名或参数前缀。保存共享权重指纹、原 tensor key、dtype、分片来源。

- `teacher_head_input[t]` 已是最终 HC mixer 输出，直接乘原 LM head；其后**不能再加普通 Qwen3 final RMSNorm**。
- teacher label 分支的 verifier norm 使用 Identity/专用 adapter；student drafter 的最终 norm 则是可训练模型的一部分，不能一并删除。
- embedding/head 冻结，但 student head 的线性运算仍须保留对 drafter hidden 的梯度；不能用 `no_grad()` 包住整个 student head。
- full-vocab 首版不训练 t2d/d2t 缩词表；后续若缩词表，需要所有 Qwen4 思考/工具/特殊 token 的覆盖与完整采样协议证明。

### 4.3 mask token

首版优先采用**drafter 独立可学习 mask embedding**，配合运行时支持的 `mask_embedding`；不是扩充 teacher 词表。仍需为运行时输入指定一个合法的占位 ID，在查询 mask slots 替换 embedding，不能全局修改共享 embedding 的该行。当前运行时参数名为 `model.mask_embedding`，加载器可读 `mask_embedding.pt`（包含 `embedding` 和匹配的 `mask_token_id`）；导出时以当前加载器核对，而不虚构 `mask_hidden` 配置。选择前枚举当前 tokenizer special IDs，确认 sentinel 不会与实际 anchor 的替换规则冲突。只在明确标记的 mask slot 替换，加入 anchor 恰好为该特殊 ID 的回归。

如选用普通固定 mask ID/embedding，必须在训练与导出中固化，并验证运行时的实际分支。不能沿用 Qwen3 示例151669，不能无审核使用 EOS。mask embedding 初始化可为零/小方差随机，记录 seed，首轮择一固定。

## 5. 训练/推理对齐：具体 block 定义

原始序列 `x[0:T]`，H[t] 包含 x[t]；第t行 head input 预测 x[t+1]。采集保存的行全部 unshifted。

本方案以 a 为已知 bonus token 的位置：

```text
teacher context: H[0], H[1], ... H[a-1]     # 不允许 H[a] 或未来
query slots:    x[a], MASK, MASK, ... MASK  # 共 B slots
query positions: a, a+1, ... a+B-1
labels:         IGNORE, x[a+1], ... x[a+B-1]
draft count K = B-1
```

slot0 token 已知，不是一次“草稿命中”，接受率分母不能计入它。anchor 来源是当轮主模型已采样/提交的 bonus token，而不是让草稿假装再次正确预测已知输入。

每个 query 只能读**同文档、位置 < a 的 context**和**同一个 synthetic block 的 query slots**；query block 内为双向 attention。不得读其他 anchor block、未来 context、padding 或其他文档。context K/V 如何生成必须匹配参考实现与运行时，不把非因果 mask 错施加给原序列的 teacher 特征。

关键无泄漏测试：固定合法前缀和 anchor，改变/随机化 H[a:]、其他文档特征、其他 query block，当前 block 输出不应变化；修改 H[a−1] 应允许变化。逐层执行、包含多 anchor 和 padding 测试；只在第一层 mask 正确仍可能因后续 context 更新串漏。不能把未来真实 label token 作为 mask slot 的输入。

loss 仅作用在 `j=1..B−1` 且 `a+j<T`、同文档、`loss_mask[a+j]=1` 的目标。样本末尾不足B时逐位置 mask，不能越界/循环取余。assistant EOS 可监督；user/system/模板预填思考标记按采集 mask 排除。anchor自身可以在 user→assistant 边界附近，只要所预测目标有效；工具结果正文不因相邻assistant而自动变成监督目标。

若启用 soft teacher labels，预测 x[a+j] 对齐 `teacher_head_input[a+j−1]`，**不是第 a+j 行**。chunk 127→128 是合法跨存储片段的监督；不同 record/document 的末尾→开头永远不合法。

纯文本存有3轴 M-RoPE。校验三轴相同后，dense drafter 可用单轴真实绝对位置；teacher 保留原位置布局。drafter自己的 RoPE参数单独配置并贯穿训练、导出、部署；不能因为 teacher theta=1e7、partial rotary=0.25，就未经验证照抄或任意改成 Qwen3 缺省值。首版候选为 dense head_dim128、full rotary、theta1e7；需先做相同位置训练/推理数值对照。训练4K不构成1M适用证明。

## 6. 数据方案与采样分布

先固定预期用途：当前是编程 agent、工具、多轮、中文普通问答以及 thinking/non-thinking 的混合服务。若主要用途变更为其他领域，应调整下面比例。所有比例是**完整序列 token 预算**的初始建议，不是按请求数平均。

| 类别 | 首轮比例 | 需要覆盖的真实特征 |
|---|---:|---|
| 代码/软件工程 | 35% | 多语言、补丁、解释、测试、长代码输入；不能只有 HumanEval 短题 |
| 工具/agent多轮 | 25% | 实际服务模板支持的工具声明、调用、返回、恢复与多轮状态 |
| 数学/推理 | 20% | 中英文、多步与真实思考链；不删去thinking tokens |
| 通用/中文/领域问答 | 20% | 摘要、写作、气象等实际需要；不能把验收气象提示当正式分布 |

推理模式初始按实际使用流量定权，缺少统计时可从 thinking 60% / non-thinking 40% 起步，并独立分桶报告。effort固定支持的 `high/low/xhigh/off`，不传原生不支持的 `medium`。采样覆盖 temperature0和0.6的常用场景，精确记录 top_p/top_k/seed/最大输出/终止原因；不把不同参数输出混成未标注同分布。全量比例调整依据正式前的小规模质量统计。

当前 collect 输入是纯文本 messages；复杂工具对象、完整 tool schema、tool-call metadata 并未因存在 role spans 就自动受支持。工具轨迹先用同一原生 renderer/在线接口生成**精确 token records**及 masks，再走 replay；该工具数据转换器为拟开发项，不能仅把工具JSON粘到user文本冒充已覆盖工具调用。不能从生成后的文本重新分词还原控制 token。

优先真实 teacher on-policy回答。已有人工/别模型回答可用于 prompt 来源，但应由当前teacher重新生成最终assistant轨迹；保留合法多轮历史与来源标记。实际目标用户的私有代码/聊天需授权并去敏，不默认记录现有chat。

去重/划分先于扩采：按原始来源ID、prompt家族、仓库/题目、模板、近似文本分组，建议 train/validation/test=98/1/1；锁定测试组且不得再流回训练。跨shard做 token/hash/近重复检查，不能只依赖同manifest的重复拒绝。公开benchmark及其改写家族从训练排除；数据许可证、代码授权和派生限制写入data card。

质量统计：有效assistant tokens、reasoning/final/tool占比、语言、上下文长度、生成长度、EOS/length finish、截断思考、重复n-gram/循环、异常控制token。保留原始artifact，过滤在发布的索引中完成并给原因，不改写已提交cache。特别剔除性能bench的32-token片段循环型样本。

## 7. 规模、长度与磁盘预算

默认3层HC＋head的BF16主payload：`2*(3*4*2048+2048)=53,248 bytes/token`。实际还包括 position/token/mask、元数据和文件头；需预留至少20%空间，另保留checkpoint、临时文件、语料和日志。

| 累计完整tokens | BF16主payload | 用途/升级条件 |
|---:|---:|---|
| 398 | 现有五层验收约32.7MiB | 仅验证，不能训练成品 |
| 0.1M | 4.96GiB | 首个无泄漏/过拟合与部署闭环 |
| 1M | 49.59GiB | 初步超参、长度/模式分桶 |
| 10M | 495.91GiB | 第一轮正式质量/性能候选 |
| 50M | 2.42TiB | 有接受率与吞吐改善证据后扩量 |
| 100M | 4.84TiB | 正式容量规划，不能默认必须采这么多 |

当前只读 `df`：工作区分区余约240GiB，`/data1`余约28TiB；这是2026-12-11的快照，不是长期容量承诺。**正式采集显式指定 `/data1/apo/qwen4-dflash/...`，不要默认写根分区。** 输出目录不必搬进外层git；仓库只放配置、代码、索引和报告。

长度课程建议：先总长≤8K，主体在2K–8K；闭环通过后加入8K–32K（完整前缀），再单独评估64K/128K。1M属于后续独立里程碑：单条1,048,576 tokens主payload约52GiB，而且当前replay接口要求 T+1≤max_model_len，不能刚好填满1M再指望额外生成预算。不要默认首版采1M，也不要把短样本拼接当真实长上下文分布。

吞吐/工期不拍脑袋：同一次teacher进程处理一批 prompts，累计≥数十条实际任务后记录生成tokens/s、replay tokens/s、写盘GiB/s、成功率、峰值HBM/host RAM。总耗时按各长度桶 `Σ(Tgen/rgen + Treplay/rreplay)`加启动、I/O与失败重试估算。既有398-token验收不能支撑“每天能采多少”的结论。

一个epoch读取100M raw cache至少4.84TiB；5epochs约24.2TiB。若有效读取2GiB/s，单次全读的理想I/O下界约41分钟，不含训练及随机读。选择anchor不自动减少完整文档context读取；缓存、长度桶和顺序shard可降低开销。

## 8. 现有采集命令与正式分片约定

下面命令都调用**现有入口**，但示例正式输入文件需按上节准备。8、9必须空闲且未挂载到其他运行容器；launcher会拒绝冲突，不会自动停服务。不要在启动后修改源码/权重。

```bash
cd /home/apo/qwen4
./qwen4.sh trace collect --help

# 首轮 pilot；建议一个文件里放一批提示，避免反复启动。
./qwen4.sh trace collect --devices 8,9 \
  --input prompts-pilot.jsonl \
  --output /data1/apo/qwen4-dflash/traces/pilot-v1 \
  --layers 1,19,37 --max-model-len 16384 \
  --chunk-tokens 2048 --max-tokens 4096 --temperature 0.6

./qwen4.sh trace verify \
  --output /data1/apo/qwen4-dflash/traces/pilot-v1

# 原配置与输入不变，明确续跑；不会覆盖半成品。
./qwen4.sh trace collect --devices 8,9 \
  --input prompts-pilot.jsonl \
  --output /data1/apo/qwen4-dflash/traces/pilot-v1 \
  --layers 1,19,37 --max-model-len 16384 \
  --chunk-tokens 2048 --max-tokens 4096 --temperature 0.6 --resume

# 外部工具轨迹经正确转换成精确token records以后：
./qwen4.sh trace replay --devices 8,9 \
  --input exact-tool-trajectories.jsonl \
  --output /data1/apo/qwen4-dflash/traces/tools-v1 \
  --layers 1,19,37 --max-model-len 32768 --chunk-tokens 2048
```

collect要求 prompt长度＋max_tokens＋1≤max_model_len，且逐行max_tokens可覆盖CLI；replay要求T＋1≤max_model_len。不静默截断、不补齐回答、不混MTP拒绝行。需要逐字节checkpoint证明时初次加 `--hash-weights` 并全程保持兼容；默认的index SHA＋size/mtime不是权重逐字节哈希。

正式数据按批建立多个不可变manifest，再由拟开发的 `dataset-index.json` 汇总路径/manifest SHA/split/group和token统计；runner当前面向一个输出目录。新数据与既有已提交shard分离，不为扩量修改已提交旧数据。磁盘不足、进程中断时保留已提交样本及trajectory；半成品移到隔离目录后按README恢复，不直接覆盖/拼接。

`target_hc`、`teacher_head_input`、token、mask、位置、角色、sampling、所有指纹均保留；训练epoch只读，不重复teacher。采集当前同步有界落盘，没有异步DMA吞吐保证；只有数据生产时间成为实际主瓶颈，才单独优化采集流水。

## 9. 训练 loader 与打包策略

使用 `deployment/dflash_trace/dataset.py` 的校验能力作为只读入口。首次导入逐文件全哈希；正式训练可在可信不可变数据上先生成已校验索引，再按运行策略减少重复SHA开销，但保留shape、dtype、位置和token边界校验。不能为了速度跳过所有语义检查。

拟开发 collator 的输入单位是**完整record/document**，不是单个 safetensors chunk；延迟加载/内存映射、长度桶、跨chunk聚合、CPU pinned buffer和预取应有界。默认2048-token chunk约104MiB；重组8K文档约416MiB，过多workers/预取会迅速占host RAM。

首版batch=1 document，暂不packing多个document。返回 `[1,T,24576]` context、IDs、原始loss/reasoning mask、位置、document边界，再选择anchors与构造block layout。后续packing须重新分配全局document IDs，不能把所有record内的0直接连起来。loss按**所有有效目标的权重和**归一化，DDP要跨rank汇总denominator，不能均摊含大量padding的rank平均loss。

长样本采用完整prefix或与部署一致、已明确定义的context window；简单随机截一个4K片段并丢掉前缀会改变drafter可见上下文，必须标注为不同训练策略。相同teacher HC带有更长前缀信息并不意味着drafter的context KV也拥有该前缀。首版不对历史context作未经验证的裁剪。

## 10. Drafter 架构与初始化

| 配置 | 首版候选 | 原因/约束 |
|---|---|---|
| target taps | `[1,19,37]` | 与默认cache一致，GDN/QSA/GDN；不是已验证最优 |
| target feature width | 8192/tap，concat24576 | 需独立于teacher hidden_size2048声明 |
| projection | Linear24576→2048 | 约50.33M参数；先不低秩压缩 |
| dense blocks | 3；对照5 | 先控制draft延迟，再以接受率决定深度 |
| hidden/MLP | 2048/8192 | 不复刻teacher MoE/GDN |
| Q/KV heads、head_dim | 16/2、128 | dense drafter独立GQA，不能误用teacher256 |
| query block | 正式候选B8/K7，闭环B4/K3 | 对照B4/B8/B16，必须以实测净收益选择 |
| norm | drafter内部RMSNorm可训练 | teacher-head-input分支不用再norm |
| embedding/head | 原teacher的两份独立冻结权重 | 全词表，保持词义和输出映射 |
| 初始化 | projection/dense层可复现随机初始化 | 不声称可直接复制GDN/MoE块；合适dense权重暖启另做消融 |
| mask | 独立可学习embedding | 与部署导出/slot替换完全一致 |

按忽略bias/norm的上述尺寸，单层attention约9.44M、MLP约50.33M，3层加projection约229.64M可训练参数。5层约349.18M。共享embedding、head各约508.56M参数，每份BF16约0.947GiB，合计约1.89GiB；它们不需要Adam状态，但student head仍产生backward。

首版先不挂teacher MoE/Engram/PLE至drafter，不加载teacher全部参数做在线训练。若后续发现raw HC的各流尺度问题，比较concat后RMSNorm/分流norm或低秩投影；每种变换都要同步更新部署契约。

## 11. 损失、超参和训练日程

首先使用 weighted hard CE：

`L = Σ(valid[a,j] * exp(-(j-1)/gamma) * CE(logits[a,j], x[a+j])) / Σ(valid[a,j] * exp(-(j-1)/gamma))`，j=1…B−1，gamma=4为参考初值。注意此处指数从**第一个被预测位置**起，不能不经对照照抄另一实现包含anchor的索引。

首轮建议 AdamW，lr=3e−4，warmup=4%实际optimizer steps，weight_decay=0，grad_clip=1，BF16计算、FP32 loss/归一化/optimizer统计。固定beta/epsilon/调度与seed到配置；用小数据对lr1e−4/3e−4进行有限比较，不把DeepSpec6e−4或教程5epochs当通用最优。

- 正确性阶段：T≤1024，B4，anchors16，单卡，几十到几百个optimizer steps；记录有效监督量，不以单一loss下降通过。
- 学习验证：0.1M–1M tokens，T≤8K，anchors64→128，过拟合少量固定样本，再保持独立holdout；确定训练确实提升prefix接受长度。
- 正式10M：B8，anchors128起，按HBM调整到256；batch1 document/卡，梯度累积例如8卡×1×8=64文档/optimizer step。文档长度可变，另报有效目标tokens/step，按预算决定步数。
- 先训1epoch，看holdout接受率和真实engine延迟再决定继续到3–5；不盲目10epochs。保存best-loss、best-acceptance、best-wall-TPS候选，最终以真实目标分布净收益择优。

如hard CE已学到但temperature0.6接受率仍弱，再加入teacher soft CE/KL或TV消融，明确loss权重与teacher温度。teacher logits只对被监督行从已存head input计算，不对全T展开V；teacher分支no_grad。hard轨迹labels是对生成分布的采样监督，不能当成完整p_teacher。

## 12. Ascend 训练后端与资源安排

本机为910B4、每卡64GiB；设备分配需在执行时重查。先用一张独占空闲卡跑最小forward/backward，再用2卡HCCL DDP核对梯度，最后扩卡。在线服务的10、11不因计划默认释放；采集8、9也须检查挂载占用。不能在同卡同时teacher采集与训练，不能启动多个重复teacher来躲避同一进程内部批处理。

训练环境与服务镜像分离，记录Python/torch/torch-npu/CANN/驱动及上游依赖锁，不在服务容器里pip升级。主要待验证点：

1. CUDA `.cuda()`/NCCL/FlashAttention/Triton fused loss替换为可用NPU路径；HCCL初始化、BF16 backward及DDP resume。
2. `simple_flex_attention`/`torch.compile(create_block_mask)`默认CUDA假设不能原样使用。小shape以PyTorch eager/SDPA显式bool mask做数值参考，确认其True/False语义；大shape使用Ascend支持任意block mask与backward的attention后端，或实现per-anchor ragged/block-sparse算子。
3. 不允许以普通 causal=True 替代block双向attention；不允许把自定义mask静默忽略。attention输出及q/k/v梯度都与小shape FP32参考比较。
4. per-anchor实现应避免物理复制全部context K/V给每个anchor。context投影和K/V只算一次，query blocks按组/分块处理；kernel若跨anchor复用context需保证mask与梯度累加正确。
5. 若标准NPU算子性能/内存不达标，允许深入AscendC实现训练attention/分块head-loss，不把“只能写Triton”当约束；先建立正确参考、shape和读写/FLOP模型，再决定专用kernel。

内存账本：约230M训练参数的BF16权重＋梯度＋FP32 master＋Adam两组状态，按16bytes/param粗算3.42GiB；具体optimizer可能多临时副本。再加约1.89GiB冻结共享权重、输入cache、激活、梯度checkpoint、logits、通信和allocator余量。不能据静态权重就断言大shape一定装得下。

B8、anchors512时，有效draft slots3584，单份全词表logits BF16约1.66GiB、FP32约3.32GiB，soft标签/梯度可能再翻倍；采用按slot分块的head+CE，保留对input hidden的梯度。首版不需要实现全词表并行通信；若增加TP head，要证明全词表softmax归一化与精确梯度。

attention参考若Q=4096、KV=8192、16头，单份BF16scores约1GiB/层，训练还要保存/重算中间值。因此anchors512不是免费提高利用率，不能直接把上游默认值搬上NPU。峰值HBM以实际step测量，目标预留≥15%并评估多长度桶。

CUDA备选仅替换训练后端：同一raw cache、冻结共享权重与contract、相同标签/mask不变，验证导出数值再传回NPU。不是用另一teacher重新生成导致训练/部署脱节。

## 13. 推理接入：Qwen4 必须补的接口

当前可复用源码：

- `src/vllm/vllm/model_executor/models/qwen3_dflash.py`：draft结构、mask_hidden、context projection；`target_hidden_size`可覆盖fc输入宽度。
- `src/vllm/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py`：context/query两段、aux staging、context cache。
- `src/vllm-ascend/vllm_ascend/worker/v2/spec_decode/dflash/speculator.py` 及 `aclgraph.py`：Ascend input/attention/graph适配。
- Qwen4：`src/vllm/vllm/models/qwen4_exp/amd/model.py`、`src/vllm-ascend/vllm_ascend/models/qwen4_exp/model.py`、`hc_fused.py`。

必须实现的适配：

| 缺口 | 计划 | 验收证据 |
|---|---|---|
| selected HC aux 输出 | 在真实combine后输出指定taps，仅已提交行，维度8192 | 与同token replay features对齐 |
| staging宽度 | 不再硬编码L×`get_hidden_size()`=6144；显式24576 | prefill/decode/graph相同shape和有效行 |
| target/draft config | 分开target_hidden_size8192与draft_hidden2048；层号/顺序写入 | checkpoint config和fc尺寸一致 |
| Qwen4非标准target | 接通模型辅助hidden能力/runner返回，不仅注册model名 | 完整context输入而非普通hook首Tensor |
| M-RoPE/positions | teacher三轴保留；drafter选择的真实单轴不重置 | 多chunk、prefill→decode、长上下文对照 |
| accepted-prefix缓存 | commit只保留主模型接受行，拒绝候选全部回滚 | 0/部分/全部接受、EOS/取消/新请求 |
| QSA/GDN/PLE/Engram | verifier多token路径保留正确metadata及状态回滚 | 输出/状态与无spec teacher严格比较 |
| draft mask/shared权重 | 导出mask_embedding与原embedding/head身份匹配 | 导出前后draft logits对齐 |
| FULL graph/peer | 初期eager正确后再固定输出/staging；不靠Python hook采运行图 | replay有效行、无stale数据/重复peer握手 |

已有MTP K2证明部分target多token验证路径能运行，但K7/K15需要新的shape、状态容量、padding、rollback验证。现有小query优化可能只覆盖M≤3；超过形状不能把旧吞吐线性外推。Qwen4混合recurrent状态可能让长block verifier成本上升，是选择B的重要约束。

部署配置片段**仅为适配完成后的接口目标，不是现在可直接运行的承诺**：

```json
{"method":"dflash","model":"/data1/apo/qwen4-dflash/exports/EXPERIMENT","num_speculative_tokens":7}
```

必须经当前版本SpeculativeConfig确认block、target_layer_ids、mask_token_id、architecture、draft TP等字段真实解析；不私自构造未验证的启动参数。先测draft TP1（通用默认），与TP2通信/权重共享比较。在线MTP与DFlash作为两种独立启动配置对照，不叠加成未经支持的双draft链。

## 14. 正确性与评测协议

### 14.1 必过正确性门槛

- 数据：完整manifest verify、split去重、token/mask/位置/角色对齐；新增较长样本跨chunk与native模板验证。
- 训练：小shape FP32 mask和梯度参考；future/document/anchor隔离；最后位置不越界；checkpoint resume恢复optimizer、scheduler、sampler/anchor RNG和全rank状态。
- feature：相同精确token串，离线采集与部署taps对齐；chunked replay与在线状态的BF16误差单独量化。现有head回读只验证落盘，不等于在线/离线整网一致。
- 导出：权重键、fc方向、taps顺序、mask_embedding、norm、RoPE、embedding/head哈希，导出前后同输入draft logits比较。
- verifier：greedy下同teacher、同模板、相同确定性约定，最终接受输出ID与无spec teacher一致；采样下按正确拒绝采样/残差分布，不能把固定seed逐token相同当随机采样正确性的唯一标准。
- 生命周期：首token、EOS、长度截断、取消、请求复用、batch>1、部分/零接受与缓存回滚；未通过就不能上线。

### 14.2 分层指标

训练记录token加权CE、各draft位置CE/top1、prefix正确长度、各模式/领域分桶；离线top1高不直接等于采样接受率高。运行时记录每位置累计接受率 `P(至少接受j个)`、条件接受率、总accepted/总proposed，以及含bonus的每轮推进。不能把slot0的已知anchor计成“第一草稿接受率100%”。

固定K、忽略末尾EOS等边界时，平均推进约 `E[A]=1+Σ_{j=1..K}P(接受长度≥j)`。端到端近似 `TPS=E[A]/(Tdraft+Tverify+Thost+Tcache)`，阶段可能重叠，正式使用墙钟与联合时间线测量，不能重复相加重叠区。B更大只有提高接受推进超过轮时增加才更快。

对照三组：无spec teacher、当前最佳MTP K2、DFlash B4/B8/B16。保持BF16/TP/输出语义/任务相同。采集与训练不同时占用被测卡；先warmup一次不计，再同一批任务至少3次串行热请求，报告分布、总输出tokens/总decode时间及逐请求均值，不只挑最高一次。

正式至少包括：真实代码/工具/通用/数学各桶，temp0与0.6、thinking on/off、不同长度；自然EOS任务报告真实性能，另保留精确4K输入+4K输出受控长请求协议。4K+4K不短测替代，但不能通过重复答案/关闭自然结束后伪造任务质量。TTFT是否包含prefill、draft预填和首token，decode TPS分子是否扣首token都沿用并明确现有测试定义。

质量项：工具格式合法率、调用参数、代码通过率/解题质量、截断率及思考完成率；严格spec验证不应改变teacher分布，但不正确的采样/stop映射会破坏它。trace/profile只在最终候选需要分解时间时做一次联合窗口，不为每个小改动重启服务。

首版成功门槛建议：全部正确性通过，holdout接受长度高于未训练drafter，真实任务加权decode TPS胜过MTP K2且TTFT/内存无不可接受退化。至少报告置信范围与分桶，若优势低于测量噪声，不算已提升。不先承诺250tps或固定倍数；227tps是既有特定bench结果，不是所有任务的达标线。

## 15. 分阶段任务、产物与停止条件

| 阶段 | 工程内容 | 产物/通过标准 | 不通过时下一步 |
|---|---|---|---|
| P0 冻结契约 | 固定taps/B/标签/mask/positions/teacher身份，抽共享权重 | contract版本、权重manifest、小shape对照 | 不扩大采集 |
| P1 双端闭环 | 专用dataset/collator、HC projection、block model；推理eager aux/staging | 0.1M pilot、可过拟合、无泄漏、导出→NPU生成 | 分清data/梯度/部署错位后修复 |
| P2 NPU训练 | attention backward、分块head-loss、2卡DDP/resume | 可重复训练step和峰值HBM/时间账本 | 使用正确小shape路径或CUDA训练备选 |
| P3 1M筛选 | lr/depth/B有限对照，独立holdout | 按接受推进/轮时选择主配置 | 不盲目堆epochs/data |
| P4 10M正式 | 真实领域/模式/长度覆盖，稳定shards | best checkpoint＋数据卡/训练卡 | 质量/接受未增时排查分布与loss |
| P5 部署优化 | eager→ACL图，context KV更新、状态回滚、shape优化 | 精确输出/分布、真实wall-TPS、TTFT和内存报告 | 保留MTP，定位净收益缺口 |
| P6 扩量/长文 | 50M/100M、32K以上课程，必要时projection/layers消融 | 每次有独立增益和预算依据 | 不宣称短训练支持1M |

优先级不能反过来：不得先采100M再发现trainer/运行时不接受24576维HC。每阶段一次加载承载整批验证/评测，尽量复用训练进程和checkpoint；仅模型/图配置改变时安排一次服务重启。所有在线替换在独立候选和回退方案准备完成后执行，本方案本身不授权现在替换现有服务。

## 16. 拟开发文件和配置契约

以下均是后续开发清单，**当前没有这些训练命令**：

```text
training/qwen4_dflash/
  config.py                  # typed model/data/optimizer/runtime contract
  dataset.py                 # existing cache adapter, multi-manifest split index
  collator.py                # complete document, anchors, positions and block mask
  model.py                   # raw HC projection + dense draft layers
  attention.py               # reference + Ascend backend with backward
  losses.py                  # hard CE / optional soft teacher loss, chunked vocab head
  shared_weights.py          # checkpoint index extraction and identity
  train.py                   # torch-npu/DDP, exact resume, metrics
  evaluate.py                # heldout prefix metrics and export parity
  export.py                  # Qwen4 deployment config + weight mapping
configs/dflash/qwen4_hc_v1.yaml
```

配置至少包含：teacher权重/模板/代码身份、data manifests及hash、layer_ids、boundary、feature_shape/flatten_order、target_hidden_size8192、draft_hidden2048、block_slots与draft_count、sample_from_anchor=false、mask ID/embedding策略、teacher-head-input语义、RoPE配置、训练attention规则、loss/衰减、anchors采样/seed、领域/模式权重、dtype/optimizer/DDP、训练步预算、checkpoint/resume和评测协议。

运行日志统一记录：step/optimizer-step、global有效target tokens、读入完整tokens、各位置loss/accept、学习率、梯度范数、非有限检查、峰值显存、数据/前向/反向/通信/head/optimizer时间。参数量与性能预测需由实际shape的FLOP/字节和kernel利用率估算后再实测校准，不凭试错宣布某种流水一定快。

checkpoint同时保存：可训练状态、optimizer/scheduler、scaler（若使用）、sampler和anchor RNG、全rank RNG、global step、已消费文档/索引位置、配置和数据manifest哈希、环境版本。部署导出可省冻结共享权重，但必须显式绑定并验证teacher身份；对外发布还须说明依赖哪些原始权重/许可证。

## 17. 风险清单与决策依据

| 风险 | 触发信号 | 应对 |
|---|---|---|
| HC边界/shift错位 | loss能降但prefix接受差，离线/在线features不等 | 先查combine、位置、label和teacher norm，不先加数据 |
| future leakage | 离线异常高接受、部署崩塌 | 多层future扰动与跨anchor/document测试 |
| 分布偏差 | bench高、chat/tool低 | 去重复bench，按真实采样/模式/任务重新配比 |
| draft太贵 | 接受增长但TPS下降 | 降深度/B、优化context复用，按E[A]/轮时择优 |
| long-block target变慢 | K7验证耗时/padding陡增 | 检查Qwen4小query优化边界及recurrent rollback |
| 词表投影/attention OOM | anchors增大后峰值暴涨 | 分块head-loss、减anchors、梯度checkpoint/分块attention |
| 训练后端不兼容 | CUDA-only编译、mask/backward失败 | 先正确参考，再NPU专用后端；保留CUDA训练备选 |
| 数据量/读取超预算 | 根盘空间不足、I/O饥饿 | /data1不可变shards、完整token预算、按证据扩量 |
| 1M误承诺 | 4K训练却部署1M无验证 | 独立长文课程/位置/KV/资源评测，不以配置上限代替 |

## 18. 完成定义与本轮交付

本方案完成的含义是：基于当前真实采集器资产，给出可定位来源的模型契约、数据/资源预算、训练与部署适配清单、具体先后顺序、命令边界、验收和风险，而不是宣称已经训练出了DFlash。

本轮已完成：当前采集/验收资料复核；固定版本训练实现对比；补充下载训练教程和attention源码；Qwen4专用全流程决策、预算及阶段门槛；本Markdown和来源/本地文件校验清单。未完成且明确留给实施：完整Qwen4 DFlash trainer、NPU训练attention/loss后端验证、工具轨迹转换、运行时selected HC/staging/rollback适配、大规模数据和正式训练/性能验收。

下一步最具体的实施工作是 **P0/P1：冻结Qwen4-HC-DFlash-v1契约，抽取冻结embedding/head，用既有398-token数据建立block mask/无泄漏参考和训练→导出→eager推理闭环，再采0.1M pilot**。既有398-token读取smoke不能代替这一步。
