# Qwen4 DFlash teacher trace 采集

入口是 `./qwen4.sh trace`，**显式开启、默认不采集**。正常 `start/dev/chat/test` 不记录训练特征，也不改变已有服务的 MTP 配置。采集器单独加载 BF16 纯文本 teacher（限制 image/video 为0，保留原 M-RoPE），关闭 MTP、prefix cache 和计算图，以 batch=1 完成精确 token 回放；采完独立容器退出并释放其 NPU。它不读取在线服务的 `config.env`。一次调用复用一个 teacher 顺序处理整个 JSONL；将一批提示放在同一个文件中，可摊薄启动与首次编译开销。

## 使用

准备 JSONL，一行一个纯文本会话提示，不含待生成的最终 assistant 回答：

```json
{"sample_id":"weather-001","source_id":"my-prompts-v1","split":"train","messages":[{"role":"system","content":"你是一个有帮助的助手。"},{"role":"user","content":"解释天气和气候的区别。"}],"chat_template_kwargs":{"enable_thinking":true},"temperature":0.6,"max_tokens":4096}
```

`split` 支持 `train/validation/test`，默认 train。请按来源、prompt 家族划分数据集，避免相关样本跨集合。`source_id` 应填写真实来源。不要使用性能 benchmark 的重复输出作为主要训练数据。

```bash
# 必须选择空闲卡；本机默认 8,9，在线服务仍使用 10,11。
# 先生成真实 teacher 回答，再按 prompt+回答的精确 token_ids 回放提取。
./qwen4.sh trace collect \
  --devices 8,9 \
  --input prompts.jsonl \
  --output deployment/traces/weather-v1

# 选择层、长度和分块；所有层号均为 0-based decoder block ID。
./qwen4.sh trace collect --devices 8,9 \
  --input prompts.jsonl --output deployment/traces/custom-v1 \
  --layers 1,19,37 --max-model-len 32768 --chunk-tokens 2048

# 已经有精确 token 序列和监督 mask 时，直接回放。
./qwen4.sh trace replay --devices 8,9 \
  --input exact-tokens.jsonl --output deployment/traces/replay-v1

# 不加载 teacher、不占用 NPU：校验数据集全部文件。
./qwen4.sh trace verify --output deployment/traces/weather-v1

# 明确续跑；已经提交的样本先校验再跳过。
./qwen4.sh trace collect --devices 8,9 \
  --input prompts.jsonl --output deployment/traces/weather-v1 --resume

./qwen4.sh trace collect --help
```

`collect` 的单行可覆盖 `temperature/max_tokens/top_p/top_k/seed/chat_template_kwargs`；未覆盖时温度 0.6、最多生成4096 tokens、top_p=0.95、top_k=20、seed=0。模型自然 EOS 或长度终止都会保留真实 token，记录 `finish_reason`。不会补齐或重复答案，也不会从文本重新分词。

`replay` 输入示例：

```json
{"sample_id":"external-001","source_id":"existing-teacher-v1","split":"train","token_ids":[1,2,3],"loss_mask":[0,1,1],"reasoning_mask":[0,0,0],"sampling":{"temperature":0.6,"seed":0}}
```

上面的 IDs 仅演示结构，实际必须提供真实 Qwen4 IDs。如果没有显式 mask，采集器从 Qwen 的 `<|im_start|>role\n...<|im_end|>` token 解析角色，把 assistant 正文及其终止 token 设为监督目标。模板预填的 `<think>` 不监督；关闭思考时预填的 `</think>` 也不监督，最后一轮生成前缀按实际 `prompt_length` 排除。若导入序列使用其他模板，必须提供精确 mask/role_spans；非聊天 raw token 序列还需显式提供 `reasoning_mask`。显式 `role_spans` 使用半开区间 `{role,start,end}`，按顺序且不重叠。每行只允许一个完整文档/会话，不接受将多个文档打包成一行；每行位置从0开始。导入关闭思考的轨迹时需携带原始 `chat_template_kwargs`；存在额外预填前缀时需携带 `prompt_length`，否则应提供精确 `loss_mask`，采集器不能仅凭 token 判断标记是否由模板预填。

纯文本限制：不采图像、视频、音频、不同位置轴的 multimodal 记录。模型真实 position IDs 的所有轴都会保存，出现 padding、重复、倒序或非连续位置时会拒绝提交，避免静默错位。长上下文应保留真实前缀，不会静默截断。`collect` 要求 `prompt_tokens + max_tokens + 1 <= max_model_len`，`replay` 要求 `T + 1 <= max_model_len`：额外一个 token 是引擎生成接口的预算，回放只执行完整输入的 prefill，不把该额外输出加入训练序列。超出预算会报错，不会自动裁剪回答。

## 特征契约

默认层为 `[1,19,37]`，可用 `--layers` 修改。保存 raw HC，训练端需要自定义从 `L×4×2048` 到 drafter hidden size 的上下文投影，**不是普通三层2048维 Qwen3 特征**。

Qwen4 decoder 的返回值是延迟合并的 `(hidden_states, block_output, injection)`。采集器截取下一层 attention HC 首次完成 combine 后、下一层 PLE/mixing 前的完整层边界；最后一层39则取最终 HC mixer 已完成 combine 的多流输入。不会把三元组第一个 tensor 当成完整层输出，也不会额外插入一次改变 peer 协议的 HC combine。若启用 HC sequence parallel，会先恢复完整 token 行；仅 TP rank0 写盘。

| tensor | shape | dtype | 语义 |
|---|---|---|---|
| `token_ids` | `[rows]` | int32 | 精确 prompt+思考+回答 IDs |
| `target_hc` | `[rows,L,4,2048]` | BF16 | 指定层物化后的 HC 状态 |
| `teacher_head_input` | `[rows,2048]` | BF16 | 最终 mixer 单流输出，直接输入原 teacher LM head；无额外 norm |
| `position_ids` | `[axes,rows]` | int64 | 本次 teacher forward 的真实位置，保持整条样本 global offset |
| `loss_mask` | `[rows]` | uint8 | 该 token 是否参与监督；默认 assistant 正文含终止 token，排除模板预填的思考标记 |
| `reasoning_mask` | `[rows]` | uint8 | assistant 内 `<think>... </think>` 区间，含标记 |
| `attention_mask` | `[rows]` | uint8 | 有效行，全部1；不保存密集 attention 矩阵 |
| `document_ids` | `[rows]` | int32 | 单文档内全0；样本间必须隔离 |
| `head_check_*` | 少量行 | int64/FP32 | 每个 chunk 首尾行的 teacher top1/value，供落盘回读验证 |

**所有行未 shift**：`teacher_head_input[t]` 预测 `token_ids[t+1]`，`loss_mask[t]` 指 token t。训练器按 DFlash 的 block/anchor 定义生成噪声、mask tokens 和 attention mask；不能导出时 shift 一次、训练时再 shift 一次。整条样本的最后一行不应形成越界 token 标签；chunk 末行仍可预测下一 chunk 的首 token，监督权重取目标 token 的 `loss_mask[t+1]`，不能逐 chunk 丢掉最后一行。context chunk 是存储片段，不是新文档，不能重置位置或丢掉前缀。

目录组织：

```text
output/
  .dflash-trace.lock                 # 单写者 flock，退出释放，不删除 inode
  manifest.json                     # 模型/tokenizer/template/source/config 指纹、层契约和已提交索引
  trajectories/<input-hash>.json     # 校验 envelope，内部 record 保存精确 teacher 轨迹
  <token-sequence-sha256>/
    record.json                     # 精确 IDs/masks/roles/sampling/文档边界/chunk index
    chunk-000000.safetensors
    chunk-000001.safetensors
```

输出目录通过非阻塞独占 flock 限定一个 writer，冲突时在加载模型前失败。每个 chunk 临时写入后原子改名；文件与目录同步到磁盘、完整样本通过检查后才更新 manifest。manifest `complete` 才代表本轮完成，`failed` 会保留错误和已提交数据。`--resume` 要求 teacher/层号/回放配置兼容，会校验已提交样本及文件哈希；相同 token 序列跨 split 或监督 mask/来源冲突会报错。未提交的半成品目录会拒绝覆盖，需要先移出该目录再续跑；已生成 trajectory 校验通过后可直接复用，不需要重新采样。trajectory envelope 绑定输入 JSON 的 SHA256、teacher 指纹和内部 record 的 SHA256；manifest 再保存文件 SHA256。手工改 token 或生成配置会被拒绝。

默认指纹：config、tokenizer、模板、checkpoint index 做 SHA256；权重分片记录名字、大小和 mtime_ns；两份 Python 包内递归覆盖 `.py`、`.so` 与 `.so.*`，保存逐文件哈希；采集器文件另有指纹。实际启动使用不可变 Docker image ID，同时记录 Python、torch/torch-npu、vLLM、Triton、tokenizer 依赖版本，CANN/驱动版本文件哈希与关键运行环境；续跑要求这些身份匹配。默认权重身份并非逐字节密码学证明；要求严格权重一致时加 `--hash-weights` 对全部分片做 SHA256，这会读取整个 checkpoint。请冻结本轮源码和权重，运行中修改代码会使指纹失去意义。采集运行不改源码，也不自动重编译。当前无参数预取同步算子仅有 NPU 分发注册；离线 worker 扩展为 eager 补上 fallback，直接调用原同步实现，随独立进程退出，不影响在线 worker。采集 RPC 只传明确命名的 worker 方法，不需要启用 Python pickle 序列化。

默认 BF16 payload 为 53,248 bytes/token：4096 tokens约208 MiB，100万tokens约49.6 GiB。默认2048-token chunk约104 MiB，设备只暂存当前 chunk 的选定层。首版采用同步、有界的落盘和校验，优先正确性，不声称已经实现异步 DMA/writer 流水；适合先固定训练契约与数据质量再扩量。不保存完整 logits、KV、attention 矩阵或所有40层。

## 读取和验证

已安装 torch/safetensors 的训练环境：

```python
from dflash_trace.dataset import iter_chunks

for record, token_start, tensors in iter_chunks("dataset", split="train", verify_hashes=True):
    context = tensors["target_hc"].flatten(1)  # [rows, L*8192]
    head_input = tensors["teacher_head_input"]
    token_ids = tensors["token_ids"].long()
    # 以 record 为文档单位维护上下文；按全局 token_start 组织 anchors。
```

将本仓库 `deployment` 放入 `PYTHONPATH` 即可导入。`iter_chunks` 默认开启 `verify_hashes=True`；显式关闭哈希后仍验证 token/mask、位置、文档边界和 HC/head 证据。此接口是原始训练缓存读取器，不是已完成的 Qwen4 DFlash trainer；需要适配 HC projection、block mask 和部署时相同的特征边界。

采集时还会在每个 rank、每个 chunk、每个所选 HC 层的首尾行，用 CPU FP32 独立计算 `BF16(residual + block_output × injection)`，要求与物化输出完全一致；TextGR injection 已激活，不再做 sigmoid。检查结果和真实 combine 入口随样本保存。每个 chunk 首尾行先记录原 teacher head top1/logit；再从 safetensors 回读 head input，由相同 TP teacher 重算并要求 top1与值完全一致。全量 CPU verify 检查 SHA256、shape/dtype/finite、token/mask、位置、文档/chunk 边界和全部 TP rank 的 HC/head 检查结果；它不会重新加载 teacher。

开发验证：

```bash
PYTHONPATH=deployment python3 -B -m unittest dflash_trace.test_records dflash_trace.test_dataset dflash_trace.test_capture dflash_trace.test_entrypoints dflash_trace.test_worker_extension
```

研究依据、框架差异和容量推算见 `deployment/research/dflash-trace-20261211/调研与采集契约.md`。采集开关不会使现有 HTTP API 返回 hidden states；这是独立 teacher 数据生产流程。

2026-12-11 已完成真实双卡验收：2条样本、398 tokens、4个chunk，涵盖默认三层、PLE前及最后一层；HC首尾行独立参考与head回读检查全部零误差，文件校验及跨chunk监督反向传播通过。46项CPU回归通过，在线服务ID/PID/启动时间未变。详情见 [验收记录](validation/README.md)。
