# Qwen4 部署、测试与性能分析

模型：`/home/apo/qwen4/Qwen4-35B-A3B-Uncensored`。按 `方案` 使用 BF16 权重、Engram、KV；TP=2，物理 NPU 10、11；ngram 表卸载到主机内存。

接口：`http://127.0.0.1:8000/v1`。容器名：`qwen4-bf16-tp2`。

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
./qwen4.sh test            # 固定 1 遍冷启动预热 + 1 遍热请求，仅统计热请求
./qwen4.sh test 3          # 固定 1 遍冷启动预热 + 3 遍串行热请求
./qwen4.sh profile start   # 为后续请求启用采集，按配置跳过/限制 step 数
./qwen4.sh profile stop    # 停止采集并导出时间线
./qwen4.sh profile decode  # 自动短预热、基准测量、稳定 decode 采集及解析
```

`start`、`dev` 都会创建容器；已有同名容器时需要先 `stop`、`remove`，再选择启动方式。基线和开发模式共用 NPU 10、11，不能同时运行。纯 Python 改动通常需要重启服务；编译算子修改需要重新编译。

## 配置与修改入口

| 内容 | 文件 |
|---|---|
| 上下文、并发、profiler 配置 | `config.env` |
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

结果保存到 `deployment/benchmarks/*.json`。`cold_run` 保存预热请求，`runs` 保存热请求，`summary` 汇总热请求；包含逐 chunk 到达时间和实际 token 数。按 Ctrl+C 会中断测试，保存未完成状态，不会停止模型服务。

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

产物：
- `deployment/profiles/<UTC时间>/client-results.json`：参数、未采集基准和采集请求的客户端计时。
- `deployment/profiles/trace/`：各 TP rank 的 Ascend profiler 原始数据、算子统计和时间线。

采集过程可能增加请求耗时，应使用未采集基准衡量实际吞吐，用时间线定位瓶颈。

## rebuild：一键重编译

`./rebuild.sh` 等同 `./qwen4.sh rebuild`，默认 8 个编译任务。可用 `./rebuild.sh --jobs 16` 调整；`--no-restart` 表示只编译、不恢复服务。

脚本会先停止本任务的运行服务，在匹配镜像内编译 `src/vllm-ascend`，保持依赖版本；成功后将原来运行的服务恢复为开发模式。失败时保持服务停止，日志在 `deployment/rebuild-*.log`。

该入口编译 vllm-ascend 自带的 AscendC/C++ 扩展；Triton Python 算子修改后重启服务，由 JIT 按源码生成缓存。CANN 自带算子包不在该源码树中。完整重编译入口尚未实跑验收；导出源码附带的旧 CMake 缓存路径仍需处理。

本次 decode 分析见 [性能分析报告](deployment/profiles/分析报告.md)。已经解析的数据可通过 `python3 deployment/analyze_decode_profile.py` 重新汇总；该命令不发送推理请求。

当前优化目标为 4096-in/4096-out、batch=1，decode 200 tokens/s，随后优化 TTFT 至接近 88 ms。`config.env` 的 `COMPILATION_CONFIG` 已设置 batch=1 的 `FULL_DECODE_ONLY` 图，正在验证；旧 eager 配置保存在 `deployment/optimization/r01-graph/`。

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
