# Qwen4 TP2 部署

在两张昇腾 910B4-1 上运行 Qwen4-35B-A3B，提供 OpenAI 兼容 API。此目录包含服务运行所需的 vLLM、vLLM Ascend 和 Mega Kernel 代码，可脱离仓库其余目录使用。

## 环境要求

- 已安装 Ascend 驱动和 `npu-smi`，两张 NPU 空闲。
- 本机有 Docker 镜像 `qwen4-ascend:baseline`，当前用户可通过 `sudo -n` 运行 Docker 和 `npu-smi`。
- 以下权重目录可读，启动时由 Docker 只读挂载。

| 模型 | 主机路径 | 容器路径 |
| --- | --- | --- |
| Qwen4 | `/data1/apo/Qwen4-35B-A3B-Uncensored` | `/model` |
| DFlash2 | `/data1/apo/Qwen4-35B-A3B-Dflash2` | `/dflash2` |

## 快速开始

在 `final-deploy` 目录执行以下命令。

```bash
./start.sh
sudo -n docker logs -f qwen4-final
```

启动包括加载权重、编译缺失的算子和捕获执行图。看到 `Application startup complete` 后按 `Ctrl+C` 退出日志查看，然后检查服务。

```bash
curl --noproxy 127.0.0.1 -fsS http://127.0.0.1:8000/health
curl --noproxy 127.0.0.1 -fsS http://127.0.0.1:8000/v1/models
```

## 配置

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `DEVICE_IDS` | `8,9` | 两个物理 NPU 编号 |
| `BIND_ADDR` | `0.0.0.0` | Docker 在主机上监听的 IPv4 地址 |
| `PORT` | `8000` | 主机端口 |

默认监听所有 IPv4 接口。仅供本机使用时可指定 `BIND_ADDR=127.0.0.1 ./start.sh`。

权重、KV 和主机 Engram 表使用 BF16。单请求上下文上限为 1,048,576 个 token，最多并发 64 个请求，每步最多调度 4,096 个 token。启用前缀缓存和分块预填充。

## API 示例

```bash
curl --noproxy 127.0.0.1 -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen4-35B-A3B-Uncensored",
    "prompt": "中国的首都是",
    "temperature": 0,
    "max_tokens": 16
  }'
```

## 执行方式

服务按每步实际调度的请求数或 token 数选择执行方式，图桶向上取整。

| 场景 | 执行方式 | 桶大小 |
| --- | --- | --- |
| 1、2 个请求的纯文本贪心解码 | Mega Kernel，DFlash2 K=3 | 1、2 |
| 3 至 64 个请求的纯解码 | FULL | 4、8、16、24、32、48、64 |
| 预填充和混批 | PIECEWISE | 128、256、512、768、1024、1536、2048、3072、4096 |

服务只允许贪心解码。省略 `temperature` 时使用 0，传入非零值时返回 HTTP 400。需要词表约束、采样惩罚、对数概率或位置余量不足 8 的请求由 vLLM 执行贪心解码，最小 FULL 桶为 4。前缀缓存命中时，未重算的草稿上下文会置零，可能降低提案接受率。每个提案都由主模型验证。

Mega Kernel 在设备上完成全词表贪心选词。双请求解码按两路共同接受的长度推进，调度器逐个交付 token。连续解码最多提前计算一轮，换批时只保留已经交付的前缀。B1 和 B2 不单独捕获 FULL 图。

请求 `logprobs` 会改变执行路径。不同路径的 BF16 舍入位置和归约顺序可能不同。候选分数接近时，即使都使用贪心解码，也可能选出不同的 token。

## 服务管理

| 命令 | 用途 |
| --- | --- |
| `sudo -n docker ps --filter name=qwen4-final` | 查看运行状态和端口 |
| `sudo -n docker logs -f qwen4-final` | 查看服务日志，执行方式变化时输出 `QWEN4_ROUTE` |
| `sudo -n docker stop qwen4-final` | 停止服务并保留容器 |
| `sudo -n docker start qwen4-final` | 按已有容器配置启动 |
| `sudo -n docker rm qwen4-final` | 删除已停止的容器，保留挂载的模型和缓存 |

`start.sh` 在同名容器已存在或设备被占用时退出。调整设备或端口需要重新创建容器。

## 目录结构

| 路径 | 用途 |
| --- | --- |
| `start.sh`、`serve.sh` | 主机启动脚本和容器内服务配置 |
| `ascend.json` | Ascend 算子和编译选项 |
| `src/` | vLLM 与 vLLM Ascend 运行时及原生库 |
| `mega/` | 两种批量的 Ascend C 实现、调度和状态同步 |
| `build.sh` | 容器内构建脚本，可通过 `./start.sh --build` 离线预编译 |
| `cache/` | Mega、CANN、Triton、Torch 扩展及图编译缓存 |

迁移到相同环境时连同 `cache/` 一起复制。启动脚本按源码和镜像标识检查 Mega 动态库，按运行源码、原生库、镜像和编译配置区分图缓存。新进程仍需加载权重并捕获图。
