# Qwen4 Ascend 推理服务

本项目使用 vLLM 和 vLLM Ascend 在两张昇腾 910B4-1 上运行 Qwen4-35B-A3B。模型权重、KV 缓存和 Engram 表使用 BF16，Engram 表驻留主机内存。服务提供 OpenAI 兼容的对话与文本补全接口。

**部署入口为 [final-deploy](final-deploy/README.md)**。该目录包含运行时源码、Mega Kernel、图配置和启动脚本，可独立启动优化服务。

## 环境要求

- 两张空闲的昇腾 910B4-1，已安装匹配的驱动和 `npu-smi`
- Docker 和本地镜像 `qwen4-ascend:baseline`，可通过 `sudo -n` 执行 Docker 和 `npu-smi`
- 主模型和 DFlash2 权重，默认路径见 [部署说明](final-deploy/README.md#环境要求)

## 快速开始

在仓库根目录执行以下命令。服务默认使用物理 NPU 8、9，监听 `0.0.0.0:8000`。

```bash
./final-deploy/start.sh
sudo -n docker logs -f qwen4-final
```

等待应用启动完成，按 `Ctrl+C` 退出日志查看，再检查模型列表。

```bash
curl --noproxy 127.0.0.1 -fsS http://127.0.0.1:8000/v1/models
```

## 调用示例

```bash
curl --noproxy 127.0.0.1 -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen4-35B-A3B-Uncensored",
    "messages": [{"role": "user", "content": "请用一句话解释张量并行。"}],
    "temperature": 0,
    "max_tokens": 256
  }'
```

服务仅允许贪心解码，`temperature` 缺省为 0。普通文本解码在实际批量为 1 或 2 时使用 Mega Kernel 和 DFlash2。更大批量的解码使用 FULL 图，预填充和混批使用 PIECEWISE 图。完整分桶、采样限制与缓存说明见 [final-deploy 部署文档](final-deploy/README.md)。

## 目录结构

| 路径 | 用途 |
| --- | --- |
| [final-deploy/](final-deploy/) | 优化服务的独立部署目录，容器名为 `qwen4-final` |
| [src/](src/) | 开发环境的 vLLM 和 vLLM Ascend 源码 |
| [deployment/](deployment/) | 开发环境的服务脚本、基准测试和性能分析工具 |
| [config.env](config.env) | 开发环境配置 |
| [qwen4.sh](qwen4.sh) | 开发环境和测试工具的命令入口 |

## 开发与测试

`./qwen4.sh` 的容器管理命令针对 `qwen4-bf16-tp2`。管理 `qwen4-final` 请参阅 [服务管理](final-deploy/README.md#服务管理)。并行运行两个服务时需分配不同的设备和端口。

| 命令 | 用途 |
| --- | --- |
| `./qwen4.sh help` | 查看可用命令 |
| `./qwen4.sh dev` | 使用根目录下的源码启动开发服务 |
| `./qwen4.sh status` | 查询开发容器状态 |
| `./qwen4.sh chat` | 启动终端对话 |
| `./qwen4.sh test` | 运行单请求测试 |
| `./qwen4.sh batch --plan` | 查看批量测试计划 |
| `./qwen4.sh profile decode` | 采集并分析解码性能 |
