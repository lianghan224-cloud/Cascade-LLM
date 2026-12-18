# Cascade-LLM

Cascade-LLM 是面向**大内存、小显存 GPU 工作站**的大模型流式推理框架。模型权重常驻主机内存，执行时只把接下来需要的权重单元传到 GPU；GPU 权重槽、分页 KV 缓存和临时工作区分别预算。项目目标是让显存放不下的模型也能运行，而不是要求整套权重装进显存。当前主线是**测试候选版**，不是生产发布版。

## Docker 快速开始（候选功能）

需要 Linux、可运行容器的 Docker、NVIDIA 驱动与 NVIDIA Container Toolkit、合法的本地 Qwen3-8B BF16 权重，以及一张可独占的 RTX 3090。拿到已验收的固定镜像 ID 或摘要和启动脚本后，从启动包目录执行：

```bash
python3 cascade_quick.py demo --image "$IMAGE" --model /绝对路径/Qwen3-8B --gpu "$GPU_UUID"
```

`IMAGE` 填完整镜像 ID 或固定摘要，`GPU_UUID` 填获准使用的卡的完整 `GPU-...` UUID。无需仓库、pip、Llama 或数据集；此入口仅运行单请求容器内短演示，不开放宿主端口。新 Docker 路径尚未通过实镜像与真卡验收，也未发布镜像。无 GPU 可先用 `doctor` 和 `plan`；离线导入、前置检查和排错见 [Docker 快速开始](deployment/docker/README.md)。

## 工作原理

- **权重流式传输。** 主机权重可通过容量受限的页锁定缓冲区暂存，也可使用全量页锁定存储。数据复制与计算可在不同 CUDA 流上重叠，事件用于协调数据就绪、槽位复用和资源清理。实际重叠程度和吞吐取决于硬件与负载。
- **独立显存预算。** 权重槽、分页 KV、激活、输出头和工作区分别计入预算。KV 页按请求管理，调度器在准入前预留容量；失败或取消时不会静默切换后端。
- **统一连续批处理（Continuous Batching）。** 同一个调度器负责请求准入、打包不同长度的请求，并让同一步内的请求共享已传入 GPU 的权重。Dense 模型（Llama、Qwen3）和 MoE 模型（OLMoE）的语义差异由各自的适配器处理，包括 OLMoE 的路由和专家计算，无需为每个模型单独实现 B2/B4 调度器。

## 安装与快速预览

使用 Python 3.10。以下命令用于 CPU 开发环境，无需实体 GPU：

```bash
python3.10 -m venv .venv
source .venv/bin/activate
set -a; source docker/versions.env; set +a
python -m pip install "pip==$PIP_VERSION" "setuptools==$SETUPTOOLS_VERSION" "wheel==$WHEEL_VERSION"
python -m pip install "torch==$PYTORCH_VERSION" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.cpu.lock
python -m pip install --no-deps --no-build-isolation -e .
cascade --help
```

需要固定版本的 CUDA 环境时，请参阅 [CUDA 容器说明](deployment/docker/README.md)。下面用本地 Qwen3-8B 权重目录预览需显式启用的短序列配置。`--plan-only` 只读取元数据，不加载权重，也不初始化 CUDA。

```bash
CHECKPOINT=/path/to/Qwen3-8B
cascade serve --checkpoint "$CHECKPOINT" --mode single --device cuda \
  --native-phased-decode native_flash_sdpa_decode_b4_short \
  --kv-prefill-backend gather_sdpa_prefill --max-active 4 --max-batch-size 4 \
  --prefill-chunk-tokens 64 --page-count 16 --plan-only
```

移除 `--plan-only` 前，请先查看 [连续批处理配置指南](docs/CONTINUOUS_BATCHING.md)，确认启动参数在已验证范围内，并按实际硬件设置内存预算。模型、数据集、缓存和原始实验记录不打包进镜像。

## 已验证范围

以下是 V3 候选在**单张 RTX 3090、BF16、Native 后端**上的实测结果，见 [V3 验收记录](docs/STATUS.md)。数值验收使用冻结的 Hugging Face（HF）参考标准：逐元素 ATOL/RTOL 均为 0.05，并要求 Top-10 的顺序一致。

| 模型 | 实测配置 | 结果 |
| --- | --- | --- |
| Llama 3.1 8B | 约 2K 上下文，B2 | 6/6 行 Logits 通过，与隔离的 B1 对照逐位一致 |
| Qwen3-8B | 短序列 B1/B2/B4 | 32/32 行通过，与 B1 逐位一致；观测到跨逻辑 KV 页 |
| OLMoE-1B-7B-0924 | 短序列 B2 | 16/16 行通过，与 B1 逐位一致；528 条路由记录与参考一致 |

CPU 契约测试和模拟设备测试不等于真实 GPU 验收。以上结果不覆盖任意模型、精度、上下文长度或批宽，也不代表已验收多卡、70B 或完整权重超过测试卡显存的模型。Native 后端通过这些用例，不代表 Generic CUDA 已通过严格 HF 门限。详见[数值精度与限制](docs/NUMERICAL_ACCURACY.md)。

## 实测性能与后续验收

V3 在单张 RTX 3090 上用 Qwen3-8B 处理四条短 HTTP 请求，合计生成 32 个 token。前端并发上限分别设为 1、2、4，每档只测一轮，整体吞吐依次为 **0.335 / 0.455 / 0.529 token/s**。并发上限从 1 提到 4 时，每请求的单 token 输出时间（TPOT）中位数从 **2.98 秒**升至 **6.60 秒**。B4 正确性由另一轮实测确认；性能测试把前端并发上限设为 4，不代表当时观测到 GPU 以 B4 执行。

在正确性测试中，批宽为 1、2、4 时，每步记录的模型主机到 GPU（H2D）逻辑传输量都约为 **14.10 GiB**。这是框架记录的传输字节数，不是实测的 PCIe 带宽。以上结果只适用于这组短序列负载，不宜外推。

后续要将生产准入与实际模型权重绑定，扩大数值验证矩阵，补齐长时间 GPU 资源生命周期测试，并验证模型权重确实超过显存的负载。详见[架构说明](docs/ARCHITECTURE_FINAL.md)、[待验证清单](docs/VALIDATION_QUEUE.md)和[文档索引](docs/README.md)。本仓库尚未发布维护者选定的许可证；第三方组件见[第三方声明](docs/THIRD_PARTY_NOTICES.md)。
