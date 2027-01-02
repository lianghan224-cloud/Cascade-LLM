# Cascade-LLM

**使用范围**　项目自研内容保留所有权利，暂未授予开源许可。商业使用或再分发请事先联系项目权利人。适用法律、托管平台条款及第三方许可赋予的权利不受影响。详见[权利说明](NOTICE)和[第三方声明](docs/THIRD_PARTY_NOTICES.md)。

Cascade-LLM 面向**大内存、小显存 GPU 工作站**。模型权重常驻主机内存，执行时只把接下来需要的权重单元传到 GPU。GPU 权重槽、分页 KV 和临时工作区分别预算。项目目标是让整套权重超过显存的模型也能运行。

> **T08 集成候选**　当前分支汇集 Native、Docker Quickstart 和单卡验证工具。正式套件、安装复核和真实 8B 验证尚未完成。详见[验证范围](docs/STATUS.md)和[首组验证说明](docs/T08_R77_DEPLOY.zh-CN.md)。

## Docker 离线交付

从干净提交构建并记录镜像 ID 和完整提交号。交付整个新目录中的 `image.tar`、`image.tar.sha256`、`image.tar.inspect.json`、`cascade_quick.py`、`import_image.sh`。只复制 tar 前缀会漏掉两个工具。先通过独立渠道核对导出回执，再按[镜像交付与回滚](deployment/docker/README.md)离线验证。构建、迁移和设备实测各自验收。

## 当前 Native 候选

本分支沿用动态调度、权重预取与分页 KV。实用 SDPA 计划让请求共享权重传输和可合并的计算，Attention 逐请求执行。请求数、实际调用次数和物理批宽分别记录。下文 V3 的旧实测只适用于当时的版本。

- [模型与入口支持表](docs/model-compatibility.md)列出直接命令、执行清单和外部等价注册的边界。
- [生成语义](docs/generation-semantics.md)说明默认采样、多个 EOS、显式空列表和流式结束原因。
- [本地 CPU 复核和安装验证](docs/native-cpu-verification.md)使用分离的默认与 HF 参考环境。
- [单卡启动与验收](deployment/native-practical.md)说明站点授权、正确性、性能、长稳和超显存验证。新候选仍需独立实卡资格。生产入口保持关闭。

## 工作原理

- **权重流式传输。** 主机权重可通过容量受限的页锁定缓冲区暂存，也可使用全量页锁定存储。数据复制与计算可在不同 CUDA 流上重叠，事件用于协调数据就绪、槽位复用和资源清理。实际重叠程度和吞吐取决于硬件与负载。
- **独立显存预算。** 权重槽、分页 KV、激活、输出头和工作区分别计入预算。KV 页按请求管理，调度器在准入前预留容量；失败或取消时不会静默切换后端。
- **统一连续批处理（Continuous Batching）。** 同一个调度器负责请求准入、打包不同长度的请求，并让同一步内的请求共享已传入 GPU 的权重。Dense 模型（Llama、Qwen3）和 MoE 模型（OLMoE）的语义差异由各自的适配器处理，包括 OLMoE 的路由和专家计算，无需为每个模型单独实现 B2/B4 调度器。

## 安装与快速预览

> **核对安装来源**　Cascade-LLM 的 Python 分发名为 `cascade-llm-runtime`，导入名为 `layer_streaming`，命令为 `cascade`。插件入口组沿用 `cascade_llm.*`。在新环境中从指定提交安装，或使用已独立核对来源和 SHA256 的本地 wheel。本仓库未在 PyPI 发布此版本。[PyPI 上的 cascade-llm](https://pypi.org/project/cascade-llm/0.1.0/) 属于其他软件，不能用于安装本项目。

使用 Python 3.10。以下命令用于 CPU 开发环境，无需实体 GPU：

```bash
python3.10 -m venv .venv
source .venv/bin/activate
set -a; source docker/versions.env; set +a
python -m pip install "pip==$PIP_VERSION" "setuptools==$SETUPTOOLS_VERSION" "wheel==$WHEEL_VERSION"
python -m pip install --no-deps "torch==$PYTORCH_VERSION+cpu" --index-url https://download.pytorch.org/whl/cpu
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

## 历史 V3 验证范围

以下是 V3 候选在**单张 RTX 3090、BF16、Native 后端**上的实测结果，见 [V3 验收记录](docs/STATUS.md)。数值验收使用冻结的 Hugging Face（HF）参考标准：逐元素 ATOL/RTOL 均为 0.05，并要求 Top-10 的顺序一致。

| 模型 | 实测配置 | 结果 |
| --- | --- | --- |
| Llama 3.1 8B | 约 2K 上下文，B2 | 6/6 行 Logits 通过，与隔离的 B1 对照逐位一致 |
| Qwen3-8B | 短序列 B1/B2/B4 | 32/32 行通过，与 B1 逐位一致；观测到跨逻辑 KV 页 |
| OLMoE-1B-7B-0924 | 短序列 B2 | 16/16 行通过，与 B1 逐位一致；528 条路由记录与参考一致 |

CPU 契约测试和模拟设备测试不等于真实 GPU 验收。以上结果不覆盖任意模型、精度、上下文长度或批宽，也不代表已验收多卡、70B 或完整权重超过测试卡显存的模型。Native 后端通过这些用例，不代表 Generic CUDA 已通过严格 HF 门限。详见[数值精度与限制](docs/NUMERICAL_ACCURACY.md)。

## 历史 V3 性能与后续验收

V3 在单张 RTX 3090 上用 Qwen3-8B 处理四条短 HTTP 请求，合计生成 32 个 token。前端并发上限分别设为 1、2、4，每档只测一轮，整体吞吐依次为 **0.335 / 0.455 / 0.529 token/s**。并发上限从 1 提到 4 时，每请求的单 token 输出时间（TPOT）中位数从 **2.98 秒**升至 **6.60 秒**。B4 正确性由另一轮实测确认；性能测试把前端并发上限设为 4，不代表当时观测到 GPU 以 B4 执行。

在正确性测试中，批宽为 1、2、4 时，每步记录的模型主机到 GPU（H2D）逻辑传输量都约为 **14.10 GiB**。这是框架记录的传输字节数，不是实测的 PCIe 带宽。以上结果只适用于这组短序列负载，不宜外推。

后续要将生产准入与实际模型权重绑定，扩大数值验证矩阵，补齐长时间 GPU 资源生命周期测试，并验证模型权重确实超过显存的负载。详见[架构说明](docs/ARCHITECTURE_FINAL.md)、[待验证清单](docs/VALIDATION_QUEUE.md)和[文档索引](docs/README.md)。

显式研究入口和部署回滚：[单卡 Dense 清单、CPU 对照及离线运行](docs/DENSE_ENTRY_RELEASE.zh-CN.md)。现有默认后端不变。

## 本地 Quickstart

核对五件套和包外回执后，按[独立启动说明](deployment/docker/README.md#offline-quickstart)用本机镜像 ID 执行 doctor。plan 只读检查本地 Qwen3-8B BF16 元数据和预算。两者均可无卡执行。单请求 demo 仅限另行获准的物理 RTX 3090。常规服务沿用原入口。
