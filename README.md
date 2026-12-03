# Cascade-LLM

Cascade-LLM is a research inference runtime for running Llama-family models
whose weights are larger than a single GPU's VRAM. It keeps complete weights in
CPU memory and uses bounded GPU weight slots, explicit memory planning, and
asynchronous host-to-device transfer to make the resource ownership and failure
modes observable.

The project prioritizes correctness and reproducible evidence over benchmark
claims. It is not yet a general-purpose inference server or a production-ready
runtime. Read [the current status](docs/STATUS.md) before relying on any
performance or qualification statement.

## Features and boundaries

- Metadata-first Llama checkpoint validation with CPU arenas and bounded GPU
  memory planning.
- BF16/FP16 execution plus explicit INT8/INT4 dequantization fallbacks.
- Optional SM86 W8A16 provider with capability and numerical-contract gates.
- Paged KV ownership, copy-on-write, prefix reuse, rollback, and explicit
  CUDA/reference attention routing.
- Additive MoE building blocks for OLMoE-style routing and expert residency.

The supported public execution path is Llama dense inference. Quantized large
models, MoE, active-tier KV, and continuous batching are experimental or
blocked on real-model qualification; no fallback is presented as a fused or
qualified result.

`cascade serve` exposes experimental BF16 Llama batching on one CPU process or
N CPU/Gloo PP ranks. Tiny PP=2/3/4 HTTP generation passes; CUDA single-rank and
NCCL N-rank streaming paths require device qualification. `cascade run
--device cpu` exposes a local HF reference for Llama and OLMoE. OLMoE CUDA
streaming is wired for one card and remains unqualified on real devices. See
[workstation configurations and capability matrix](docs/WORKSTATION_CLOSURE.md).
OLMoE single-card continuous batching also has a public `cascade serve` entry;
its CPU-injected service contract passes, while CUDA service numerics and
resource peaks await device validation.

## Quick start

Use Python 3.10 and an NVIDIA CUDA environment. Model weights, local results,
and credentials must remain outside the repository.

```bash
CASCADE_PYTHON_BIN=python3.10 bash scripts/bootstrap_server.sh
bash scripts/verify_server.sh

# Inspect the local CUDA and provider compatibility.
.venv/bin/cascade doctor --mode full --require-cuda

# Validate a checkpoint and its memory plan before allocating GPU resources.
.venv/bin/cascade validate --checkpoint /path/to/checkpoint --metadata-only
```

For a minimal model run, see [the development guide](docs/DEVELOPMENT_GUIDE.md)
and [the architecture overview](docs/ARCHITECTURE.md). Docker instructions are
in [the Docker guide](docs/DOCKER_GUIDE.md).

## Verification

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -q
.venv/bin/python tools/validate_kv_stack.py --profile logic
```

`cuda-synthetic` validation requires a real CUDA GPU. Hardware-specific
providers must be rebuilt and qualified on the target architecture.

## Documentation

- [Documentation index](docs/README.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Current capability and qualification status](docs/STATUS.md)
- [Contributing](CONTRIBUTING.md)
- [Security policy](SECURITY.md)
- [Open-source release checklist](docs/OPEN_SOURCE_READINESS.md)

## License

A maintainer must select and add a repository license before public release or
redistribution. See [the release checklist](docs/OPEN_SOURCE_READINESS.md).

## 核心代码

- `layer_streaming/adapter.py`：Llama config、RoPE/激活、显式执行策略和 WeightSpec 生成。
- `layer_streaming/specs.py`：逻辑/物理 shape、dtype、alias 和 QuantizationSpec。
- `layer_streaming/checkpoint.py`：单文件/多 shard safetensors manifest 与启动校验。
- `layer_streaming/execution_plan.py`：多 dtype byte offset、TransferUnit 和 workspace 计划。
- `layer_streaming/backends.py`：BF16/FP16、INT8/INT4 fallback 及 fused 后端占位接口。
- `layer_streaming/backend_capability.py`：SM/dtype/shape/alignment 能力查询及 prefill/decode backend sidecar。
- `layer_streaming/placement.py`：不修改冻结 plan schema 的静态整层 Transformer 常驻 sidecar。
- `layer_streaming/providers/cutlass/`：SM86 W8A16 CUTLASS per-channel 与专用 per-group M=1 decode provider。
- `layer_streaming/multi_dtype_store.py`：独立 BF16/FP16/INT8/INT4/scale CPU region。
- `layer_streaming/mixed_runtime.py`：通用 byte slot、双 CUDA stream 和 backend 分派。
- `layer_streaming/mixed_vocab.py`：混合 dtype Embedding/LM Head 流式执行。
- `layer_streaming/plan.py`：层、矩阵组和矩阵级显存计划。
- `layer_streaming/weight_store.py`：full-pinned 与 pinned-staging 权重存储。
- `layer_streaming/runtime.py`：H2D Copy Stream、Compute Stream、Event 和缓冲区生命周期。
- `layer_streaming/pipeline.py`：常驻 SourceProducer/H2DScheduler、ComputeConsumer 和三条有界队列。
- `layer_streaming/kv/`：Paged KV Runtime、请求表、页面所有权与 Prefix Cache；旧消融位于 `layer_streaming/experimental/`。
- `layer_streaming/memory.py`：RAM、memlock、GPU slots、KV、词表及 logits 的启动预检。
- `layer_streaming/reporting.py`：稳定的 `run_report.json` schema 和跨 token profile 聚合。
- `layer_streaming/stability.py`：长时间运行资源快照、趋势阈值和 stability report。
- `layer_streaming/benchmarking.py`：统一 benchmark schema、sample 和 median 聚合。
- `layer_streaming/llama31.py`：Llama 模型结构与流式 Transformer 执行。
- `layer_streaming/int8.py`：旧 INT8 per-channel BF16 兼容路径。
- `layer_streaming/vocab.py`：Embedding 按行读取、LM Head 词表分块与在线 Top-k。
- `layer_streaming/chat.py`：采样、停止词和会话状态辅助逻辑。
- `tools/run_llama31.py`：推理入口。
- `tools/qualify_backend.py`：真实矩阵族的 provider 数值和延迟资格测试。
- `tools/chat_llama31_70b_int8.py`：交互聊天入口。
- `scripts/chat_llama31_70b.sh`：聊天启动脚本。

## 运行

模型权重不提交到 Git。准备好兼容的 Llama 3.1 checkpoint 后：

下载用于真实回归的 BF16 Llama 3.1 8B checkpoint：

```bash
# 先检查镜像元数据、目标目录和磁盘空间，不下载权重。
bash scripts/download_llama31_8b.sh --dry-run

# 支持断点续传；脚本会在网络请求前清除大小写 proxy 环境变量。
bash scripts/download_llama31_8b.sh
```

默认从 `https://hf-mirror.com` 下载固定 revision 的
`unsloth/Meta-Llama-3.1-8B-Instruct` 标准 safetensors，约 15 GiB。可通过
`.env.local` 或命令行覆盖仓库、revision 和输出目录。若改用受限的 Meta
官方仓库，需要先接受其许可证并临时 `export HF_TOKEN=...`；不要将 token
写入 `.env.local`。

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python tools/run_llama31.py \
  --checkpoint /path/to/checkpoint \
  --weight-format auto \
  --backend checkpoint \
  --weight-store pinned_staging \
  --granularity matrix_group \
  --embedding-mode streamed \
  --lm-head-mode streamed \
  --slots 2 \
  --prefetch-depth 3 \
  --kv-block-size 16
```

聊天：

```bash
CASCADE_CHAT_CHECKPOINT=/path/to/checkpoint \
CASCADE_CHAT_GPU=0 bash scripts/chat_llama31_70b.sh
```

以下策略全部由用户显式选择，不会被运行时静默改写：

- `--granularity matrix|matrix_group|layer`：权重传输粒度；
- `--weight-format auto|bf16|fp16|int8_dequant_*|int4_dequant_*`：后端格式，`auto` 从 checkpoint metadata 读取；
- `--backend checkpoint|bf16_linear|fp16_linear|int8_dequant_*|int4_dequant_*|fused_*`：明确计算 backend；未注册 fused 直接失败；
- `--provider none|cutlass`：显式加载可选 provider；
- `--prefill-backend/--decode-backend`：显式阶段 backend；两阶段均在启动前资格检查；
- `--weight-store full_pinned|pinned_staging`：完整 CPU arena 是否锁页；
- `--embedding-dtype/--lm-head-dtype/--norm-dtype auto|bf16|fp16`：非 Transformer 权重 dtype；
- `--quant-granularity`、`--group-size`、`--scale-dtype`：量化布局；与 checkpoint 不一致会在 GPU 分配前失败；
- `--embedding-mode resident|streamed`：Embedding 是否常驻 GPU；
- `--lm-head-mode resident|streamed`：LM Head 是否常驻 GPU；
- `--gpu-resident-weight-budget 0|4GiB|8GiB|...`：按完整层前缀静态常驻 Transformer 权重；
- `--slots 1|2|3|4`：GPU/staging slot 数量；
- `--prefetch-depth 0..8`：source/ready 有界队列窗口；`0` 表示严格同步的
  source→H2D→compute 对照路径，不启用 lookahead；
- `--kv-block-size 16|32`：KV 分配块大小。
- `--kv-selection dense|rgkv`：Dense exact 或 Decode-only RGKV（配合
  `--kv-accuracy sparse`）；RGKV
  仍是显式实验策略，质量和端到端收益通过前不会成为默认；
- `--kv-rgkv-scorer cpu-reference|gpu|torch-tensorized`：正确性 oracle 或 tensorized GPU
  scorer。旧 Quest CLI 只作为 deprecated compatibility alias。
- `--kv-page-budget N --kv-recent-window TOKENS`：RGKV 总页预算与 Recent
  token window；Recent 换算出的页数包含在总预算内，不额外扩张选择集。

启动顺序固定为：config 解析 → checkpoint 全量 key/shape/dtype 校验 → 内存预检 → CPU arena 分配 → checkpoint 加载 → GPU 资源分配。任何预检冲突都会在加载大权重前失败。

`tools/run_llama31.py --output run_report.json` 默认记录 CUDA 分段时间；聊天入口可用 `--run-report run_report.json` 输出最近一轮。报告显式记录 weight format、用户策略、硬件、checkpoint/preflight 状态、H2D/compute/attention/MLP/dequant/LM Head 时间、队列等待/水位、吞吐及 CPU/pinned/GPU/KV 内存。

NVIDIA Compute Capability、Provider ABI、编译架构和资格状态可通过 `tools/inspect_hardware.py` 与 `tools/check_compatibility.py` 在启动前检查。当前完整真实验证边界仅为 SM86 RTX 3080 Ti；SM80、SM89、SM90 仍是未验证扩展骨架，详见 [硬件兼容文档](docs/NVIDIA_HARDWARE_COMPATIBILITY.md)。

## Docker 入口

容器架构提供稳定的 `cascade doctor/inspect/validate/run/chat/benchmark/qualify/quantize/shell` 命令。模型只读挂载到 `/models`，缓存和报告分别写入 `/cache`、`/results`：

```bash
export CASCADE_MODEL_DIR=/ssd/cascade-llm/models
./scripts/cascade-docker.sh build
./scripts/cascade-docker.sh doctor
./scripts/cascade-docker.sh run \
  --checkpoint /models/Llama-3.1-8B-Instruct \
  --backend bf16_linear --max-new-tokens 32
```

当前尚未发布 GHCR 正式镜像。Generic 镜像不包含 fused Provider；SM86/full 构建只有在资格二进制、ABI metadata 和 Numerical Contract 全部存在时才允许完成。详见 [Docker 使用指南](docs/DOCKER_GUIDE.md) 与 [插件开发契约](docs/PLUGIN_DEVELOPMENT.md)。

CUTLASS provider 的构建、支持矩阵、资格测试和许可要求见
[`docs/CUTLASS_PROVIDER.md`](docs/CUTLASS_PROVIDER.md)。
本机 M5.1 验证边界和未完成项见
[`docs/M5_1_VALIDATION.md`](docs/M5_1_VALIDATION.md)。
真实 8B 的 M6 常驻性能曲线、1000-token 稳定性和 fused 数值边界见
[`docs/M6_VALIDATION.md`](docs/M6_VALIDATION.md)。
Fused W8A16 与 fallback 的舍入差异、5 个失败 stage 和 golden contract
见 [`docs/FUSED_W8A16_NUMERICAL_INVESTIGATION.md`](docs/FUSED_W8A16_NUMERICAL_INVESTIGATION.md)。
普通用户的环境检查、冒烟生成、显存预算曲线和故障判定见
[`docs/USER_TESTING_GUIDE.md`](docs/USER_TESTING_GUIDE.md)。

## 正确性测试

运行无需 checkpoint/GPU 的单元测试和 tiny Llama CPU 回归：

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest discover -s tests -v
```

生成确定性 tiny checkpoint，并在 CUDA 上逐阶段对比显式解量化的 Hugging Face 参考：

```bash
.venv/bin/python tools/generate_tiny_checkpoint.py \
  --output /tmp/cascade-tiny \
  --layers 2 --hidden-size 256 --intermediate-size 768 \
  --attention-heads 8 --kv-heads 2 --vocab-size 1024 \
  --dtype bf16 --quantization none --shards 2

.venv/bin/python tools/compare_reference.py \
  --checkpoint /tmp/cascade-tiny \
  --input-ids 1,13,7,22 \
  --decode-ids 31,12
```

生成器还接受 `--embedding-dtype`、`--lm-head-dtype` 和 `--norm-dtype`，可直接构造 INT4 Transformer + FP16 词表 + BF16 Norm 等混合 checkpoint。

对比报告包含 Embedding、每层 Attention/MLP/hidden、final norm、logits 最大/平均误差，以及 Top-1/Top-k 一致性。

INT8/INT4 fallback 使用量化 checkpoint 和显式完整解量化参考：

```bash
.venv/bin/python tools/generate_tiny_checkpoint.py \
  --output /tmp/cascade-tiny-int8 \
  --quantization int8_per_group --group-size 64 --scale-dtype fp16

.venv/bin/python tools/compare_reference.py \
  --checkpoint /tmp/cascade-tiny-int8 --weight-format auto

.venv/bin/python tools/generate_tiny_checkpoint.py \
  --output /tmp/cascade-tiny-int4 \
  --quantization int4_per_group --group-size 64 --shards 2

.venv/bin/python tools/compare_reference.py \
  --checkpoint /tmp/cascade-tiny-int4 --weight-format auto
```

无需下载权重即可生成大模型的 64 位 offset、arena、shard 和 GPU 峰值计划：

```bash
.venv/bin/python tools/plan_metadata.py \
  --model-id synthetic-70b \
  --layers 80 --hidden-size 8192 --intermediate-size 28672 \
  --attention-heads 64 --kv-heads 8 --vocab-size 128256 \
  --weight-format int8_dequant_bf16_fallback \
  --quant-granularity per_group --group-size 128 \
  --max-context 4096 --output /tmp/cascade-70b-plan.json
```

M5 的接口冻结、soak、统一 benchmark、后端能力检查和真实 checkpoint 验收命令见
[`docs/API_STABILITY.md`](docs/API_STABILITY.md) 与
[`docs/M5_VALIDATION.md`](docs/M5_VALIDATION.md)。

## 环境

需要 Linux、NVIDIA CUDA、PyTorch 和 Transformers；`.env.example` 提供存储路径环境变量模板。

模型、基准数据、下载脚本和生成报告不属于运行时源码，不随仓库保存。
