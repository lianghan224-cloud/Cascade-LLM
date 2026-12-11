> Publication copy: machine-specific paths are anonymized; exact original evidence remains private.

> Historical record. Current source and qualification status: [STATUS.md](STATUS.md). Archived raw evidence: [index](HISTORY_ARCHIVE_INDEX.md).

# 实机验收交接：2026-12-04

本轮从 `5fed44704ba5f29af73053a1f8aa993543a6b2d5` 的干净维护分支开始。
用户已确认模型根目录 `/path/to/models`、数据集根目录
`/path/to/datasets`。未下载或改写原始数据；实验文件在本机
`/path/to/Cascade-LLM/reports/validation-2026-12-04/`。
`reports/` 受 `.gitignore` 忽略，交接文件本身受 Git 管理。

代码小步提交：`e19f44e` 固定数据读取/归一化；`6b3b3ac` 修复
Dense 公开 run 的未定义 prefetch 变量；`b0a28e5` 复用现有 SSE
服务做错峰/断连重放；`a642914` 给清单绑定 tokenizer 与规范化版本；
`777e7f2` 记录并比较诊断 Top-k；`6128d51` 准备隔离 HumanEval
评分。未改 C0–C6 的调度器或模型能力门禁。

## 结果索引与环境

原始清单和报告入口：
`reports/validation-2026-12-04/index.json`。每个数据集目录含
`manifest.json`（SHA-256、split、seed、样本 ID、原始行号、tokenizer
指纹）和 `samples.jsonl`（实际 prompt/token IDs、预算决定）。固定种子
`20261204`。Llama 本地来源文件写 `revision: master`，不等同不可变
模型 commit；OLMoE 来源文件写
`6d84c48581ece794365f2b8e9cfb043c68ade9c5`。跨机器质量和性能
对比前仍须固定 Llama 的真实不可变 revision 或权重哈希。

环境：8 × RTX 3090 24 GiB；Torch `2.4.1+cu121`、Transformers
`4.45.2`、PyArrow `18.1.0`。`pyarrow` 已装入项目 `.venv`，仓库新增
`evaluation` 可选依赖。Llama 8B 与 OLMoE BF16 本地索引/权重元数据
预检均 `ok=true`；这不是数值通过。70B 权重存在，但按阶段顺序未加载。

| 数据集 | 本地格式、split 与字段 | 固定小样本 | 状态 |
| --- | --- | --- | --- |
| ShareGPT | `ShareGPT_V4.3_unfiltered_cleaned_split.json`；`train`；`id`、`conversations[{from,value}]` | 32；0 超 4096 token | 有效 user 首轮筛选，Llama chat template 与 token IDs 通过；真实 SSE 批请求待数值门槛。源 SHA-256 `dd5828821b7e707ca3dc4d0de07e2502c3ce278fcf1a74b81a3464f26006371e`。 |
| LongBench | `data.zip` 内任务 JSONL；`test`；`input/context/answers/_id/dataset/language` | 8 个任务各 4，共 32；25 超 4096 token | 按任务模板生成 prompt；超预算逐样本记录，不截断。源 SHA-256 `cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64`。模板是本项目固定版本，非官方排行榜模板。 |
| GSM8K | 本地仅 `gsm8k.py`、README 和元信息；**无** `test.jsonl` | 目标 16 | **BLOCKED：数据文件缺失**；未重下载。工具的 `question/answer` 和 `####` 数字提取规则已做 CPU 测试。 |
| HumanEval | `openai_humaneval/test-00000-of-00001.parquet`；`test`；`task_id/prompt/test/entry_point` | 16；0 超预算 | prompt/分词通过；合成 completion 的 16/16 语法链路通过，**非 pass@1**。容器执行工具已准备；本机无 Docker/Podman/bwrap，执行评分 BLOCKED。源 SHA-256 `2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6`。 |
| MMLU-Pro | `data/test-00000-of-00001.parquet`；`test`；`question_id/question/options/answer/answer_index/category` | 16；0 超预算 | 使用实际 2–10 个选项并校验字母与索引；合成正确选项 16/16 评分自检通过，**非模型准确率**。源 SHA-256 `6b95aa9160e8ae5bb1c4a69cea9d203ad79fb0142ce62049f32da896c1690808`。 |

## 三类验收分别记账

**A 数值。** 先用完全相同原始 token IDs 比较公共引擎与独立 HF
reference。Llama 8B `cascade run` 单卡流式 2-token 退出 0，生成
`[11,358]`，C6 初始化 7.612 s、warm TTFT 2.303 s、完整生成
3.720 s；这是短验观测，不是性能结论。相同 `[128000,9906]`
输入的 `tools/compare_reference.py` 在 `atol=rtol=0.05` 下 **FAIL**：
198 个中间层/logits 比较点有 8 个未过逐元素阈值，prefill 与 decode
logits 最大绝对差均 0.125；两步 greedy token 相同。改用诊断性
`reference_paged_exact` 仍有 7/198 未过，不能靠切换后端宣布通过。
原始文件 `llama8b-run-2tokens.json`、`llama8b-reference-2steps.json`、
`llama8b-reference-paged-exact.json`。

OLMoE 公共流式入口单卡 2-token 退出 0，生成 `[13,309]`。独立 HF
参考用输入 `[12092]` 和第二步输入 token `13`；首选 token 两步
均一致。但 10 个采样 logits 的诊断比较在 `atol=0.05` 下 **FAIL**：
第一步 Top-k 顺序不同、最大绝对差 0.125；第二步顺序一致、最大
绝对差 0.0625。该工具只比较所采 Top-k，未声称全词表数值通过。
原始文件 `olmoe-run-2tokens-topk.json`、`olmoe-hf-reference-topk.json`、
`olmoe-step-topk-comparison.json`。

**B 质量。** 只在 A 通过后，用相同模型、模板、解码和数据清单比较
GSM8K/MMLU-Pro 分数；ShareGPT、LongBench 检查实际输出/EOS/一致性。
小样本只作链路检查，不作正式成绩。当前没有模型质量分数。HumanEval
先保存生成文本并做语法检查；代码执行只允许
`tools/score_humaneval_isolated.py` 使用已安装的本地 Docker/Podman
镜像，禁网络、只读、限 256 MiB、1 CPU、64 进程、超时强杀。当前
隔离 runtime 缺失，未在宿主机执行任何生成代码。

**C 性能。** 只在 A/B 门槛明确后关闭 `--capture-step-topk`、
`--return-full-logits` 和 profiler。按实际新增 token 数分别记录 C6
`initialization_seconds`、warm TTFT、逐 token 时间与 TPOT、完整
生成 token/s，以及 CPU/Pinned/GPU 分配与峰值。服务另记录客户端
HTTP/SSE 交付口径，不能与引擎口径混算。当前仅有两条 2-token
诊断时间，**没有**稳态吞吐或性能排名。

## 已接工具与后续命令

数据准备复用现有模型 tokenizer；生成的 token IDs 可直接送入现有
`cascade serve /v1/generate`，没有新调度器。准备命令：

```bash
DATA=/path/to/datasets
MODEL=/path/to/models/Llama-3.1-8B-Instruct
OUT=reports/validation-2026-12-04/datasets
for name in ShareGPT LongBench HumanEval MMLU-Pro; do
  slug=$(printf '%s' "$name" | tr '[:upper:]' '[:lower:]')
  .venv/bin/python tools/prepare_validation_samples.py \
    --dataset-root "$DATA" --dataset "$name" --checkpoint "$MODEL" \
    --max-input-tokens 4096 --output-dir "$OUT/$slug"
done
# GSM8K 读取器扫描 JSONL 与 main/data Parquet；本机无实际样本，不触发下载。
```

数值复现先用 `cascade validate --metadata-only`，再单卡短验。Dense
入口须使用已修复的有效 `policy.prefetch_depth`；不要给 Dense run
传仅 OLMoE 使用的 `--pinned-budget-mib`。

```bash
MODEL=/path/to/models/Llama-3.1-8B-Instruct
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv/bin/cascade run --checkpoint "$MODEL" --device cuda:0 \
  --prompt Hello --max-new-tokens 2 --top-k 1 --weight-store pinned_staging \
  --embedding-mode streamed --lm-head-mode streamed --slots 2 --prefetch-depth 2 \
  --output reports/validation-2026-12-04/llama8b-run-2tokens.json
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv/bin/python tools/compare_reference.py --checkpoint "$MODEL" \
  --input-ids 128000,9906 --decode-ids 11 --device cuda:0 \
  --reference-device-map single --weight-store pinned_staging --top-k 1 \
  --output reports/validation-2026-12-04/llama8b-reference-2steps.json
```

OLMoE 使用同一公共 `run` 和独立 HF 参考，随后用
`tools/compare_step_topk.py` 比对，仍须进一步补全词表数值门槛。

```bash
MODEL=/path/to/models/OLMoE-1B-7B-0924
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv/bin/cascade run --checkpoint "$MODEL" --device cuda:0 --prompt Hello \
  --max-new-tokens 2 --top-k 10 --weight-store pinned_staging --slots 2 \
  --expert-cache-mib 0 --pinned-budget-mib 512 --gpu-memory-budget-mib 8192 \
  --capture-step-topk --output reports/validation-2026-12-04/olmoe-run-2tokens-topk.json
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv/bin/python tools/benchmark_hf_reference.py --checkpoint "$MODEL" \
  --device-map single --device cuda:0 --input-ids 12092 --decode-ids 13 \
  --top-k 10 --output reports/validation-2026-12-04/olmoe-hf-reference-topk.json
.venv/bin/python tools/compare_step_topk.py \
  --cascade reports/validation-2026-12-04/olmoe-run-2tokens-topk.json \
  --reference reports/validation-2026-12-04/olmoe-hf-reference-topk.json \
  --output reports/validation-2026-12-04/olmoe-step-topk-comparison.json
```

A 通过后才启动真实 ShareGPT 错峰、EOS、取消和连续批。已有重放
工具按实际 SSE token 计数；`--cancel-every 8` 在首 token 后断开，
服务端必须记录取消与 KV 回收。LongBench 超预算请求不送入服务，
保留其 ID 和 token 数。示例：

```bash
MODEL=/path/to/models/Llama-3.1-8B-Instruct
.venv/bin/cascade serve --checkpoint "$MODEL" --device cuda --mode single \
  --max-active 4 --max-batch-size 4 --page-count 256 --slots 2 \
  --gpu-weight-budget-mib 1024 --pinned-budget-mib 512 --port 8000
.venv/bin/python tools/replay_validation_service.py \
  --samples reports/validation-2026-12-04/datasets/sharegpt/samples.jsonl \
  --max-requests 4 --max-new-tokens 8 --arrival-gap-ms 100 \
  --cancel-every 4 --output reports/validation-2026-12-04/sharegpt-b4.jsonl
```

上例 `MODEL` 必须指向 Llama 8B；OLMoE 使用
`docs/VALIDATION_QUEUE.md` 的 OLMoE `serve` 参数。多卡随后按
PP=2、3、4、8 依序执行，32 层 Llama 的层数分配分别为
`16,16`、`11,11,10`、`8,8,8,8`、八个 `4`。每个 rank 记录
`service_startup`、层/权重/KV 归属、通信字节、GPU 峰值、rank 退出码；
八个进程启动本身不算八卡验收。MoE×PP、EP/TP/DP 与未接通模型
继续 BLOCKED，不能绕开公开门禁。70B 与正式数据集评测排在这些
正确性、回收和容量门槛之后。

## 本轮检查

### 2026-12-04 数值续查补充（实际基线 `5bf4652`）

OLMoE 第 0 层聚合顺序已按本机 HF 4.45.2 的 BF16 逐专家语义修复，
16 层原 prefill 逐层输入/router/aggregate 对齐。原 `[12092]`、decode
`[13]` 的**生产路径两步仍未通过**：首步完整词表绝对误差最大 `0.03125`，
Top-k 并列值顺序不同；第二步完整词表最大 `0.21875`，9034 个值超
绝对 `0.05`，Top-k 集合和同 ID 值仍有差异。诊断性页内 SDPA 可将
第二步 Top-k 对齐，但完整词表仍有 1 个值超原绝对阈值；不能据此
签署数值门槛。原 `olmoe-step-topk-comparison.json` 保留不覆盖。
最终小步提交后又从公共 `cascade run` 重放相同 `[12092]`，生成
`[13,309]`，退出 0；对原独立 HF Top-k 参考仍为严格 FAIL：首步
同 ID 最大差 0、排序不同，第二步同 ID 最大差 `0.0625`、集合不同。

Llama 原配置仍是 `8/198` 失败，原 logits prefill/decode 最大差
各 `0.125`。页内 SDPA 实验 provider 在完整模型下仍有 12 个失败点；
第 0 层参考 attention 回灌后，第 0 层输出对齐，第 1 层 attention
重新产生差异，最终 logits 仍失败。回灌不是生产验收结果。已有
`llama8b-reference-repeat.json` 及本轮独立的页内/回灌报告。
进一步逐层回灌后，282/282 诊断比较点通过；32 层 hidden 逐元素
相等。相同 final-norm 输入下 resident 与 streamed LM Head 及 500 个
词表块边界逐元素相等；与 HF 同输入的 GEMM 舍入差最大为
`0.03125`/`0.001953125`，均低于原门槛。全层回灌报告单列为诊断，
**不代表生产通过**。

最小重放命令（只读取本地权重；诊断输出不用于正式计时）：

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv/bin/python tools/replay_llama_layer0_attention.py \
  --checkpoint /path/to/models/Llama-3.1-8B-Instruct \
  --output reports/validation-2026-12-04/llama-layer0-attention-replay.json \
  --tensors reports/validation-2026-12-04/llama-layer0-attention-capture.safetensors
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv/bin/python tools/compare_olmoe_stages.py \
  --checkpoint /path/to/models/OLMoE-1B-7B-0924 \
  --token-id 12092 --capture-layer0 \
  reports/validation-2026-12-04/olmoe-layer0-capture.safetensors \
  --output reports/validation-2026-12-04/olmoe-layer0-capture.json
CUDA_VISIBLE_DEVICES=0 .venv/bin/python tools/replay_olmoe_combine.py \
  --capture reports/validation-2026-12-04/olmoe-layer0-capture.safetensors \
  --output reports/validation-2026-12-04/olmoe-layer0-replay.json
```

完整 CPU 回归 `667` 项、`20` 跳过、0 失败；CUDA 聚焦 13 项通过。
没有启动正式质量、性能、真实 PP 或 70B，也没有重跑已通过的 tiny
NCCL 全矩阵。GSM8K 已扫描本地 JSONL/Parquet 路径；当前无实际样本，
阻塞原因是样本文件缺失，而不是单独缺 `test.jsonl`。

### 原轮检查

项目 `.venv` 的 8 项新增聚焦测试通过；最终完整 CPU 命令
`CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -q`
执行 659 项，641 通过、18 跳过、0 失败，59.486 秒。
`git diff --check` 与 `compileall` 通过。真实模型结果按上文分别
标记短验通过、严格数值失败、未运行；CPU 或语法自检不算作
GPU/质量通过。

## 下一窗口优先级

1. 先定位 Llama 末层/logits 差异与 OLMoE Top-k 数值差异；保留
   当前失败报告和阈值，不通过放宽阈值伪造通过。
2. A 过关后，从 ShareGPT/LongBench 的已选小样本做 B=1/4、
   ragged、错峰、EOS、部分断连；记录 KV、专家缓存和事件回收。
3. 再做 PP=2/3/4/8 的数值、逐 rank 资源/通信和有界退出；然后
   质量 16 条链路、正式评测与关闭 logits 的性能。补齐 GSM8K 本地
   数据文件和 HumanEval 隔离 runtime 前，相关评分保持 BLOCKED。

## 同日续查

数值门槛仍未通过。8 个 Llama 原失败点已复现并逐项定位；OLMoE 的
router、专家与聚合已做真实权重单 token 逐层诊断；tiny NCCL 2/3/4/8
卡通信另行通过。详见 [数值门槛续查](NUMERICAL_DIAGNOSIS_2026-12-04.md)。
上述通信结果不代表真实模型 PP 数值通过，正式性能和质量评测未启动。
