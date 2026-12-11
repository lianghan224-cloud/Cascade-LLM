> Historical record. Current source and qualification status: [STATUS.md](STATUS.md). Archived raw evidence: [index](HISTORY_ARCHIVE_INDEX.md).

# Cascade-LLM 当前项目状态与评估材料

日期：2026-12-02。代码基线：`work/cascade-maintenance` 的
`821eb910281009bb765caf39d68ca56bccb00ca2`。本文供外部 GPT 或人工审查；
它记录该代码基线的事实，不把 CPU 模拟、历史报告或可构建 Wheel 当作实机资格。

## 1. 一页结论

Cascade-LLM 的当前方向是 **CPU 内存充足、小显存 GPU 工作站上的权重流式推理**。
主要权重在 Host，运行时用受预算约束的 Pinned Staging、H2D、GPU Slots、
Paged KV 和专家缓存处理请求。最近 C0–C5 工作已把 Llama Dense 的单卡、
连续批和单机 N-rank PP，以及 OLMoE 单卡的代码调用链接到公开入口。
Qwen3 Dense 有公开 tiny CPU 执行证据。**这些是代码和 CPU 阶段结论；
新路径尚未取得真实权重、CUDA/NCCL 数值、显存峰值或性能签署。**

项目仍是研究原型，不应标为生产服务、通用 Hugging Face 推理引擎，
也不应以历史单卡 CUDA smoke 推断本次改造的设备结果。

| 维度 | 当前结论 |
| --- | --- |
| Git | `framework-v0` 祖先为 `2f8ed329fda4af2db324921b8bd359e91e5f3837`。原始 `821eb91` 报告起草时，本地比跟踪引用 `bcdb70132a6b72da75121d73908117fde3538844` 多 22 个提交；这是历史快照。后续已推送至 `1c0df79`，本轮状态见第 10 节。 |
| CPU 全套 | 离线、禁 CUDA 条件下 639 项：621 通过、18 跳过、0 失败；耗时 56.956 秒。18 项没有计入通过，包含需要 CUDA/特定硬件的测试。 |
| Wheel | `cascade_llm-0.1.0-py3-none-any.whl` 构建成功；安装后 `run/chat/validate/benchmark/serve --help`、tiny BF16 metadata 和 Llama CPU 两 token 生成通过。隔离 Wheel 环境从项目 `.venv` 借用第三方依赖；没有独立重装全部依赖。 |
| 实机 | 本次 C0–C5 开发未下载真实权重、未运行 GPU/NCCL、性能或长跑。V-W1–V-W5 均为待执行。 |

## 2. 项目范围与版本关系

- 旧 R0–M5 执行方案和进度保存在本地 `.codex/`；它们包含阶段性 CPU 结果。
  [2026-11-15 阶段报告](CASCADE_STAGE_REPORT_2026-11-15.md)基于更早的
  `7570b7b`，不能覆盖本报告的代码基线和设备门禁。
- 新工作站收尾计划要求 C0 请求/协议修复、C1 公共引擎与预算、C2 批内
  权重复用、C3 rank-local N 卡 PP、C4 OLMoE 端到端、C5 安装与文档。
  本次提交范围从 `42df197` 至 `821eb91`，均保留在当前工作分支。
- F1 将 Mixtral/Qwen3-MoE 接到公共引擎，F2 实现 MoE×N 卡 PP，F3 在
  真实时间线后优化。这三项仍是后续路线；EP/TP/DP 服务组合与跨节点
  也不属于当前已接通能力。

## 3. 公开入口与实际调用链

| 路径 | 当前调用链 | CPU 证据 | 限制 |
| --- | --- | --- | --- |
| Llama Dense `cascade run/chat/benchmark` | CLI 配置/能力预检 → adapter/`ExecutionPlan` → `open_dense_streaming_resources` → `MultiDtypeWeightStore` → `MixedDtypeRuntime`/vocab runtime → Llama executor → `GenerationSession` | 共享资源构建、tiny、策略和生命周期回归 | CUDA 大权重数值、峰值、H2D 次数未实测；三入口仍有各自的外围选项和报告逻辑。 |
| `cascade run --device cpu` | Llama/OLMoE 用 HF CPU reference；Qwen3 Dense 用 Cascade CPU executor 与本地 safetensors | Llama/OLMoE 两步生成与 HF tiny 对照；Qwen3 tiny 公开入口两 token | CPU reference 是独立后端，不代表 GPU 流式引擎通过；Qwen3 路径限 128 MiB tiny fixture，且缺原生 HF Qwen3 AutoModel 的独立端到端 oracle。 |
| `cascade serve --mode single --device cuda` | 配置预检 → `plan_dense_rank_budget` → `DenseRankStreamingEngine` → 有界 Host staging/GPU slots → `ContinuousBatchScheduler` → SSE | CPU spy 证实启动器调用流式 engine；HTTP 和调度契约用 CPU 验证 | CUDA 服务未执行真实请求。CPU service 是显式 resident reference，不是 GPU 默认实现。 |
| `cascade serve --mode pp --pp N` | 非均匀层/设备规划 → 每 rank 局部计划/权重/KV → `PipelineBatchRuntime` → Gloo/NCCL activation handoff → 最末 rank 采样回传 | PP=2/3/4 CPU Gloo 真实多进程 HTTP 短生成；N=1/2/3/4/8 规划；中间 rank 失败假传输检查 | N=8 尚无八进程 HTTP 短验；NCCL/真实 N 卡和真中间 rank 故障待验证。 |
| `cascade run` OLMoE CUDA | `plan_olmoe_streaming` → attention 按层流式 → router/dispatch → 精确选中专家 → `ExpertScheduler`/cache/临时槽 → combine → LM Head/采样 | 入口 spy、B=1/4 attention+expert+输出 CPU 方程对照、预算拒绝、MoE 缓存假事件回归 | 仅单卡 `run` 接线；真实 CUDA 专家事件、数值、峰值和服务批路径未实测。 |

代码定位：`layer_streaming/cli.py:220`、`tools/run_llama31.py:442`、
`tools/serve_gloo_pp_cpu.py:67`、`layer_streaming/engine.py:45`、
`layer_streaming/batch_generation.py:10`、`layer_streaming/pipeline_n_runtime.py:40`、
`layer_streaming/moe/olmoe_engine.py:39`、`layer_streaming/cpu_reference.py:10`。

## 4. C0–C5 逐项状态

状态含义：**CPU 通过**指对应轻量证据存在；**代码接通、设备待验证**
指入口和实现相连，但尚无真实设备结果；**未完成**指仍缺指定执行路径。

| 任务 | 当前判断 | 可核对证据和剩余边界 |
| --- | --- | --- |
| C0.1 请求回收 | CPU 通过 | 完成事件消费后 retire，历史诊断限 64；1000 短请求/取消循环检查请求对象、DP owner、KV 页回收。`tests/test_service_sse.py:109`。 |
| C0.2 参数语义 | CPU 通过 | 默认 top-k=10、最小 HTTP 无 sampling、旧 `vocab_mode` 冲突、JSON/CLI 选项来源、0/False 与缩写检查。 |
| C0.3 传输边界 | CPU 通过 | Gloo/NCCL 8 MiB payload 与 4096 IDs 协商，header ACK/NACK；`hidden=4096`、两个 128-token 合批和超限拒绝经 Gloo 验证。真 NCCL 故障恢复待设备。 |
| C0.4 空闲/失联 | CPU 通过 | store doorbell/heartbeat 与工作超时分离；11 秒空闲后 CPU Gloo HTTP 返回 200、2 token、1 done。NCCL 空闲恢复待设备。 |
| C1 公共引擎/预算 | 代码接通、设备待验证 | run/chat/benchmark/serve 共用 `open_dense_streaming_resources`；服务 CUDA 改为 rank-local staging/slots，不再以全量权重 `.to(device)` 为主路径；Host/Pinned/GPU/KV/激活/workspace 分项预检。跨入口同配置的**完全相同有效计划**及真实分配峰值尚无全面证据，应单独审计。 |
| C2 批复用/隔离 | CPU 通过、H2D 待设备 | ragged/chunked prefill、逐请求采样/取消、SSE 后台 pump 和有限输出队列；B=16 packed Dense 工作项每单元执行一次且与 tiny HF 对齐。真实 GPU H2D 提交次数和吞吐未测。`tests/test_batch_work_item.py:109`。 |
| C3 N-rank PP | CPU 部分通过、设备待验证 | 显式设备列表、非均匀切层、rank-local 权重/KV，PP=2/3/4 Gloo HTTP 短验。N=8 仅规划；真 Gloo 中间 rank 故障、CUDA/NCCL 数值和有界回收仍需检查。`tests/test_serve_pp3_integration.py:20`、`tests/test_pipeline_n_failure.py:58`。 |
| C4 OLMoE | 代码接通、设备待验证 | 单卡公开 CUDA 入口已进入 attention/专家流式 engine；零持久 cache 仍预算一个临时专家槽；B=1/4 CPU 方程与 HF、预算前置拒绝通过。GPU 端到端与批内专家并集的真实传输次数未验证。`tests/test_olmoe_engine_plan.py:19`。 |
| C5 安装/文档 | CPU 通过、设备待验证 | Wheel 安装、CLI help、tiny metadata/CPU 生成；README、索引、状态、四组目标配置和验证队列已写。本文修正 PP=4 状态和信号退出码说明。 |

## 5. 参数、资源与精度口径

| 用户参数/资源 | 落点 | 仍需确认 |
| --- | --- | --- |
| `--weight-store`、`--slots`、`--prefetch-depth` | ExecutionPolicy → Host staging/`MixedDtypeRuntime`；depth 0 是同步模式 | full pinned 与 staging 的同预算真实峰值/时间线。 |
| `--embedding-mode`、`--lm-head-mode`、`--vocab-chunk-mib` | vocab plan → `MixedVocabStreamingRuntime`；legacy `vocab_mode` 冲突拒绝 | 大 LM Head 的真实 pinned/GPU 峰值和等待。 |
| `--max-active`、`--max-batch-size`、`--prefill-chunk-tokens`、`--page-count` | 服务 scheduler 与 Paged KV 准入；8 不是架构硬上限，B=16 CPU 测试存在 | CUDA batch 的 KV/激活/通信联合上限与实际拆分。 |
| `--pp`、`--devices`、`--layer-counts` | 每 rank 切层、权重/KV 归属与 activation 协议 | 非连续设备上的 NCCL 与 PP=3/4/8 实卡。 |
| `--expert-cache-mib`、`--pinned-budget-mib`、`--gpu-memory-budget-mib` | OLMoE Host/GPU 预检、专家 cache 和临时槽 | CUDA event 防提前复用、峰值与关闭。 |

Host 报告区分 pageable arena、Pinned arena/staging 与 checkpoint 转换临时空间；
Pinned 是 Host 总量的子集。GPU 预算区分 resident、slots、workspace、KV、
激活、MoE 持久/临时槽和余量。`load_time_seconds` 保持旧语义，即 checkpoint
填充；另列 arena 分配、resident 装载、runtime ready、首 token。相关实现见
`layer_streaming/engine.py:83`、`layer_streaming/moe/olmoe_engine.py:39`、
`layer_streaming/reporting.py:146`。

INT8/INT4 存储格式与实际 H2D 格式不能混写。限定布局的 AWQ/GPTQ
在 Host 解码为 BF16/FP16 dense 权重，H2D 按扩展后的字节计；70B
INT8 per-channel fallback 则传 INT8 权重及 BF16/FP16 scale，在 GPU
可复用 workspace 中逐矩阵反量化，H2D 按量化存储字节计，另计 GPU
反量化 workspace。70B compressed-tensors 仅有元数据和同布局小 fixture
证据；真实 shard、逐步 logits 与性能仍未核验。

## 6. 检查命令、结果与可重复性

以下为代码基线 `821eb91` 上已执行的最终 CPU 命令；不是本文新增测试：

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -q
git diff --check
.venv/bin/python -m compileall -q layer_streaming tools
.venv/bin/python -m pip check
```

结果：`Ran 639 tests in 56.956s`，`OK (skipped=18)`；diff/编译通过，
`pip check` 输出 `No broken requirements found.`。运行环境 Python 3.10.12、
PyTorch 2.4.1+cu121、Transformers 4.45.2；测试设置禁用了 CUDA。
原始日志位于本机 `/tmp/cascade-cpu-final3.log`，未提交到仓库。

Wheel 构建使用 `pip wheel --no-build-isolation --no-deps`；生成包 SHA-256：
`f13518122847ab3111a24256208d1cd5fffcac4c255200f5e8454fb59ec3d954`。
它安装至 `/tmp/cascade-wheel-final/clean`，在该虚拟环境中借用项目 `.venv`
已装依赖后 `pip check` 通过；从安装包加载的 `layer_streaming` 路径指向
该虚拟环境的 `site-packages`。五个公开子命令 help 均退出 0，tiny BF16
`validate --metadata-only` 报 `ok=true`，tiny Llama CPU `run` 生成两 token。
没有把 help 或 Wheel 构建视为 CUDA 推理通过。

## 7. 当前能力矩阵与明确拒绝

| 架构 × 路径 | 当前证据 | 对外判断 |
| --- | --- | --- |
| Llama BF16 CPU tiny single/batch/PP | 数值 fixture、B=16，PP=2/3/4 Gloo HTTP | CPU 轻量通过；真实 CUDA/NCCL `device_pending`。 |
| Llama 8B BF16、70B INT8 来源 | 8B 历史结果、70B metadata/小 fixture；当前新路径无真实短验 | 不可宣称新路径数值或性能合格。 |
| Qwen3 Dense | 公开 tiny CPU Cascade executor 到 token，直接 CPU 层方程 | CUDA/真实 checkpoint 未合格。 |
| OLMoE BF16/FP16 单卡 | 公开 CPU HF reference；CUDA 入口/预算/专家调用接线，B=1/4 CPU 方程 | `device_pending`；不能宣称真实专家传输或端到端 GPU 正确。 |
| Mixtral、Qwen3-MoE | adapter、metadata/路由 fixture | 公共执行尚未接通，属 F1。 |
| MoE×PP、EP/TP/DP 服务 | 局部拓扑/协议契约 | 当前服务拒绝，属 F2 或后续版本。 |
| DeepSeek、Qwen3.5 | 部分 metadata/CPU 参考 | 公共工作站 GPU 路径未接，继续能力门禁。 |

服务入口在 `tools/serve_gloo_pp_cpu.py:113` 拒绝 DP/EP/TP 不为 1，
在 `:121` 起要求 Llama、未绑词表、BF16、每 rank 至少一层；CPU fixture
另有每 rank 128 MiB 限制。`run` 的 CPU/OLMoE 分支会拒绝显式但未接通
的选项，见 `tools/run_llama31.py:449`。

## 8. 建议评估者重点检查的风险

1. **设备数值与资源峰值**：先用同一份 8B 权重做单卡、PP=2 对照，确认
   逐步 logits/greedy、每 rank 权重/KV 归属、H2D 实际格式、GPU 峰值和退出码；
   再扩 PP=3。CPU/Gloo 不能替代 NCCL。
2. **OLMoE 路由与生命周期**：检查真实 GPU 上的路由 ID、专家并集、
   零 cache 临时槽、event 后复用、取消/初始化中途失败后的释放。
3. **预算模型**：审计 Host/Pinned/GPU 各项是否按同时存活峰值求和，尤其
   LM Head、量化解码临时张量、PP activation、CUDA allocator 保留内存。
   CPU planner 通过只证明拒绝逻辑，不证明真实峰值。
4. **跨入口一致性**：Dense 入口共享资源构建函数，但 run/chat/benchmark
   与 serve 仍有不同的外层参数和预算函数。请检查同模型同配置是否得到
   一致有效策略，并找出静默忽略或 fallback。
5. **故障与取消**：已有 PP=2 真 Gloo worker 退出回归；PP=3 中间 rank
   失败目前为假传输。需做真实 Gloo/NCCL 故障注入和有界关闭。
6. **文档/版本**：历史阶段报告依据旧 SHA；原始 `821eb91` 报告起草时
   22 个代码提交尚未推送，后来已推送至 `1c0df79`。评估时仍须绑定
   第 10 节的新代码基线，不能把旧 CPU 数量归给新代码。

## 9. 待实测队列与给 GPT 的评估问题

复现命令、输入约束、结果字段和通过条件见
[V01–V07 / V-W1–V-W5 验证队列](VALIDATION_QUEUE.md)。顺序建议：
V-W1 单卡 Dense 容量与数值 → V-W2 批和服务 → V-W3 PP=2/3 →
V-W4 OLMoE → V-W5 生命周期和时间线；在数值与容量签署前不做性能排名。
N=8 八进程 CPU HTTP 短验也是剩余轻量验证，尚未执行。

请评估者基于**本报告所列代码基线**回答：

1. 四条主调用链是否真的满足工作站权重流式目标？请指出可复核的
   代码证据与未闭合的边界，不把 CPU mock 当设备结果。
2. C0–C5 哪些可以签署为 CPU 通过，哪些仅能写代码接通或待验证？
   是否存在报告遗漏的静默参数、预算或回收问题？
3. V-W1–V-W5 的顺序、输入和通过条件能否捕获致命数值/容量错误？
   若不够，请给出最少的补充用例。
4. 当前最优先的三个风险是什么？请按“可能性、影响、可用证据、
   下一条最短验证命令”排序。明确区分已证实缺陷与推断。

原始 `821eb91` 快照没有推送、发布或运行真实模型/GPU；随后工作分支
已推送到 `1c0df79`。后续结论应绑定新 Git SHA、模型不可变 revision、
设备和完整命令。

## 10. 2026-12-03 工作站收尾增量

原始报告的代码基线仍为完整 SHA
`821eb910281009bb765caf39d68ca56bccb00ca2`，原始 639 项 CPU 结果
仍只归于该 SHA。`1c0df796a1f0a5fe4fb6c378e6f470fe872dfd96`
已推送到 `origin/work/cascade-maintenance`。本轮从该 SHA 审计，开工时
本地与远端一致、无后续提交或用户改动。本轮代码基线为
`7a7340da463cbc89bda814646c36c4835a088923`，三个代码提交为：

| 提交 | 已接通的行为 | CPU 证据 |
| --- | --- | --- |
| `dac09a8bc05921c98e0c0d04bf01621631978c5f` | OLMoE engine 可使用外部共享 KV manager；按整池页数预算，不再额外分配单请求 KV。 | 4 项 planner 回归通过，整池字节与不足预算拒绝明确。 |
| `6dba1b09f0e5e5b17269c787ee69baf4f8949ed7` | PP 集成无论进程是否已退出都检查 launcher 返回码；超时强杀和清理异常判失败。 | PP=2/3/4 Gloo HTTP 与模拟预退出、超时共 2 项通过。 |
| `7a7340da463cbc89bda814646c36c4835a088923` | `cascade serve --mode single --device cuda` 按 OLMoE 配置创建共享 KV、`OlmoeStreamingEngine`、`ContinuousBatchScheduler` 和 `StreamingBatchService`；预算推出工作项 token 上限并分步执行。 | 真实构造入口注入 CPU 设备/传输，经过 `engine.run` 和真实 ExpertScheduler；B=1/4、ragged、chunked prefill、迟到请求、逐请求采样/EOS、部分取消、断连、异常、专家并集去重和 KV/临时槽回收通过。 |

CPU 契约测试使用真实的构造、请求调度和专家调用链，但用 CPU 权重
和假 CUDA event/stream 代替设备传输。独立的 `run --device cpu` OLMoE
仍是 HF reference。CUDA 入口代码接通，**没有真实 GPU 推理证据**。
服务仅放行单卡、未绑词表 BF16 OLMoE；MoE×PP、Mixtral、Qwen3-MoE、
DP/EP/TP 组合及 CPU MoE 服务仍明确拒绝。

最终 CPU 命令：

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -q
```

结果为 `Ran 646 tests in 57.080s`，628 通过、18 跳过、0 失败。
OLMoE 聚焦 7 项、batch scheduler 12 项、serve entry 1 项、
PP 集成 2 项均通过。`git diff --check`、`compileall -q layer_streaming tools`
和项目 `.venv` 的 `pip check` 通过；`cascade serve --help` 可见新的
专家 cache 和 GPU 总预算参数。没有重建 Wheel；原始 Wheel 证据只归于
`821eb91`。

直接使用的 OLMoE 单卡批服务命令、请求 JSON 与实机通过条件见
[V-W4 验证队列](VALIDATION_QUEUE.md)。`--plan-only` 需明确传入
`--gpu-memory-budget-mib`；正式启动未指定时使用 CUDA 可用显存作总预算。
一次工作的 token 上限受 GPU 激活、Top-k、专家缓存/临时槽和整个
KV page pool 共同约束。合法大批分工作项推进；最小一个 token 也放不下
则在创建 KV manager 前拒绝。

| 能力 | 当前状态 | 剩余验证 |
| --- | --- | --- |
| Llama Dense CPU reference / CPU Gloo PP | CPU 契约与 PP=2/3/4 HTTP 通过 | 真实 Llama 权重、CUDA/NCCL 数值及峰值，V-W1/3。 |
| OLMoE CPU reference | HF tiny reference；非工作站 GPU 路径 | 与新服务结果逐请求对照，V-W4。 |
| OLMoE 单卡 continuous batching | 实际公共构造和 CPU 注入契约通过；GPU 代码接通 | 真实 CUDA event、精确路由/输出、H2D 去重、峰值、取消/断连/异常后的回收，V-W4/5。 |
| Mixtral、Qwen3-MoE、MoE×PP | 继续拒绝；分别属 F1/F2 | 后续独立实现，不计入本轮。 |
| 性能和长跑 | 未执行 | 先完成 V-W1–V-W4 数值/容量，再执行 V-W5。 |

本轮没有下载真实权重、运行 GPU、性能或长跑。三个代码提交和本报告
初版已推送到 `origin/work/cascade-maintenance` 的
`3cec528ce41b194b270e28010994034dcee9e531`；远端可按该 SHA
检查源码和本轮 CPU 证据。

## 11. C6 计时收尾（2026-12-03）

历史结果仍绑定第 10 节各自的 SHA。以
`f4c787a4ac069c40316ed688dde650d2c0b52e1a` 为本轮审计基线，
开工时本地 HEAD 正好位于该提交，工作树干净，无基线后提交。
本轮代码提交 `bf19821332e33633b8cb904c1eeccc004a9cc623` 增加
`GenerationTiming`、请求计时和完整生成对比检查，接入流式 run/chat/serve；
benchmark 明确标为 `preset_token_forward_microbenchmark`，不能与
AirLLM 完整生成直接比较。旧 run prefill TTFT 和 checkpoint fill
`load_time_seconds` 保留原义，新增 `timings.c6` 独立记录。

计时边界：初始化从元数据预检后、Arena/Pinned/权重加载前开始，资源
与设备同步后标记 ready。首 token 只在 `decode_one` 采样后或服务将
采样 token 放入 SSE 队列后标记。请求结束时同步设备；新 token 数量
排除 prompt/padding。服务的观测层始于 HTTP server 收到请求，止于
服务 SSE 队列，客户端网络传输另测。配置记录含 checkpoint 路径与
可用 revision、权重/Host/Pinned 策略、预算、slots/prefetch、KV 与
拓扑；不同配置得到不同指纹和初始化记录。未提供不可变 checkpoint
revision 时报告 null，真实对照必须另行固定 revision。在线 Pinned
模式热切换不支持，切换耗时 unavailable；full Pinned 与 staging
分别初始化。当前服务仍只放行 bounded staging。

AirLLM 对照口径：双方用相同输入 IDs、checkpoint revision、精度、
设备/预算、采样/EOS 与实际新增 token 数，统一完整 `generate` 外层
墙钟并在起止同步设备；输出 token/s = 实际新增数 / 完整生成秒数；
加速比 = AirLLM 秒数 / Cascade 秒数。`tools/compare_generation_reports.py`
拒绝 preset-token 微基准、不同观测层、不同 workload 和不同输出数。
实际 AirLLM 对照、GPU 时钟/同步以及冷/热/稳态数据仍待 V-W5。

本轮聚焦：计时/SSE/OLMoE 构造/benchmark/PP=2/3/4 共 22 项通过；
run/chat/入口兼容共 14 项通过。最终完整 CPU：
`CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -q`，
651 项、633 通过、18 跳过、0 失败，57.979 秒。
`git diff --check`、`compileall -q layer_streaming tools`、
`.venv/bin/python -m pip check` 通过，公开 run/chat/benchmark/serve
`--help` 退出 0。18 项按原有设备/环境跳过；本轮未重建 Wheel。

C0–C5 Dense/MoE continuous batching、共享 KV 和 PP 修复保留。能力
边界仍见第 10 节：CUDA/NCCL/真实权重数值与峰值 V-W1–V-W4 待设备
签署，V-W5 生命周期/性能/长跑及 AirLLM 对照延期。F1/F2 模型和
MoE×PP 未新增。C6 后冻结当前候选功能范围；本轮仅本地提交，未推送。
