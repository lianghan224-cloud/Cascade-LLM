# 研究路径：多请求、分块 Prefill

**没有改变默认后端，也没有取得新的真实 GPU 或生产资格。** 两条路径复用一个 ContinuousBatchScheduler；它每步只选同一阶段的请求。能支持哪个阶段由真实执行器、Attention 实例和绑定的 BackendPlan 决定，而不是模型名或把若干个 B1 循环起来。

## Native Decode + Gather Prefill

以下命令只读本地权重元数据，不启动服务，不查询 GPU。示例中的权重路径须替换为本机目录。

```sh
python -m tools.serve_native_varlen_research \
  --research-sm sm89 --research-max-context 64 --research-max-requests 4 \
  --research-prefill-batch-tokens 24 --research-workspace-mib 128 -- \
  --checkpoint /data/models/Qwen3-8B --prefill-chunk-tokens 15 \
  --max-active 6 --max-batch-size 4 --page-size 16 --page-count 128 \
  --gpu-weight-budget-mib 4096 --plan-only
```

- 去掉 **研究参数** `--research-prefill-batch-tokens` 就回到原有 singleton full Prefill。不要去掉 `--plan-only`，除非已分配 GPU 并准备正式验收。计划只是能力和预算的检查。
- 示例允许 6 个 active 请求，实际参与一次执行的最多 4 个。每个 Prefill 行最多 15 tokens，总共最多 24。每步检查真实 owner、绝对起始位置、长度、页映射及预算。Q=1 的尾部提示词仍是 Prefill，不因尺寸像 Decode 就改用别的算子。
- Prefill 共享一次模型层权重，在 Gather 中按请求独立读取真实可见前缀、构建正确 mask 并调用 SDPA。它**不是**一个多路 fused Prefill Kernel：有单请求整层 KV 拼接及 GQA 展开，但不把整批 KV 填充到最长请求。Decode 使用原有 Native varlen 物理算子。
- `--research-workspace-mib` 是 Native Decode 的预算。服务**另行预留** Gather Prefill 工作区，按上下文、行长、总 token、GQA、输出、mask、FP32 math 临时空间等保守估算；提交前再检查实际各行。它不是显存峰值实测。权重预算与总显存预算不是同一单位口径。
- 无 fallback；错路由、重复物理页、非本 plan、上下文或 token 超限必须拒绝。旧的 singleton HF 验收及固定分支证据均不覆盖新设置。

### 查看实用 SDPA 的预算和调用宽度

在上方命令的 `--` 之前加入 `--gather-sdpa`，保留 `--plan-only`。查看 `native_phased_decode.execution` 下的 `prefill` 和 `decode`。每个阶段的 `required_bytes` 是按计划上限估算的临时区需求，`reserved_bytes` 是计入显存预算的预留量。Decode 仅检查所选实现的需求，按 `--research-workspace-mib × 1,048,576` 全额预留。Prefill 另行预留其需求量。两阶段的存储可能受异步完成事件约束，计划不假定可以立即复用。

以 BF16、4 个查询头、2 个 KV 头、每头 32 维、16 token 每页为例。最多 16 个请求，上下文 128，每行最多 8 个 Prefill token，整步最多 64 个。SDPA Decode 需要 576,136 B，1 MiB 配额可通过该项检查。Prefill 还需要 662,592 B，合计 `total_reserved_bytes` 为 1,711,168 B。整张卡还须容纳权重与搬运槽、分页 KV、激活、输出头和安全余量。这个计划的 `measured` 为 `false`，实际峰值须在目标卡另测。

每层调度 N 个请求时，Gather Prefill 和实用 SDPA Decode 各自执行 N 次宽度 1 的调用，Varlen Decode 将 N 个请求打包为 1 次调用。计划中的 `operator_width_at_max` 和 `operator_calls_per_layer_at_max` 描述上限场景。核查实用 SDPA 执行回执时，分别读取 `native_phase_binding[8]` 的调度请求数、`[11]` 的每次调用宽度和 `[12]` 的调用次数，并与实际算子记录核对。

## ActiveTier 精确分页研究

只有用 `TieredDenseRaggedPlan(..., allow_ragged_prefill=True)` 显式绑定到满足 adapter 能力契约的真实 Dense 执行器和 BackendPlan 才能启用。Prefill 和 Decode 由同一真实物理 Attention 实例执行，阶段由 WorkItemMeta 记录。每步约束包括有效行数、token 总数、可写页数；保留一个热页用来流式读取冷页。整请求的页预留另外控制准入；不能把 logical page ID 数当成实际 GPU+CPU 存储容量。

CPU 开发样本是固定种子的 tiny BF16 两层 Llama，不是 8B 权重、GPU 或吞吐数据。在 Torch 2.4.1+cu121 的 CPU 路径上，33 个相同位置的完整 logits 行在旧 singleton 与新多请求分块之间逐位相等。两条路径对独立 HF 的全量 `.05/.05` 和 greedy 相同，但 `torch.topk` 排序有 4 行不同、稳定 token-ID 排序有 6 行不同。因此 **Tiered 此样本的严格 HF 资格为 FAIL**。

```sh
# checkout 内运行；输出必须是不存在的新文件。资格不通过时返回码为 1。
python -m tests.test_ragged_prefill_schedule --hf-report /tmp/tiered-strict-report.json
```

任何实际 GPU 案例仍需独立保留权重与源码身份、真实物理算子、各请求位置、全词表及完成事件。CPU oracle、元数据计划与真实 GPU 测量分别报告。
