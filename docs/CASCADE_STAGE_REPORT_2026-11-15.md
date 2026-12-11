> Historical record. Current source and qualification status: [STATUS.md](STATUS.md). Archived raw evidence: [index](HISTORY_ARCHIVE_INDEX.md).

# Cascade-LLM 阶段报告（2026-11-15）

## 范围与版本

- 工作分支：`work/cascade-maintenance`。本报告依据代码提交 `7570b7b`，从 `framework-v0` 的 `2f8ed329fda4af2db324921b8bd359e91e5f3837` 推进 155 个本地提交。
- 本阶段完成静态检查、CPU 单元测试、确定性 tiny checkpoint、Gloo 双进程和假事件验收。除进度文件记录的早期 tiny 单卡 smoke 外，本轮服务接线没有占用 GPU。
- 本报告只给当前代码的轻量验收结论。历史真实模型结果保留原记录，不作为新路径的设备资格证明。

## 完成情况

| 任务 | 阶段结论 | 主要证据与边界 |
| --- | --- | --- |
| R0、R1 | CPU 验收通过 | 从 `framework-v0` 推进；README、文档索引和支持状态一致。根目录 `AGENTS.md`、执行方案与详细进度按原约定留在本机，公开阶段结论由本报告承载。 |
| M0.1–M0.3 | CPU 验收通过 | Wheel 入口、tiny 元数据预检、70B compressed-tensors 同布局 fixture、旧 schema 和 MoE 缓存事务/在途槽复用门禁通过。真实 shard、CUDA event 待 V01/V02。 |
| M1.1–M1.5 | CPU 验收通过 | run/chat/validate/benchmark 共用策略解析；单请求生成步进、批请求 KV、采样、MoE 调度、Qwen3 与 AWQ/GPTQ 限定 fallback 已接。保留 `load_time_seconds` 语义，新增启动、staging、LM Head 和 H2D 统计。真实模型与设备数值待 V01–V03。 |
| M2.1 | CPU 验收通过 | PP 1/2/3/4/8 rank 规划、80 层三段 27/27/26、rank-local 权重/KV 归属、Gloo 帧与错误回传通过。多 GPU 数值待 V04。 |
| M2.2 | CPU 验收通过，GPU 待验证 | `cascade serve` 的 CPU single/Gloo PP=2 复用连续批调度器、执行器与 SSE。CUDA single/NCCL PP=2 已接 rank-local arena、resident、KV 和帧协议；仅 `--plan-only`、低显存前置拒绝经 CPU/mock 验证。真实 NCCL 服务待 V04/V06。 |
| M2.3、M3 | CPU 验收通过 | Mixtral/Qwen3-MoE 适配与 CPU 路由参考、EP/TP 及组合拓扑、Gloo 通信和故障回滚通过。真实专家缓存、EP/TP 设备执行待 V02/V05。 |
| M4–M5 | CPU 参考在推进 | DeepSeek V2-Lite/V3、Qwen3.5 dense/MoE 的本地文本 tiny 元数据到 logits 参考已覆盖；跨节点 PP/EP 仅 CPU/mock 协议。公开高级模型执行继续按能力门禁拒绝，真实权重、视觉/MTP、大模型与跨节点设备资格待 V07。 |

## 入口、门禁与资源生命周期

- 公开单请求入口：`cascade validate/run/chat/benchmark`。实验服务入口：`cascade serve --mode single --device cpu|cuda`；PP=2 由同节点双进程 `torchrun` 启动。`--plan-only` 在分配前报告有效调度配置、层归属及逐 rank 权重/KV 字节。
- 服务明确拒绝非 Llama、绑词表、非 BF16、DP/EP/TP 不为 1、PP 超出 single/pp2、跨节点 PP=2 错映射、无效请求 token/上下文及超 128 MiB 的 CPU rank 权重加 KV 预算。CUDA/NCCL 仍标记为未获设备资格。
- CPU 单卡和 Gloo PP=2 短请求均得到 HTTP 200、2 个 token、1 个 done。Gloo rank0 收到 SIGINT 后双进程退出 0；缺 tokenizer 的部分初始化在约 5 秒内失败退出。worker 故障注入使 SSE 以 error 终止，协调 rank KV 页归零。MoE、KV、pinned 资源聚焦回归共 56 项通过。

## 检查结果

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -m unittest discover -s tests -p 'test_*.py' -q
git diff --check
.venv/bin/python -m compileall -q layer_streaming tools
```

完整 CPU 套件：**620 项，602 通过、18 跳过、0 失败**；`git diff --check` 与语法编译通过。18 项跳过保留原测试条件，本阶段没有将其计为通过。上述结论来自 `7570b7b` 的最终检查；本报告仅增加文档。

## 待实测与下一步

| 队列 | 待验证内容 |
| --- | --- |
| V01–V03 | 固定 revision 的 Llama 8B、70B INT8、OLMoE、Mixtral、Qwen3 及 codec 真实数值、设备内存、时间线和缓存行为。 |
| V04 | 用同一份本地 Llama 8B 和固定 token IDs，先做单卡/NCCL PP=2 短验；要求逐步 logits 容差、greedy、rank 权重/KV、峰值显存和双进程退出全部满足 [验证队列](VALIDATION_QUEUE.md)。短验通过后再验 `cascade serve` CUDA/NCCL。 |
| V05–V07 | EP/TP 实机与组合、服务压测/长跑、跨节点及高级模型权重与能力资格。 |

进度记录最近一次设备检查时缺本地 revision-pinned Llama 8B，且选定 GPU 空闲显存不足；该状态需在实测前重新核对。当前不宣称 CUDA/NCCL 服务、真实高级模型或性能已通过。复现命令、记录字段和通过条件以 [验证队列](VALIDATION_QUEUE.md) 为准；当前公开能力以 [状态页](STATUS.md) 为准。
