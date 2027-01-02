# 混合状态与配置级准入

`ContinuousBatchScheduler` 仍是唯一的请求队列。旧入口不提供
`hybrid_binding` 时沿用原 KV 分配、分页 Attention 和数值路径。
显式的 Qwen4 研究绑定只支持单请求 CPU 文本计算；不会注册 CUDA provider，
不会用 HF 代跑，也不能据此启动生产服务。

## 资源与生命周期

`layer_streaming.state_resources.StateSpec` 的容量为
`fixed + per_unit * ceil(tokens / unit_tokens)`。逻辑页数与字节数不可相加。
`qwen4_cpu_persistent_specs` 分列逻辑 KV 层页数、连续 CPU K/V backing、
FP32 递归矩阵、卷积历史、索引、未完成压缩组尾部、PLE 短历史和卷积。
持久/暂存两代状态按两份保守预留。层内中间张量、权重、mmap、pinned
配额和框架分配器不等于该金额；workspace 是使用者提供的额度，不是实测峰值。
`BudgetGroup` 可限制同一设备上多种字节额度的总和，并将固定共享部分只收一次。
研究 CPU 模型不具备物理分页或页式 QSA 的验收证据。

调度器持锁联合预留资源，不足不出队。租约带实例身份和代次，不接受同值伪造；
更新先暂存，等适配器确认计算完成才发布位置及所有层的新状态。CPU 暂存失败
不触碰已提交状态。完成性未知则保留两代状态，停止相关准入与复用；
处于此情形的服务非 ready，不能通过再次释放或重放计算挽救。不支持混合状态
prefix 共享、fork、投机回滚，也不将同步 CPU 运行称为 CUDA fence 实测。

## 显式 CPU 研究入口

仅用本地 checkpoint。以下是 Python API，不是 HTTP 服务认证：

```python
import torch
from layer_streaming.batch_scheduler import ContinuousBatchScheduler
from layer_streaming.chat import SamplingConfig
from layer_streaming.model_registry import raw_config
from layer_streaming.qwen4_state_adapter import Qwen4ResearchCPU, qwen4_cpu_state_specs
from layer_streaming.qwen4_text_weights import Qwen4TextTensorStore
from layer_streaming.state_resources import resource_demand

# checkpoint: 本地模型目录；workspace_bytes、state_host_bytes: 显式额度。
# host 额度覆盖状态与声明的工作区，非整进程 RSS 上限。权重另外核算。
cfg = raw_config(checkpoint)
specs = qwen4_cpu_state_specs(cfg, dtype=torch.bfloat16, page_size=16,
                              workspace_bytes=workspace_bytes)
caps = resource_demand(specs, 16)
with Qwen4TextTensorStore(checkpoint, cfg) as weights:
    backend = Qwen4ResearchCPU(cfg, weights, dtype=torch.bfloat16, capacity=caps,
                               workspace_bytes=workspace_bytes, state_host_bytes=state_host_bytes)
    scheduler = ContinuousBatchScheduler(None, backend, backend, hybrid_binding=backend,
                                         hybrid_mode="research", max_active=1, max_batch_size=1,
                                         prefill_chunk_tokens=4, max_context_tokens=16)
    try:
        item = scheduler.submit(1, token_ids, SamplingConfig(top_k=1, max_new_tokens=2))
        while item.status not in {"finished", "cancelled"}:
            step = scheduler.step()
    finally:
        scheduler.close()
```

B1 研究 CPU 路径有 128-token 硬上限，也不能超过配置给出的更小上限。
`tests/test_qwen4_qsa_boundaries.py` 单独使用已有 CPU QSA 函数及合成历史，
验证 2,052 个有效 token 首次需要排除完整组及随后新尾部；该测试不是
35B 长上下文推理或实际 KV 页代次测试。

## 生产资格

`layer_streaming.qualification` 的审核记录以完整配置身份为键，绑定 checkpoint、
配置、tokenizer、模板、源码、设备和软件栈、各层几何、状态布局、实际两阶段
provider、dtype、放置及容量。数值、生命周期、压力、性能、超显存与回滚
证据分别不可缺失。已发版本的探针和允许列表由项目代码持有，不从 CLI、
模型目录或状态字符串导入。**本版混合执行的允许列表为空**；空表、
无实际 probe、身份变化或形状超界均不开放。

`VerifiedCheckpointFrontend.capture` 供受控录入时一次性核对真实文件内容和已
加载的 fast tokenizer；`verify` 是显式完整内容复核，不在每个 token 上执行。
`verify_metadata` 只是便宜的变动告警，文件大小和时间戳相同不证明内容相同。
将来注册生产探针还须证明实际载入的不可变权重与实测前端、后端和设备绑定。
当前不把已有 CPU 样本或旧 GPU 报告移植为新的生产资格。
