# B4：共享权重分片的传输验收

范围只包括一个实际加载的单卡 Native Dense 服务在 Decode 工作项中流式传输的 Transformer 权重。常驻权重、词表、KV、MoE 各算各的；软件记录的 copy 载荷不是 PCIe 实测字节。本项不单独签发数值正确性、性能或生产资格。

在确认 GPU 可用并授权之后，从干净的同一候选检出运行以下命令。输出必须是仓库外的新目录。manifest 选已固定的 Native 研究入口和 GPU 预算，workload 采用 `cascade.d3.workload.v1`，至少两个有重叠 Decode 阶段的请求，每个至少生成两个 token。若预算使所有 Transformer 权重均常驻，本项会拒绝而不是产生“零重复”结果。

```sh
python -m tools.compare_weight_transfers capture --manifest "$ENTRY" --workload "$CASE" --allow-cuda --output "$OUT/b4"
python -m tools.compare_weight_transfers grade --plan "$OUT/b4/frozen-plan.json" --panel "$OUT/b4/panel.json" --output "$OUT/b4-graded.json"
```

采集器在首个请求前独立保存由服务实际执行器提供的冻结计划，和 manifest 规范化计划摘要、分片布局、实际驻留集合核对；随后在同一服务上先逐条、再合批推理。使用真实模型步输入与 HTTP 服务共用的请求队列和最终 token 序列核对每个前缀。没有一个完整物理工作项包含所有请求时，必须失败，不把多个串行调用当成合批。方案内各矩阵的消费者要覆盖该工作项全部请求；允许既有的逐请求 GEMM，不能从共享权重结论推出一次宽矩阵乘。

FULL_PINNED 按各实际复制分片的字节数核算，PINNED_STAGING 单次复制按包括填充的整个计划单元核算。CUDA 完成证据来自实际记录、等待和最后同步；相邻复用同一槽须观察到对前一消费者完成事件的等待。CPU 守卫用真实 CPU 张量复制/矩阵计算和模拟流、事件验证解析及负例；不查询或使用 GPU。遗留的同形 JSON 只有请求/汇总计数、没有冻结计划或真实事件序号的，不能补签。离线一致性检查信任受控采集器与保存的文件，不构成真实性公证或对可改写全部文件的攻击者的防护。
