# 16–21：传输、混合状态与流水线的验收边界

**结论：未完成；前景：未证明有前景。** 本轮只证明 CPU、模拟设备及真实 CPU Gloo 的明示范围，不签发生产、GPU 或性能资格。基线 7d9b01de，不更改默认后端、算子数学或冻结容差。

|项|实际路径与证据|不能据此证明|
|---|---|---|
|16|BF16、INT8、Mixed 的现有 PipelineRuntimeCore 与 Qwen4 的固定传输槽复用 TransferSlotOwner，绑定分配对象/指针、代际和实际 ready/free fence；不重复投递事件。旧 Store 负责页锁源/暂存，异步读取继续等上次拷贝。BF16/INT8 关闭时两流未排空保留源和目的。OLMoE 的变长专家缓存仍由专属 residency/pin/arena 负责；相同专家 key 不等于同一票据。激活/取消先查现持对象，激活再核对 unit、entry、ready fence、实际目的地址。非法指针和部分失败不触发提前复用。三请求 CPU 实际复制 48 B/2 次，对照逐个 144 B；Qwen4 按请求专家并集记账。|软件发出的载荷不是实测 PCIe 字节。GPU 复制和消费者时序 NOT_RUN。|
|17|StateSpec 标出 bytes/pages/tokens/slots，BudgetGroup 只求和字节。Qwen4 两处页计数显式声明；活绑定不能被替换 groups。验证精确容量、少一页、少一字节、失败不改账、请求释放归零。原 D1 的预估/保留/live/峰值/物理测量各自独立。|预算不是显存测量；真卡 8h/1000 请求未验。|
|18|通用资格门禁改为按已登记的精确工厂和状态 ABI（版本、有序种类、单位）核实 binding、executor、runtime。伪工厂、同名类、错顺序/版本拒绝。QSA、DeltaNet、MoE 路由/合并数学保留。双请求不同长度加入/取消、group 部分失败、逐行 B1 对照及联合专家搬运均有定向 CPU 测试。|仍是研究入口；真实 35B 的独立 HF 原始路由、权重、logits 以主控最终整合 SHA 的单独回执为准，不能跨设备引用。|
|19|TieredDenseRaggedPlan 绑定真实冷热层、reader/writer 与策略；原 singleton 保护保留。热点小于总工作集，双 owner 从17/20加到33/34，取消冷 owner，同 ID 新代际实际复用旧页。旧状态读在 pin 前被拒；新旧请求 Decode 逐行比独立全 KV FP64，pin/page=0。另有 GQA/MHA 冷热跨页、延迟 fence 及隔离故障回归。|独立 tiny BF16：新旧33行逐元素一致；对 HF，元素门限和 greedy 无错，但 torch 有序 Top10 失败4行、稳定排序失败6行；最大绝对误差0.0009765625。严格门限 FAIL。|
|20|Quest、RGKV 各自278个算子行，分别检验索引、选页、同策略 FP64 参考。取消17后各有1 owner、剩余4页、0 pin；5个旧句柄释放、物理页新代际复用。真实模拟冷热层：Quest换入/出41/45，RGKV 30/35，2048 B/页；结束均 pin/page=0。真实 tiny Llama＋独立完整 HF：显式 Prefill/Decode 共96行，greedy 各92/96、82/96；各策略的公共服务实际拒绝，未自动回退。|两策略独立的 Decode 有序 Top10 均0/64（torch 和稳定同分排序均失败）。算子通过不能使任何一个成为生产路径。|
|21|N-rank 显式传阶段、目标rank/层段、owner、准入代际、起点与长度。每级核实实际位置/激活，并用本地 WorkItemMeta 的权威位置执行。双rank旧协议仅作显式兼容。Llama/Qwen3 两/三rank真实 CPU Gloo，18组多请求/单例、早退释放、错序、错边界、阶段故障、超时、重启。多请求4组共24/24末行与同runtime单rank全词表及排序位等；HF 元素+greedy 24/24，HF严格Top10 仅19/24。各rank保存 frame、owner、顺序及排空。后续独立补丁2c328bfa按准入代际约束延迟释放/回滚。|不由 CPU Gloo 推出多 GPU NCCL 资格。|

## 复现和反例

依次整合 a09ce7ec、a9ac1640、28af0b4c、b2084077、181ce712、ce06d007、b87d2da8。PP 必须配合本轮 e32fe9ab 的严格位置接口和调度端的显式阶段。不可随意摘取中间提交作为通过版本。

- 传输：test_hc_transfer_ownership、test_hc_expert_ticket、test_accept_shared_transfer、test_runtime_order、test_runtime_failure、test_moe_residency_cache、test_qwen4_transfer_ledger。
- 状态/预算：test_hc_hybrid_budget、test_dense_resource_accounting、test_kv_resource_audit、test_model_arch_hybrid、test_qwen4_group_service、test_qwen4_group_publication_independent。
- 分层和稀疏 KV：test_hc_tier_generation、test_tiered_group_independent、test_tiered_dense_ragged_research、test_ragged_prefill_schedule、test_sparse_tier_requests、test_sparse_tier_hf。
- PP：test_hc_pp_descriptor、test_pipeline_n_failure、tools/qualify_dense_pp_cpu.py。CPU 逐项测试用 tools/run_cpu_file.py、CUDA_VISIBLE_DEVICES=-1；新证据目录的父目录必须存在。每个 result.json 列出实际方法、哈希、guard 和执行数。
- 完整原始稀疏证据用 python -m tools.qualify_sparse_tier_cpu --out NEW_DIR。python -m tests.test_ragged_prefill_schedule --hf-report NEW_FILE 真实返回1表示严格 HF 未过。
- 旧版专家伪造票据负例确实2/2失败，修复后2/2过。既有 copy 故障注入原先替换整块目的缓冲，现在被指针校验提前拒；改为在同一真实缓冲的 copy_ 注入失败，原断言不变。保留一次父目录缺失（测试未开始）与一次误把真实 localhost 方法送入禁网 runner（正确拒绝）；拆分补测不覆盖原日志。

16 的非预取例外也走同一所有权：MixedDtypeRuntime._run_without_prefetch 沿用原串行 prepare/copy/consume，slot 0 的 ready/free 跨相邻步传递；不新增 CUDA event。两步 CPU 回归核对第1/2代、前一真实消费者 fence、输出序列和错指针在再次 copy 前被拒。开启预取的路径不变。
