# T08 R7 本地入口与数值重审

适用对象是候选 wheel 的隔离安装。请在安装目录与源码之外运行。保持原受保护准入。CUDA 环境只暴露获准的单卡，CPU 参考用独立屏蔽环境。真实工作负载另按设备与授权检查。

## 普通请求

```bash
cascade run --checkpoint "$MODEL" --prompt "请用一句话解释什么是人工智能。"
cascade run --checkpoint "$TINY" --device cpu --prompt "Hello 世界"
```

普通主机默认写工作目录下的 results/run_report.json。容器已有 /results 挂载或环境显式指定时以入口解析为准。Dense 默认仅返回 top-k 和用户生成结果。默认固定长度 8，greedy 并列取较小 ID。需要遇 EOS 结束时显式使用 --stop-on-eos，由 generation_config.json 读取。纯文本不会自动套用用户聊天模板。模板请由原 tokenizer 按目标模式渲染一次并核输入 ID。CPU Llama 走 HF，CPU Qwen3 仅 tiny（128 MiB），走 Cascade CPU BF16 gather SDPA，由报告标明。CPU 的适用范围和正式 CUDA 准入互不替代。

默认 CUDA 采用 generic_cuda 管理分页 KV，搭配 gather_sdpa_prefill。单请求、稠密、请求独占、精确、全 GPU 的 BF16 组合预留整个上下文的工作区，预填和解码按阶段调用已有的逐请求 SDPA。路由以 budgeted_dense_decode 记实际解码算子，不能算作 generic 分页解码内核命中。预算不足或形状不符即拒绝。其他策略保留原分派。未获准的 reference 路径维持拒绝。权重和 KV 的 dtype、搬运、设备与内存预算可从标准错误及结果文件核对。仅当默认 full_pinned 的权重区与输入嵌入暂存合计已超过本进程 RLIMIT_MEMLOCK 时，普通 Dense CLI 在加载前选择 pinned_staging，缺省词表块上限为 4 MiB，按新计划重新预检。显式 CLI 和配置值不被改写，仍超限须拒绝。不使用忽略锁页上限的选项。只存 embedding 的绑权文件和同时保存两个内容相同的张量有同一个逻辑所有者。双份存储保留两段原件并逐段核字节。仅有 head 缺 embedding、形状不符或内容冲突拒绝。

## 回环服务

```bash
cascade serve --checkpoint "$MODEL" --mode single --device cuda --host 127.0.0.1 --port 18892 \
  --kv-attention-backend generic_cuda --kv-prefill-backend gather_sdpa_prefill \
  --page-size 16 --page-count 32 --prefill-chunk-tokens 192 --max-active 1 --max-batch-size 1 \
  --max-queued 8 --vocab-chunk-mib 4 --pinned-budget-mib 64 --host-budget-mib 2048 --safety-margin-mib 2048
```

以上是 Qwen3 单活动请求的显式通用诊断配置。先加 --plan-only 做结构与预算核对，再按现场预算启动。不同设备、上下文或权重必须重新规划。保留专用 Native Flash 路径的全部形状和绑权限制。排队不代表同时计算。接口使用 /v1/generate 和 text/event-stream，按 token 事件和尾部 done 核对。通过 Ctrl+C 正常退出，核 service_shutdown 的请求、页、pin 与两类 pending fence 均归零。执行清单 CPU 服务、旧版直连 PP、研究服务和本入口分别记录，支持的协议依各入口能力为准。单个请求 ID 必须按公开协议递增，同一 ID 复用应当拒绝。使用新 ID 检验取消后的所有权和缓存释放。

## 分块与运行记录

通用服务按调度元数据区分提示和生成。末片只有一个 token 时仍是 Prefill。请求可容纳的总长度由页池与上下文共同约束，max_prefill_chunk_tokens 是单次工作上限，visible_cap 保留旧字段。对共享预约的逐请求 SDPA，设总上下文上限 C，单块上限 Q，续算需要的最大查询数为 min(Q, max(1, C−1))。沿用 decode_workspace_bytes 报告共享预约。C 为 1 时不能再追加第二个 token。

历史长为 K−q 的连续末块，第 i 个查询只看绝对位置至 K−q+i 的键。连续的提示续块优先调用现有 ATen varlen Flash 算子。累计行界限只包含实际的 [0,q] 与 [0,K]。max_q 和 max_k 采用当前可见的因果前缀上界 K，FP32 的 LSE 按 [1,H,K] 预留，只用 q 个真实查询。没有补齐、重算或写回历史行。即使末片只有一行也保留提示的因果归约。解码单行仍走原来全可见的 SDPA。预检不支持的几何或软件环境记录 suffix_reason，保留多行 causal_lower_right(q,K) 或单行全可见的原实现。已选择的 ABI 不符或发射失败不得换路。先核请求独占、页号、位置、形状、精度和预算。逐层返回 budgeted_dense_suffix 或 budgeted_dense_decode 及实际选定的 Gather、native_op 与偏置。长块的配置回退原因单列。底层内核由 PyTorch 选择，只有实际算子记录可证明命中。此逻辑不更改 T08 的九个研究控制项，专用服务准入保持原条件。

在通用单请求服务中，如果分块上限小于容量，额外预算 WORKSPACE_PER_STREAM。设备、库和精度符合已登记 cuBLASLt 契约时，按该请求实际完整提示长度查询七个主干投影的候选算法，在当次实际行数、实际指针和布局上重新检查。每次只向调用流提交当前行，既不填充历史，也不重复计算。整段预填、解码和词表头沿用各自路径。启动报告中的 prompt_fragment_projection 表明可用策略，退出时的 prompt_fragment_calls 才记录实际调用。设备、库或精度不匹配时提前报告 projection_reason 并保留普通 Linear。执行中算法或状态检查失败时停止该请求，不以重试掩盖失败。该契约不保证任意 GPU、形状、提示分割与 HF 逐位相同。

tools.compare_reference 的顶层 reference_compare 准入仍限已登记的模型族。Qwen3 固定轨迹对照仅独立调用其 streaming_outputs，再由另一个进程比对 HF 原件。不能将其解释为新增顶层模型支持。

## 验收规则

T08 的普通输出是登记的 ordinary 角色。用户 CLI 及 HTTP 的结论只能来自各自实跑。L1 验权重、代际、顺序、KV、停发、释放与无损链；承诺相同计算的 serial 重复与同切点对照要求 exact。L2 绑定参考、角色与阶段，普通单尾另对 Ho，原 T08 对 Hf。统一版本见 tools/t08_policy.py。Top1 按命中数至少 99%，稳定 Top5 按交集至少 98%，平均 KL(参考‖候选) 至多 0.001 nats，未经平移的最低 cosine 至少 0.995。另以 FP64 逐元素核 |差| ≤ 0.05 + 0.05 × |参考|，要求零越界。原 practical、strict 与原精度误差列保留。自由轨迹首分叉行计入同前缀，之后单列。普通自由另须满足服务资格。缺阶段、损坏、旧版本、错误策略或资质不足不签收。L3 的任务得分与标签 NLL 独立。L4 记录额外逐位一致性和并列边界。旧证据沿用原版本，不能直接赋予新政策签章。

仅从头到尾通过重验、且与外部可信摘要一致的完整场次边界续作。在途服务、KV 和 SSE 不恢复。对应操作参阅 T08_R7_REHEARSAL.zh-CN.md 与 T08_R75_QUALITY.zh-CN.md。
