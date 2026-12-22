# D3：超显存权重、真实并发与配对性能

这是一套验收工具，不是性能成绩。CPU 测试、源码存在、配置上限、磁盘 checkpoint 大小、降低软件显存预算都不证明单卡运行了超过物理显存的模型。未运行的 GPU 项记 NOT_RUN。

## 输入、运行、复验

使用同一份 cascade.entry.v1 manifest 和已冻结 token IDs。一个工作负载就是一组同时到达的请求；不另填 Batch 宽度或序列长度。示例（真实试验应由验收矩阵生成）：

    {"schema":"cascade.d3.workload.v1","requests":[{"id":"short-0","input_ids":[2,4,7],"max_new_tokens":8}]}

CPU 不传 --allow-cuda。以下上卡命令仅在实际获得单卡和正确性证据后执行；每次输出必须是全新目录，不覆盖证据：

    python -m tools.d3_benchmark suite --manifest model.json --workload workload.json --allow-cuda --warmups 2 --repeats 3 --output results/run-001
    python -m tools.d3_benchmark score results/run-001/{diagnostic,timing}-*.json --output results/recomputed.json
    python -m tools.d3_benchmark suite --manifest model.json --workload workload.json --allow-cuda --historical results/older-assessment.json --output results/run-002
    python -m tools.d3_external --manifest model.json --workload workload.json --mode cuda --gpu-mib 18000 --host-mib 96000 --output results/hf-accelerate.json

用外部对照重新评分：

    python -m tools.d3_benchmark score results/run-001/{diagnostic,timing}-*.json --external results/hf-accelerate.json --output results/with-hf.json

末条 GPU/主存预算为示例，必须按实际机器和 Cascade 资源配置冻结，不能用这个例子代替对齐检查。HF/Accelerate 使用同一 checkpoint 的 BF16、本地权重、无远端模型代码、无 EOS 提前停止、greedy，device_map=auto 并保留实际 placement。它按逐请求模型准入执行，但真实 HTTP 同时到达。记录原始逐 token 时钟与 token ID。若模型不被安装的 Transformers 支持、映射至全 CPU、OOM、输出或资源条件不匹配，应保留失败/不可比；不宣称速度倍数。不自动安装依赖。CPU 对照可用 --mode cpu，不调用 CUDA。

工作负载矩阵覆盖 128/2048→64、N=1、奇数 N、最大已授权 N。超合法范围时用明确标记的合法长度，不外推。若只有 B1 支持超显存权重，分别测真实超显存 B1 与另一真实 Dense 模型动态批。CLI 不授权任何新配置。

## 如何解释回执

- 每一对的两臂使用相同输入、并发、manifest、实际加载张量哈希、设备、服务资源配置和生成策略。基线只在 HTTP 入口加互斥锁，使模型逐请求运行；所有客户端仍同时到达，排队进入 TTFT。候选走正常调度，不人为凑齐宽度。每臂每轮一个新进程和服务，两轮预热后计时，正式轮次交替臂顺序。原始数据/失败日志保留，不能丢掉慢轮。首轮诊断另外运行，不计入吞吐。
- 端到端吞吐 = 全部完成的输出 token 数 / 客户端首请求开始到最后一个 SSE 响应结束。TTFT 为 HTTP 发起至首 token 到达；TPOT 为首末 token 到达间隔/(输出数−1)，单 token 无 TPOT。排队为服务 HTTP 入口至调度器第一次执行该请求。P95 采用 nearest rank；少于 100 个有效完成请求时不发布 P95。
- Tensor 哈希来自实际已加载、交给执行器的连续主存权重视图（包含 dtype/形状/名称），共享 backing store 的同一范围只算一次，排除 arena padding。未支持的存储给出未知，非一致重叠明确拒绝。物理卡容量来自与 CUDA UUID 匹配的整卡 NVML 字节数，另存 nvidia-smi 的 MiB 读数，和软件预算、PyTorch allocator 不混用。
- 记录启动后进程历史 RSS、主机 RSS 25ms 采样峰值、CUDA allocator allocated/reserved 精确峰值、整卡显存 100ms 采样峰值。整卡指标可包含其他进程，采样不是瞬时精确峰值。不要据 PyTorch 峰值声称整卡峰值。
- 软件 H2D 是已结束的流式 transformer 权重命令 + 观察到的 embedding/lm_head 拷贝。KV/控制面、独立 MoE/其他框架传输不在该值中，不能称 PCIe 带宽；缺账本为 null，不按零计算。
- 诊断保留实际 scheduler 请求、各步相位、ATen 矩阵乘法输入形状以及返回的 Attention 物理宽度/叶算子/完成回执。请求同时在途、scheduler 选中宽度、单算子物理宽度、GEMM 的 M 不是同一指标。计时不启用 ATen 逐算子记录。
- 相同输入所有轮/两臂输出必须相等；这不是相对独立 HF 的 logits 验收。D3 还须绑定同候选的独立数值验收、已支持模型矩阵、至少一个物理超显存工况与外部对照，不存在工具跑完自动宣布项目验收通过。
- “合批提速”只在真卡、真实 decode 多路、全部成对轮次均提升，且提升中位数≥10%、无请求失败/回退/资源证据缺口时成立。已有同身份同场景历史基线，吞吐回退>5%、TTFT 或 TPOT 增加>10%须定位复验；没有基线只记首次测量。检验实数时保留原始精度，不四舍五入过线。

