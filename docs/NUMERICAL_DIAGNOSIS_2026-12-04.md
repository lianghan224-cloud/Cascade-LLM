# 数值门槛续查：2026-12-04

本报告接续 [实机交接](VALIDATION_HANDOFF_2026-12-04.md)。原始诊断文件在忽略目录
`reports/validation-2026-12-04/`。未运行正式性能或质量评测；原阈值未降低。

## 固定输入与比较器

- Llama：输入 `[128000, 9906]`，decode token `11`，独立 HF 单卡 BF16 参考，
  Cascade `pinned_staging`、2 slots、`generic_cuda` KV，`atol=rtol=0.05`，
  完整原始 logits。原始 198 点中的 8 点在重复运行中同样失败；greedy token 相同。
- OLMoE：输入 `[12092]`，后续 token `13`，本地 BF16，独立 HF 单卡参考。
  原始两步 Top-10 使用相同 token ID 和 `atol=0.05`，仍失败。
- 两个 checkpoint 的全部 safetensors shard SHA-256 在
  `reports/validation-2026-12-04/weight-sha256.txt`。Llama 来源标记 `master`
  仍非不可变上游 revision，本地 shard 哈希固定了本次输入权重。
  Llama `config.json` SHA-256 为
  `29e4c210b0d6ac178b16b2a255a568bdb23b581e50ca1ef6a6d071dd85704e6e`；
  OLMoE 为
  `3643aa880d2f1c9b418156269ae791c73e5612d6b6b6fde0724d927cf89b6335`。
- 比较器先检查相同 token ID 与 decode 前缀，再检查形状、原 dtype、NaN/Inf，
  最后将相同坐标的 BF16 值转 FP32 计算逐元素 `atol + rtol*abs(reference)`。
  Top-k 采样值先按 token ID 对齐，不把不同 ID 的相同排名当作同一 logit。
  诊断追踪文件同时保存首个超阈坐标与失败元素数。

## Llama 八个原失败点

`llama8b-reference-repeat.json` 在原配置下再次得到以下 8 点。各张量均为 BF16，
形状一致且有限。表内是超阈元素数；新增的操作级追踪不计入原 198 点。

| 阶段 | 原失败点 | 超阈元素 | 最大绝对差 |
| --- | --- | ---: | ---: |
| prefill | `mlp/31` | 2 | 0.141357421875 |
| prefill | `hidden/31` | 2 | 0.1640625 |
| prefill | `final_norm` | 19 | 0.3046875 |
| prefill | `logits` | 313 | 0.125 |
| decode_0 | `mlp/31` | 1 | 0.25 |
| decode_0 | `hidden/31` | 2 | 0.125 |
| decode_0 | `final_norm` | 9 | 0.25 |
| decode_0 | `logits` | 212 | 0.125 |

最早的**非零**差异在第 0 层 attention：embedding、input norm、Q/K/V
投影完全一致，`o_proj` 输入 prefill/decode 各差 0.000244140625，
`o_proj` 输出各差 0.0001220703125/0.000244140625。最早的**超阈**
差异是第 31 层 MLP 的 `down_proj` 输入，即 `silu(gate_proj) * up_proj`
的乘积；prefill 超阈 1 个元素，decode 超阈 5 个。第 31 层归一化、
gate/up 投影本身均未超阈。运行时 `down_proj` 权重与源 shard 逐元素相等，
相同输入和源权重重算的输出差为 0。这排除了该投影的权重布局、矩阵实现和
当次缓冲复用错误；未排除其他层的同类问题。`reference_paged_exact` 仍有
7 个原比较点失败，不能通过改用它宣布通过。第 0 层 attention
差异仍需进一步归因于具体 KV/attention 计算路径。诊断性
`legacy_gather_sdpa_reference` 也未通过原阈值：第 0 层 `o_proj` 输入
prefill/decode 最大差分别为 0.0001220703125/0.00048828125，末层
与 logits 仍失败。因此目前不能把问题归咎于单个 paged provider。
同输入把 `pinned_staging` 从 2 slots 改成 1 slot，失败点集合与所有
相同比较点的最大绝对差完全一致；该用例没有显示异步槽复用敏感性。

## OLMoE 路由与聚合

`olmoe-stage-comparison.json` 用真实权重和输入 token `12092` 对照 16 层。
router logits、路由权重、所有已选单专家输出与加权聚合均在逐元素
`atol=rtol=0.05` 内。第 0 层输入及 router logits 完全一致；第 1 层
输入开始有非零差异。第 2 层专家 ID 排名 40/45 对调，第 15 层 16/23
对调，两个层的专家 ID **集合相同**，没有发现选错专家集合。第 15 层
输入有 12 个超阈元素，最大差 0.4375；router logits 最大差 0.07421875，
在逐元素相对容差内。原 Top-10 的最大差仍为 0.125/0.0625，第一步排序
不同；按原 Top-k 绝对阈值仍 FAIL。当前更像上游算术误差累积导致近邻
专家排名和最终 logits 波动，尚未证明全部流式路径数值正确。逐层工具只跑
单 token，诊断回调不参与性能计时。

## 数据、通信与门槛

已扫描本地 `GSM8K` 目录及数据根目录：本机只有 `gsm8k.py`、README、
`dataset_infos.json`，没有任何样本数据文件。读取器现支持本地 JSONL
及 `main/data` 目录的单 shard Parquet，并有 Parquet fixture；本机 GSM8K
评分仍因实际数据缺失阻塞，不再仅凭缺 `test.jsonl` 判断。

tiny NCCL 的 2/3/4/8 rank 两步通信与正常关闭独立检查已通过，
原始逐 rank JSON 在 `reports/validation-2026-12-04/nccl-tiny-{2,3,4,8}/`。
2 卡首发送方延迟 45 秒的故障注入使 rank 1 在 NCCL communicator
建立时得到 `Socket Timeout`；launcher 退出码 1，两个 rank 的报告均为
`closed=true`。rank 0 的局部报告仍为 `passed`，故必须以 launcher
退出码和所有 rank 报告共同判定故障。此结果只签通信，不签真实模型 PP 数值。
真实模型 PP、质量、性能仍受单卡数值门槛阻塞。
