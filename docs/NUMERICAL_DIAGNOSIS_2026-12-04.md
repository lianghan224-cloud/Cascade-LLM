> Historical record. Current source and qualification status: [STATUS.md](STATUS.md). Archived raw evidence: [index](HISTORY_ARCHIVE_INDEX.md).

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

## 续查：本地 HEAD `5bf4652` 之后的独立重放

本轮从实际 HEAD `5bf4652` 和已有用户文件继续，没有回退权重或调整门槛。
Torch `2.4.1+cu121`、Transformers `4.45.2`、CUDA `12.1`，RTX 3090。
实测 `torch.backends.cuda.matmul.allow_tf32=False`，cuDNN TF32 开启，
FP16/BF16 reduced-precision reduction 开启，Flash、memory-efficient、math
SDPA 均开启；HF Llama 实际用 `LlamaSdpaAttention`，模型权重和激活为 BF16。
对保存的第 0 层 prefill/decode Q/K/V 做 `torch.profiler` 算子检查，
两步实际调用均为 `aten::_scaled_dot_product_flash_attention`。
原始 shard 哈希仍以 `weight-sha256.txt` 为准。原始严格报告保持原文件不覆盖。

### OLMoE：第 0 层聚合已修，第二步尚未通过

`tools/compare_olmoe_stages.py --capture-layer0` 保存了深拷贝的 expert ID、
token ID、routing slot、routing weight、原专家输出、加权输出和 aggregate。
`tools/replay_olmoe_combine.py` 用同一份输入重放三种方法：原一次性
`index_add_`、按本机 HF 源码的升序专家遍历且每专家 BF16 乘法/BF16
`index_add_`、FP32 加权累加再回 BF16。原方法与 HF 有 1189/2048 个
不等元素，最大绝对差 `0.00048828125`；HF 有序方法 0 个，FP32 方法
933 个。由此确认顺序和每专家舍入位置是第 0 层聚合的独立根因。

`78a2c3f` 仅给 OLMoE 采用有序聚合；`b5568d5` 复用专家执行时已有
assignment 索引，保持只计算选中专家。CUDA BF16 small/general、多个
token、重复 token 索引和重复执行的聚焦回归通过。修后单 token 的
16 层输入、router logits 与 aggregate 均与独立 HF 逐元素相等。
首步完整词表最大绝对差 `0.03125`，0 个元素超过 `0.05`；Top-k 集合
相同，同 ID 的 Top-k logit 差 0，但并列值排序不同。原 Top-k 严格状态
仍记 FAIL。

第二步原输入 `[13]` 下，生产 KV provider 的完整词表最大绝对差
`0.21875`，9034 个元素超过绝对 `0.05`；Top-k 集合不同，同 ID 最大
差 `0.0625`。最早非零分歧在 `decode_0/layer_0/input`，最大
`0.0078125`，发生在 MoE 前。诊断性页内 SDPA 将第二步 Top-k 的集合、
顺序和同 ID 值均对齐，但完整词表仍有 1 个元素超 `0.05`，最大
`0.0625`。这只用于定位 attention/KV，不能改写原生产结果。
最终复验 `olmoe-two-step-after-ordered-final.json` 与前次逐点相同：
第 2 层 decode 首次改变专家集合（HF slot 7 为 expert 60，候选为 37），
第 3 层 MoE 输入首次超逐元素门槛（89 个元素，最大 `0.10546875`）。
`decode_0/layer_0/input` 是第 0 层 MoE 的输入，故其更早的非零差异
已经发生在该层 attention/residual 之前，不是聚合重新出错。

相同 final-norm 输入重放 resident 和 streamed LM Head，98 个词表块
边界逐元素相等；HF 同输入的 `F.linear` 也逐元素相等。HF 原始 logits
为 BF16，流式路径最终保存为 FP32，但其分块矩阵结果先为 BF16，
复制到 FP32 不代表原矩阵在 FP32 计算。末端块边界不是已见差异来源。

### Llama：页内算术差异已隔离，整模型仍失败

`tools/replay_llama_layer0_attention.py` 从本地权重和固定 IDs 只加载
embedding 行与第 0 层 Q/K/V、norm，走真实分页 append/attend。
prefill `[128000,9906]`、decode `[11]` 的 K/V 写入前和页读出后
逐元素相等，RoPE 前后、cos/sin、position、shape/stride/dtype、GQA=4、
mask 和长度均保存于 safetensors/JSON。原 provider 对相同旋转后
Q/K/V 的 HF SDPA 输出，prefill/decode 各最大差 `0.000244140625`；
显式 FP32 QK/softmax/PV 与 HF 也各差 `0.000244140625`。页内直接
SDPA 两步与 HF 逐元素相等，说明这份最小输入中的差异是归约/舍入，
不是 K/V 写错、GQA 索引或因果边界。

实验性 `page_local_sdpa` 只扩展一个页的 GQA KV，跨页回退原有两遍
分页 FP32，不拼接完整历史 KV；CUDA 聚焦测试覆盖页边界和 B=4 ragged。
该模式在 Llama 完整模型的原两步下仍 FAIL：原生产配置 8 个失败点，
页内模式 12 个；prefill/decode logits 最大差分别为 `0.1171875`、
`0.125`。因此未把该模式设为默认或宣布数值修复。第 0 层 HF attention
输出回灌后，第 0 层 attention/MLP/hidden 全部逐元素相等，但第 1 层
attention 再现首个差异（prefill/decode 最大 `0.000244140625`），
最终 logits 仍失败。回灌报告独立保存，不能用于生产验收。
进一步把 HF attention 输出在每一层边界回灌后，32 层 attention、MLP、
hidden 均逐元素相等；prefill/decode logits 最大差分别降到 `0.03125`、
`0.001953125`，均无元素超原逐元素阈值。这个结果将当前整模型分歧
定位到 attention 边界及其计算语义，不支持修改第 31 层 down_proj。
第一版全层回灌报告由于额外参考捕获键未在候选侧捕获，另有 62 个
“missing output”诊断项；它们不是数值失败。补齐后独立复验
`llama8b-reference-all-attention-reinject-v2.json` 为 282/282 比较点通过，
且明确标为回灌诊断，不能替代生产验收。

全层回灌的同一 final-norm 输入还用于 LM Head 重放：resident 与
streamed 逐元素相等，500 个词表块边界最大差 0；本机 HF `F.linear`
与 HF 原 logits 逐元素相等。resident/streamed 与 HF 同输入的最大
差在 prefill/decode 为 `0.03125`/`0.001953125`，均无元素超原门槛。
因此末端存在本机两种 GEMM 实现的 BF16 舍入差异，但不是现有 8 个
生产失败点的独立根因。HF Llama 原 logits 为 FP32，resident 矩阵
结果为 BF16；流式复制到 FP32 仅改变存储 dtype，不提升矩阵计算精度。

OLMoE 有序聚合的正常路径增加按选中专家的 BF16 `index_add_` 与行排序，
复用已产生的 assignment ID，不增加固定的大型 GPU/Pinned 缓冲，
不增加新的 host 同步点；原 selected-ID host bridge 仍照旧同步。
不改 KV 页池和 H2D 权重调度。页内 SDPA 为显式实验 provider，
额外工作区有一页 GQA 扩展与 SDPA guard；当前默认生产路径不使用它。
本轮没有正式性能计时，也没有用诊断采集/回灌路径进行性能对比。
