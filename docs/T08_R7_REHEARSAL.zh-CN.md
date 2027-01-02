# T08 R7 无卡复核、T09、T10 和 T11 操作手册

适用 Dense BF16。以下是将来具备授权与原件时的操作顺序。本机只做离线和隔离 CPU tiny。正式 0/30，无赢家。命令中的路径变量由获准实例持有人按独立清单赋值。脚本不提供设备、租期、私钥或虚构的授权示例。

## 1　无卡恢复

本节依赖单独交付的历史复核工具。先按独立清单核验工具和输入，将含 `offline.py` 的目录设为绝对路径 `E`，将恢复后的工作树设为 `S`，将纯 CPU 隔离解释器的绝对路径设为 `CPU`，将新建的空白结果父目录设为 `O`。复核无需真实模型。正式安装另按[部署说明](T08_R77_DEPLOY.zh-CN.md)核验套件和安装记录。

```bash
set -euo pipefail
umask 077
mkdir -p "$O"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=1
python3 -IB "$E/offline.py" --source "$S" --out "$O/shape"
python3 -IB "$E/examples.py" --source "$S" --out "$O/examples"
python3 -IB "$E/parser_checks.py" --source "$S" --out "$O/parser.json"
"$CPU" -IB -m tools.t08_rehearsal archive --suite "$E/materials/suite-sm89" --sha256 3f9c6baf3f9cadf11566a72657621018e07c728e9f787fb0bbbe4152bbb22a94 --out "$O/axes.json"
"$CPU" -IB -m tools.t08_rehearsal layout --config "$E/materials/Qwen3-8B-config.json" --sha256 f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30 --counts 18 18 --resident 0 --pages 48 --page-size 16 --out "$O/qwen-shape.json"
```

`offline.py` 对 T07 输入逐件测量，重建 30 场和两类角色集，再用实际计划函数推导每场调度。它只对 CPU 形状调用工作负载函数，不生成可用许可。场名和 ID 见 `axes.json`，登记计划见 `role-plans.json`。`examples.py` 从实际入口导出纯 workload，不含设备或审批。`parser_checks.py` 仅提取指定源文件中 argparse 的参数声明，检查 13 个入口 44 条命令。不存在模型时，解析成功不代表静态规划、部署检查或 actor 成功。其余预检还需下列资产。

|模型|独立锁修订|分片/物理张量|形状推导的 BF16 载荷 B|本机材料与缺口|
|---|---|---:|---:|---|
|Llama-3.1-8B-Instruct|359efdbb8af05b788a4ad4185215c6b8caa9052c|4/291|16,060,522,496|历史 RoPE 和同摘要头账，配置按既有形状构造。缺原 config、索引、头、tokenizer、模板和完整权重|
|Qwen3-8B|b968826d9c46dd6066d109eabc6255188de91218|5/399|16,381,470,720|本机 config 728 B 与锁逐字节同 SHA-256。缺实物索引、头、tokenizer、模板和权重|
|Llama-3.1-70B-Instruct|81a95863b03ec58284e1913dae2c6e980e5999a9|30/723|141,107,412,992|历史分片头摘要及大小，按原 G3+ 形状构造。缺原 config、索引、头、tokenizer、模板和权重|

三者具体路径名、模型仓库、每件长度与哈希见 `materials/model-pins.json`。Qwen3 36 层，Q/KV 32/8，head_dim 128，Q/K Norm，RoPE θ=1,000,000，上限 40,960，词表 151,936，配置 BOS/EOS 为 151643/151645，未启用滑窗。Llama 两个推导例分别为 32、80 层，Q/KV 为 32/8、64/8，head_dim 128。两者 θ=500,000，Llama3 RoPE 因子 8，高低频因子 4、1，原始长度 8192，配置上限 131072，词表 128256。真实 BOS/EOS、generation_config 结束符集合和 tokenizer 的有效映射以获准版本为准。三份形状均非绑权。另外验证绑权时，末级读末层 Norm 与 Head 别名指向的首级 Embedding 源，同级去重，跨级物化各计一份。

`layout --config` 只推导权属和无对齐填充的载荷。给定分片时先独立核验全文件，然后使用 `layout --checkpoint`。每个分片的 BF16 数据跨度按偏移连续覆盖，绝对文件区间为 header_bytes 加两个相对偏移，左闭右开。每级只需自身层、首级 Embedding、末级 Norm 和 Head。每级 KV 原始字节为 2 个 K/V 面 × 2 B × 页数 × 页大小 × KV 头数 × head_dim × 本级层数。每层一遍矩阵读取量为 2 B × hidden × (2×Q 投影宽度 + 2×KV 投影宽度 + 3×MLP 宽度)。矩阵载荷不含词表、Norm、对齐、双缓冲、激活、通信或库工作区。实际准入以 placement、envelope、组级预检及阶段重验为准。

## 2　L3 质量控制

只在本机授权的独立 CPU 子进程运行。下列命令替换 `CK` 为本地已获准、含有效 chat_template 的 BF16 checkpoint。默认固定公开清单在 `T08_R7_L3.json`，SHA-256 为 `6a51fffe96e0de769fef8df2b87a7cd6aa44d594e1c9d191541cd34bb2eb5dd0`。逐族串行，留意主机可用物理内存，复用既有隔离及外层守护。不要在笔记本加载实际 8B 或 70B。四组已固定常规 HF 与候选的权重、tokenizer、模板、思考关闭、BF16、EOS、输入、顺序、温度、top-k 与随机种子。HF 独立进程使用 SDPA、缓存和末行投影，候选是 CPU 单 Rank 的 packed_live_rows + bucketed_sdpa，启用全词表采集，普通末行。这里不验证无观察器的默认服务、PP 或受保护设备。

```bash
( export CUDA_VISIBLE_DEVICES=-1 NVIDIA_VISIBLE_DEVICES=void
  bash "$E/l3-anchor.sh" "$CPU" "$CK" "$O/one-tiny" )
```

脚本测量本地夹具的规范化清单摘要，供实验复现。对将来获准的独立评估，在外部保留模型清单、预登记、HF 和候选原件摘要。命令中的 `MODEL_HASH`、`REG`、`HF_HASH`、`CAND_HASH` 由独立账本给出。不要根据待验证档案临时重算信任锚。每次读取均重建模板渲染、ID、标签和版本。不同进程只读自己需要的观测。候选自由请求不包含目标文本或教师 ID，固定请求携带共同的指定续写。留出方可传独立 `PANEL` 文件及其原始 `PANEL_HASH`，split 写 holdout，不参与公开样本调参。保密材料由留出方管理。

```bash
(
export CUDA_VISIBLE_DEVICES=-1 NVIDIA_VISIBLE_DEVICES=void
base=(--checkpoint "$CK" --model-sha256 "$MODEL_HASH" --panel "$PANEL" --panel-sha256 "$PANEL_HASH" --root "$O/quality")
"$CPU" -IB -m tools.t08_l3 register "${base[@]}"
# 核准登记后再发三个独立命令
"$CPU" -IB -m tools.t08_l3 hf "${base[@]}" --registration-sha256 "$REG"
"$CPU" -IB -m tools.t08_l3 candidate "${base[@]}" --registration-sha256 "$REG"
"$CPU" -IB -m tools.t08_l3 review "${base[@]}" --registration-sha256 "$REG" --hf-sha256 "$HF_HASH" --candidate-sha256 "$CAND_HASH" --out "$O/quality-v1.json"
)
```

逐条取绝对位置 p 的完整分数预测 p+1 标签。模板 prompt 与右 padding 排除，最后一个 prompt 位置预测首标签，跨页/块照常，真实 EOS 计一次。通用滑窗按最先覆盖去重，重复窗口、缺项、错移及空分母拒绝。逐标签用 FP64 稳定 log-sum-exp。先累计总 NLL，再除有效 token 总数，取 exp 得 PPL。差值为候选减 HF，结果保留每个标签。自由生成逐样本核原始 token、首差、两顺序结果、去除结尾 EOS 的文本、两端去空白后精确匹配、停止/截断、空 EOS、重复二元组。检索、指令与多轮按各题实际判分。独立采样测第一题首词，16 个预登记种子，温度 0.8、top-k 5，保留各词经验频率、已观测词各自 95% Wilson 区间及经验总变差。不能以单次抽样路径不同判退化。未登记可信重复基线、统计把握度和容许退化量，固定 `decision=null`，不授予 L3 资格。tiny 本身没有可推断的语言能力。正式质量须另备可信任务与盲集、足够规模、精度与设备适配的独立 HF、受批准的候选和预先冻结的统计判据。现有 T08 短测没有此资格。

## 3　上机共用前提

下文仅供将来授权后执行。本机没有执行正式命令。R7 WIP 的安装测试包不授予正式资格。要求 Linux x86_64 Python 3.10，获准同机 L40S SM89，锁定的干净源码、依赖、wheel、release.json、模型清单、原始套件、安装证明和可写证据盘。私有根目录 `R` 与正式 kit `K` 隔离。先检查 kit 的脱机审查、release.json 的独立摘要及 source.bundle 的头与树，不能把未提交改动冒充已封存 HEAD。仅在资产已由有权持有人本地备齐时使用 `--offline`。本节命令不含下载。G3/G3+ 使用另一独立根和原协议，授权方式与 T08 不通用。

```bash
set -euo pipefail
umask 077
cd "$K"
python3.10 -IB kit.py prepare --root "$R" --offline --matrix g2 --resources
python3.10 -IB kit.py verify --root "$R" --offline
P="$R/venv/bin/python"
"$P" -IB -m tools.t08_model prepare --checkpoint "$CK" --manifest "$O/manifest.json"
"$P" -IB -m tools.t08_model verify --checkpoint "$CK" --manifest "$O/manifest.json" --sha256 "$MODEL_HASH"
"$P" -IB -m tools.t08_rehearsal layout --checkpoint "$CK" --sha256 "$MODEL_HASH" --counts "${CUTS[@]}" --resident 0 --pages "$PAGES" --page-size "$PAGE_SIZE" --out "$O/stages.json"
```

`CK` 取该套件下真实锁定的模型路径，`CUTS` 为各级层数的 Bash 数组，`PAGES` 与 `PAGE_SIZE` 为本场容量。逐项核模型 config、加载的 tokenizer 文件、模板、generation_config、safetensors 索引、全分片内容、各头与 BF16 张量。绑定模板时不能重复添加 BOS。用 t08_model 生成的规范化摘要和独立文件锁分别复验。禁外来加载器、量化、滑窗、未批准 RoPE、空洞 ID、越界上下文及无资格设备。

T08 的完整 device 拓扑在私有 `TOPO` 文件，字段依次为 devices 数组（每项含实际 uuid 与 pci）、ranks 数组（精确使用顺序）、layer_counts 各级层数、local=false。不能用逻辑编号替代物理绑定。T09 单 rank 一段，T10 两 rank 两段。形状报告 1/2/3/4/8 段中的 3/4/8 段在双卡实例不能作同宽物理 PP。顺序切段使用单个物理 worker 同时承担多个逻辑段，需叠加开销。

每个 T08 campaign 的 `PERMIT` 由外部持有人在批准 plan 后签发。schema 为 cascade.t08.rental.v1，mode 为 pipeline，绑定 node、devices、ranks、plan_sha256、seconds、limits、authorization、保留证明与期限。外部证明不入包。设备顺序、PCI、GPU 名、SM、驱动、显存、进程、空闲样本和实际映射须满足原有门禁。起跑空闲至少 43008 MiB，保留至少原安全线。可用主存和授权容量、cgroup、CPU、memlock、磁盘和逐级显存取实测与策略更紧的限制。先统一核所有模型、最后场和角色，再每个 actor 动态检查。预算私有资源同时存在的求和，跨段绑权读两份，实证同一物理页和跨度才去重。仅已证互斥阶段取最大值。预取 0/2 均保留槽位、实际常驻、流式矩阵、词表、KV、激活、通信和显式/库工作区。不可用额定显存抵扣占用。T08 8B 基线容量至少 48 GiB、有效空闲至少 36 GiB、memlock 至少 2 GiB、证据盘超过 64 GiB。大型基线容量至少 192 GiB、memlock 至少 8 GiB、盘超过 76 GiB。实际还须满足 placement/envelope、HF、重审与导出及所有准入实算。offload 协议有效空闲必须超过 200 GiB。时间以批准项 `SECONDS_LIMIT` 为准且大于 600 秒。每个截止时间须扣除至少 600 秒清退期。不能把 5400 秒例值当作完成整套的保证。

## 4　T09 单卡与 T10 双卡

预检时先独立复核完整冷启动计划。下面只生成静态方案，A 是原串行基准。`--mode dual-pp` 用于双卡形状复核。真实目标 `16 16` 和 `18 18` 覆盖两族全部层，非均匀切点须按实际层数重算。每个真实设备序列与切点独立登记。

```bash
"$P" -IB -m tools.t08_plan matrix --root "$R" --out "$O/single-matrix" --mode single --arm A --depth 0
"$P" -IB -m tools.t08_plan matrix --root "$R" --out "$O/dual-matrix" --mode dual-pp --arm A --depth 0
"$P" -IB -m tools.t08_plan plan --root "$R" --kit "$K" --out "$O/qwen-cut" --mode dual-pp --arm A --depth 0 --layers 18 18 --model qwen --scene p128 --role free-ordinary
```

原 15 场顺序为 dynamic、mixed1025、late、wide7、reorder7、wide5、p128、whole、long2048、long1024、long512、primary、holdout、fresh、blind。每族 56 个逻辑请求，6 角色 teacher、teacher-ordinary、serial、serial2、free、free-ordinary。两族合计 30 场、112 请求、180 候选角色。一个 PP 对照含 single、cut、pp 三次测量，层数和 Rank 不扩大分母。独立 HF 与普通输出对照独立保留。受保护 HF、single、cut、PP、service 分别核 plan、工作摘要、授权、session、PID、Rank、时钟、真实输出和清退。跨级激活和 ACK 必须逐邻边核对，取消不能再出词，所有者撤销后才可复用页槽。与相同数学切点的 single 精确对照，顺序切段与 PP 不能取代单卡或反向代签。

短名单不含正式 15 场。先走 p128 的 teacher-ordinary、free-ordinary，再独立走 concurrent-v1 的 free-ordinary。p128 三个请求长度 127/128/129，固定轨迹 3 行预填 + 9 行解码。长工作独立登记。预取 0、2 各以零 Transformer 常驻完成一组。每个深度按 A 逐请求、B 仅 Linear、C 仅 Attention、D 联合顺序，D 依赖 A/B/C。六个单融合 qkv、gate_up、residual_rms、silu_mul、rope_kv、final_head 仅在相同深度 D 上可登记。复合融合必须另登记并实测。不得相加收益。不得让缺少对照、重复、资格不足的票进入选型。只有两个模型全部配对均更快才构成稳定优势，未支配候选按变更成本、峰值、臂名、融合、深度依原规则决胜。全失败无赢家。

每个阶段、模型、轴和深度单独指定新目录 `O`。以下命令的 STAGE 为 T09 或 T10，MODEL 为 llama 或 qwen，ARM 为 A/B/C/D，DEPTH 为 0 或 2。无融合令 `FUSION=()`，单融合示例 `FUSION=(--fusion qkv)`。BASE、PROFILE、CASE 为各自独立路径。不要在现场试跑前预填赢家。registry、catalog 的每个记录只指向真实已批准的对象。

```bash
base=(--stage "$STAGE" --checkpoint "$CK" --model "$MODEL" --topology "$TOPO" --seconds "$SECONDS_LIMIT" --out "$BASE")
"$P" -IB "$E/profile_base.py" "${base[@]}" --shortlist "$ARM" --depth "$DEPTH" "${FUSION[@]}"
"$P" -IB -m tools.t08_profiles --root "$R" --base "$BASE" --out "$PROFILE"
case_args=(--root "$R" --kit "$K" --checkpoint "$CK" --profile "$PROFILE" --out "$CASE")
"$P" -IB -m tools.t08_campaign prepare "${case_args[@]}"
# PIN 由独立复核给出，规范对象含 profile、manifest
"$P" -IB -m tools.t08_campaign plan "${case_args[@]}" --pin "$PIN"
```

登记文件 `REGISTRY` 顶层 models 为 ["llama","qwen"]，trials 中每项含 arm、fusions、depth、runs。runs 以两族为键，每个对象含该项唯一的 out、checkpoint、permit、pin。APPROVAL 为外部批准的规范化登记摘要。先核每个模型每个深度的完整对照及资源，再按先决顺序分别运行。前后不得改同一场的身份与路径。以下真实启动前必须另有执行许可。示例拆成真实单项，保留所有失败与运行日志。

```bash
selection_args=(--registry "$REGISTRY" --approval "$APPROVAL")
job=("${case_args[@]}" --pin "$PIN" --permit "$PERMIT" "${selection_args[@]}")
"$P" -IB -m tools.t08_campaign run "${job[@]}"
"$P" -IB -m tools.t08_campaign review "${job[@]}"
# 仅当完整注册范围已审完，且另获准作正式选择时
"$P" -IB -m tools.t08_select --root "$R" --kit "$K" "${selection_args[@]}" --out "$DECISION"
```

真实落败保留原始 numerical-loss、comparison-loss 或同伴 paired-stop，依赖票缺必需的成功基线就停止并移交独立裁定。不能给失败票编造速率。正式归档另建 BASE、PROFILE、CASE、PIN 和 PERMIT，保持原安装、授权范围、深度、模型和拓扑，按上一步的路径重新赋值数组。T10 的 DECISION 来自 T10 本身的注册和复审。

```bash
"$P" -IB "$E/profile_base.py" --stage "$STAGE" --checkpoint "$CK" --model "$MODEL" --topology "$TOPO" --seconds "$SECONDS_LIMIT" --out "$BASE" --selection "$DECISION" --selection-sha256 "$DECISION_HASH"
"$P" -IB -m tools.t08_profiles --root "$R" --base "$BASE" --out "$PROFILE"
case_args=(--root "$R" --kit "$K" --checkpoint "$CK" --profile "$PROFILE" --out "$CASE")
"$P" -IB -m tools.t08_campaign prepare "${case_args[@]}"
formal=("${case_args[@]}" --pin "$PIN" --selection "$DECISION" "${selection_args[@]}")
"$P" -IB -m tools.t08_campaign plan "${formal[@]}"
job=("${formal[@]}" --permit "$PERMIT")
"$P" -IB -m tools.t08_campaign run "${job[@]}"
"$P" -IB -m tools.t08_campaign review "${job[@]}"
# 双族同身份完整归档，CATALOG 以 llama、qwen 为键，值含 out、checkpoint、permit、pin
"$P" -IB -m tools.t08_suite --root "$R" --kit "$K" --selection "$DECISION" --registry "$REGISTRY" --registry-approval "$APPROVAL" --catalog "$CATALOG" --approval "$CATALOG_HASH" --out "$O/suite.json"
```

## 5　T11 与长输出

G3/G3+ 原协议需要独立受保护的单卡根目录及原许可。保持 128+3、单请求、一次诊断和两次计时、全流式与全局常驻前 16 层对照，stream0、stream2、resident0、resident2。原出词和逐位要求不放宽。HF 160 GiB 主机预算对应严格超过 200 GiB 的有效空闲，memlock 至少 8 GiB。预留完整准备、磁盘、GPU 和清退条件。单 G3 与 G3+按实际获准协议择一，避免重复。G3+ 依赖它自己的 G3，不用历史替身。

```bash
cd "$K"
python3.10 -IB kit.py prepare --root "$GROOT" --offline --large-plus --resources
python3.10 -IB kit.py verify --root "$GROOT" --offline --large
G="$GROOT/venv/bin/python"
"$G" -IB -m tools.l40s_large plan --models "$GROOT/models" --pins "$K/model-pins.json" --out "$O/g3-plan"
"$G" -IB -m tools.t06_large plan --models "$GROOT/models" --pins "$K/model-pins.json" --out "$O/g3plus-plan"
# 下列两种真实命令独立，须对应外部授权，不能连续机械执行
python3.10 -IB kit.py run --root "$GROOT" --matrix g2 --large --permit "$G3_PERMIT" --seconds 5400
python3.10 -IB kit.py run --root "$GROOT" --large-plus --permit "$PLUS_PERMIT" --seconds 10800
python3.10 -IB kit.py export --root "$GROOT"
```

另备 T08 同负载四组。R 和 K 为针对大型模型准备好的独立 T08 根与批准 kit，真实权重 CK 位于 R/models。以下静态命令不会申请授权。40/40，前 16 层全局常驻，一层矩阵载荷为 2×8192×(2×8192+2×1024+3×28672) B，即 1.59375 GiB。两级每遍分别重载 24 层和 40 层，载荷为 38.25 和 63.75 GiB。两个微批均重读时每轮 102→204 GiB，4 个有效交付词时为每词 25.5→51 GiB。额外重叠不能自动抵消重载。这是载荷反例，不代表 PCIe 计数或耗时。

```bash
"$P" -IB -m tools.t08_plan large --root "$CK" --out "$O/load-plan.json" --mode dual-pp --arm D --depth "$DEPTH" --prefix 16 --layers 40 40 --lanes 2
for kind in single-natural pp-natural pp-split pp-pipeline; do
  "$P" -IB -m tools.t08_large plan --root "$R" --kit "$K" --out "$O/load-$kind" --control "$kind" --prefix 16 --depth "$DEPTH" --width 4 --split 2 --lanes 2 --layers 40 40 --seconds 5400
done
# 单项负载探针，授权后使用全新输出目录和精确的单项许可。不是吞吐验收
"$P" -IB -m tools.t08_large run --root "$R" --kit "$K" --out "$O/load-run-$KIND" --control "$KIND" --prefix 16 --depth "$DEPTH" --width 4 --split 2 --lanes 2 --layers 40 40 --seconds 5400 --permit "$LOAD_PERMIT"
```

负载探针 single-natural 的模式为 dual-single，其他三组为 dual-pp。另行提供完整 topology 的通用计划须有 pipeline 许可。严禁复用 G3 许可。长测注册使用下列独立入口，TOPO 为实际双卡 40/40 切点，DEPTH 0 与 2 分开。每个深度单独登记、核准、执行、复核、封场。每组执行独立确认，必须完整交付后才进入下一组。

```bash
"$P" -IB -m tools.t08_rehearsal long --checkpoint "$CK" --sha256 "$MODEL_HASH" --topology "$TOPO" --resident 16 --depth "$DEPTH" --seconds "$SECONDS_LIMIT" --out "$O/long-profiles"
PROFILE="$O/long-profiles/$KIND.json"
case_args=(--root "$R" --kit "$K" --checkpoint "$CK" --profile "$PROFILE" --out "$CASE")
"$P" -IB -m tools.t08_campaign prepare "${case_args[@]}"
"$P" -IB -m tools.t08_campaign plan "${case_args[@]}" --pin "$PIN"
job=("${case_args[@]}" --pin "$PIN" --permit "$PERMIT")
"$P" -IB -m tools.t08_campaign run "${job[@]}"
"$P" -IB -m tools.t08_campaign review "${job[@]}"
# LONG_CATALOG 以四个控制名为键，值含 out、checkpoint、permit、pin、tip
"$P" -IB -m tools.t08_large_review --root "$R" --kit "$K" --catalog "$LONG_CATALOG" --approval "$LONG_HASH" --out "$O/long-review.json"
```

single-natural 单卡自然宽 4，pp-natural 双卡整批顺序，pp-split 双卡两个宽 2 微批顺序，pp-pipeline 同样两个微批在途 2。最后两组保持切点、权重、提示、到达、预取、全局常驻、精度、有效交付、实际成员与顺序相同。相同实际输出不能由强制续写代替。每组 4×128+64，无 EOS 提前停止，先做独立 free-ordinary 正确性，随后单独的无诊断服务预热 1 次、有效配对 3 次，保留全部样本。短测、读回、诊断、失败、漏词、异形、重启和截尾不计入吞吐，缺任一配对不签。不能把 warmup 当有效重复。服务请求/代际、终端状态、样本边界、逐 token 顺序、设备峰值与通信独立复核。

- 有效 token 按所有实际送达且与已核普通交付一致的输出数统计。分母为整组客户开始至全组结束，含提交与收尾。TTFT 从客户端提交至收到首词，逐 token 间隔取相邻接收差，TPOT 为末首差除间隔数。端到端延迟截止于客户端收到 done，内部排队从 client_input 至 admitted。各时间均用单调纳秒。服务器写回调不能当作客户端收件时间。
- R7 对回环服务和客户端同时绑定 boot、Linux time namespace、CLOCK_MONOTONIC、session 和两端 PID。域或会话错配、时刻回退、缺结束帧、越过 drain 和重复样本一律拒绝。跨 Rank 只用因果关系与各自单调记录。R6 墙钟异常保留原否决。旧时序无新域记录，只可由匹配旧版按旧口径读取。
- 按每卡列峰值 allocated/reserved 及实际空闲，服务重放保留各角色 startup 和预算。矩阵 H2D、词表 H2D、激活与候选传输分别求和除以有效 token，按 microbatch 逐轮核重载次数。短载荷探针的 replay.json 只列逻辑传输字节，没有链路计数器则物理带宽留空。正式计时关闭观测，不能把带诊断的数值阶段或 CPU 时钟当成硬件吞吐证据。

## 6　首错、封场、重入和导出

先保留 actor、session、原始异常、设备绑定、授权摘要、计划、attempt、首次差和 drain。未获完全证据或触发预算保护，停止该组并排空，不补零、改门槛、跳臂或跨新许可复用旧证书。只有同一身份的完整封场经原始材料重验通过才能续跑首个未完成场次。重新执行同一 `tools.t08_campaign run` 和原来的 job 数组。新进程、新 session，绝不恢复在途 KV、微批、部分 SSE、错误进程或旧许可。身份换版、许可过期、配对失败、目录污染时保留原件，另行审批并开新目录。完成后在同一许可有效期内重审、导出。

```bash
"$P" -IB -m tools.t08_campaign review "${job[@]}"
"$P" -IB -m tools.t08_campaign export "${job[@]}" --destination "$O/study.zip"
# 归档先验外层 SHA-256 与路径安全，解到全新目录，使用原版本隔离解释器
"$P" -IB -m tools.t08_archive "$UNPACKED" --identity-sha256 "$ID_HASH" --tip-sha256 "$TIP_HASH"
# 仅独立单项设备探针且原安装、模型和完整原件齐全时
"$P" -IB -m tools.t08_replay "$PROBE" --plan-sha256 "$PLAN_HASH" --index-sha256 "$INDEX_HASH" --permit-sha256 "$GRANT_HASH" --out "$O/probe-replay.json"
```

ID_HASH 和 TIP_HASH 为独立留存的规范身份与封场末证书摘要。probe 的 PLAN_HASH 为规范计划摘要，INDEX_HASH 是 evidence-index.json 的原字节摘要，GRANT_HASH 是该 session 的原始授权文件摘要。服务重放另需同一 manifest。归档只读核档不重算模型，也不能准入、续租、重启或选型。未批准九个实验控制在正式入口均默认关，任何启用都先按变更审批，当前保护拒绝，保留原因。最终核每级 drained、页和所有者归零、ACK 与末消费完成、所有本次 PID 退出、设备占用回落、导出字节与摘要。由外部平台持有人检查停止实例和计费已结束。进程退出不等于平台停机。