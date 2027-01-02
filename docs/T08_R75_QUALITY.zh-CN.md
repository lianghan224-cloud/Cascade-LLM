# R7.5　从本地受控采集到单卡 8B 质量复算

下文 `E` 指单独交付并经独立清单核验的复核工具目录，需包含对应版本的 `quality8.py` 和题单。历史本地复核还需该节列出的配套文件。设备租用、模型取得、启动和发布均需另行授权。这里的单卡质量诊断不选择 T09 赢家，不授予生产、双卡、70B、性能或稳定性资格。原 T08 受保护入口保持准入。执行者先核 `T08_R7_REHEARSAL.zh-CN.md` 第 3 节所列条件。

## 1　两种复审入口

- 本地 CUDA 的 HF 与候选分时采集，裸输入优先，格式见 `$E/real.md`。每样本在结果前保存 plan.json 及其外部 SHA-256。两方生产时各固定原始 raw.json 外部 SHA-256，raw.json 再锚定完整 logits.safetensors。保留不带观察器的默认输出、观察器前后差异、实际设备、原始字节、tokenizer 与模板、版本和运行日志另核。复审本身无法从 logits 证明设备或原始文本来源。
- 既有 tiny CPU 命令继续使用 `tools.t08_l3`，原独立环境、内存保护与外部索引摘要不变。8B 的参考和候选都走独立受保护的 CUDA 进程，使用 T08 自带的 hf.pt、预测张量、原始事件、角色报告和证书。保持原格式，离线读回，不另起模型。

本地复审使用匹配的隔离解释器。事前把 identity 输出固定到独立外部日志，复审从该日志提供 `SCORER`。读方升级须记录各自身份，不能仅替换摘要后将旧结论视为已审新版本。

```bash
set -euo pipefail
"$CPU" -IB -m tools.t08_l3_replay identity
(
export CUDA_VISIBLE_DEVICES=-1 NVIDIA_VISIBLE_DEVICES=void
"$CPU" -IB -m tools.t08_l3_replay review --root "$CAPTURE" --plan-sha256 "$PLAN_SHA" \
  --hf-sha256 "$HF_SHA" --candidate-sha256 "$CA_SHA" --scorer-sha256 "$SCORER" --out "$NEW"
)
```

每方每次只读取一个完整词表预测行，严格核 F32 形状、有限性、位置和实际贪心 token。若生成分叉，保留第一个不同预测并把后续异前缀分开。独立 HF 同前缀轨迹 NLL 的标签为 HF 实际下一词，按会合前缀计数，不能当作固定任务 PPL。teacher 的目标按 `prompt_ids + target_ids[:-1]` 喂入，第一个标签由最后一个提示 token 的预测行给分，最后一个标签只评分不再喂入。NLL 总和除总有效标签数再取指数。各阶段按 `tools.t08_policy` 复用 R7 五项要求，缺项不算通过。程序成功生成结果仅代表复审过程结束，必须核 `phases.*.reasons`、原始越界元素、交付和任务明细。未证实独立质量退化容许量和统计把握度，所有样本保留 `quality_decision=null`。

## 2　将来第一组双族 8B 单卡短测

两族分别使用受信 kit 中 `model-pins.json` 锁定的 `Llama-3.1-8B-Instruct` 与 `Qwen3-8B`。先用 T08 的 `prepare` 和 `verify` 得到批准的规范化模型摘要。确认实际 kit 名称、锁定 revision、每个源文件摘要、干净已封存的部署根、独立 release 摘要、隔离安装以及真实 L40S SM89 设备对应。检查注册工具和运行脚本自身的独立交付摘要。外部账本保持只读，不能用待审档案自建信任锚。不得为凑齐参数虚构机器、UUID、许可证或用户授权。

首次使用公开清单第一个题号 `sum`。任务原文、答案和其他题目由独立清单固定。预登记模板渲染、关闭思考、实际 tokenizer 输出、目标编码及一个有效 EOS。每次仅一个请求、单 Rank、A、无融合、深度 0、零 Transformer 常驻，先测 teacher-ordinary、free-ordinary 两个普通角色，初始请求的有效标签数 T 至少 2，覆盖 Prefill 与 Decode。HF 走独立官方 Transformers 4.51.3、torch 2.4.1+cu121、BF16、SDPA，保留原 Hf 全历史，候选普通末行。此短测的协议以 T 作为两侧强制和自由的共同输出长度，服务停止 ID 关闭，保留全部输出。报告给出题面预登记目标及 EOS 序列的严格命中、首次生成分叉、每标签 NLL/PPL 与差分。真实自然停和自由任务正确率需要另测，不能按首个 EOS 私自截尾。首题之外，chars、multi、retrieval、continue、stop 每题按授权独立登记、计费和实测，不混同短测与完整质量结论。

以下函数只生成未批准的 profile 和登记。先设置 `K` 为审核过的 kit，`R` 为该 kit 封存的部署根，`O` 为全新输出根，`RELEASE_SHA` 为外部批准的 release.json 原始摘要，`SECONDS_LIMIT` 为真实批准的每项时限且严格大于 600 秒。 `TOPO_L` 和 `TOPO_Q` 分别给真实单卡有序清单，各一条物理设备、一个 Rank 以及对应的全部层。 `HASH_L`、`HASH_Q` 是分别审批的模型清单规范化摘要。拓扑与许可不入证据示例。

```bash
set -euo pipefail
umask 077
P="$R/venv/bin/python"
PANEL="$E/T08_R7_L3.json"
PANEL_SHA=6a51fffe96e0de769fef8df2b87a7cd6aa44d594e1c9d191541cd34bb2eb5dd0
mkdir "$O"
register_one() {
  "$P" -IB "$E/quality8.py" register --root "$R" --kit "$K" --release-sha256 "$RELEASE_SHA" \
    --checkpoint "$R/models/$2" --model "$1" --model-sha256 "$3" --topology "$4" \
    --panel "$PANEL" --panel-sha256 "$PANEL_SHA" --item sum --seconds "$SECONDS_LIMIT" \
    --out "$O/$1-input"
  "$P" -IB -m tools.t08_campaign prepare --root "$R" --kit "$K" --checkpoint "$R/models/$2" \
    --profile "$O/$1-input/profile.json" --out "$O/$1-campaign"
}
register_one llama Llama-3.1-8B-Instruct "$HASH_L" "$TOPO_L"
register_one qwen Qwen3-8B "$HASH_Q" "$TOPO_Q"
```

独立核 `binding.json` 的原始 SHA-256、profile 和 prepare 输出的 `{profile,manifest}` 规范化摘要。后者按族填入 `PIN_L` 与 `PIN_Q`。目标文件夹必须跟登记时一致。先为两族分别出 plan，复核整组最坏资源和每个角色，须持有和各自 plan 精确一致的外部授权才能从 plan 进入 run。

```bash
campaign_one() {
  local action="$1" name="$2" checkpoint="$3" pin="$4"
  shift 4
  "$P" -IB -m tools.t08_campaign "$action" --root "$R" --kit "$K" --checkpoint "$R/models/$checkpoint" \
    --profile "$O/$name-input/profile.json" --out "$O/$name-campaign" --pin "$pin" "$@"
}
L=(llama Llama-3.1-8B-Instruct "$PIN_L")
Q=(qwen Qwen3-8B "$PIN_Q")
campaign_one plan "${L[@]}"
campaign_one plan "${Q[@]}"
```

首组真实执行改用 [R7.7 整组预检和执行](T08_R77_DEPLOY.zh-CN.md)，在第一族启动前核对完整预约范围。以上登记和计划命令只对获准的族执行。每族需要真实授权与正确机器绑定，整组入口依次调用原 run、review 和 export。每项结束核资源释放，确认无提前停机、缺件、跳过、串轨或失败。外部保存每族 run 输出的 identity、tip 和 export_sha256，保持所有失败目录原样。

完成后在已核对完整原件的目录使用同版隔离环境，固定脚本摘要。若使用导出件，先独立核对 zip 原始摘要和路径安全，再提取到新目录。下列示例直接使用已封存的原场目录，`BIND_*` 是各登记的外部 SHA-256，`ID_*`、`TIP_*` 是各实采输出的独立锚。

```bash
review_one() {
  "$P" -IB "$E/quality8.py" review --binding "$O/$1-input/binding.json" --binding-sha256 "$2" \
    --archive "$O/$1-campaign" --identity-sha256 "$3" --tip-sha256 "$4" --out "$O/$1-quality.json"
}
(
export CUDA_VISIBLE_DEVICES=-1 NVIDIA_VISIBLE_DEVICES=void
review_one llama "$BIND_L" "$ID_L" "$TIP_L"
review_one qwen "$BIND_Q" "$ID_Q" "$TIP_Q"
)
```

先走 `t08_archive.audit` 原件核验，核角色、输入、身份、边界和 R7 原始分数，再从同一封场内的 HF 独立轨迹与末级 logits 按绝对位置复算教师 NLL。质量登记摘要另锚定模板与最后一个标签，防止只换末词而 profile 不变。遇到失败、超时、遗漏、未封场或原身份不符立即停该项，保留首错、命令、原始尝试和运行身份。只有真实通过的完整封场可用于本复审，失败场必须列入总账。原始失败的 HF 与候选可在获准的独立审查下定位。不可补造证书、换索引冒充通过或将失败纳入复演成功分母。

## 3　成本与边界

`$E/quality8_probe.py` 使用 kit 文件原始锁、既有历史 CPU 头表及形状核算，未加载或下载模型。Qwen 的配置有原件，Llama 采用与已核 BF16 头表字节相符的显式形状夹具，实际部署仍须核完整配置和 tokenizer。P 为 prompt 长度，T 是含 EOS 的目标长度，V 是完整词表，S=P+T-1。下表为 P128、T4 几何预算，单位为字节，不能当作真实题目的实际长度。

|项目|Llama|Qwen|
|---|---:|---:|
|全部锁定源文件|16,069,722,669|16,397,431,693|
|独立 HF 每轨迹 BF16 KV|17,170,432|19,316,736|
|候选按页 KV 有效载荷|18,874,368|21,233,664|
|HF 两轨迹保留 F32|134,412,288|159,228,928|
|候选两普通角色 F32|4,104,192|4,861,952|
|原件 logits 有效载荷合计|138,516,480|164,090,880|
|读回复本与逐行临时预算|293,449,728|347,629,568|
|HF 请求显存|24,825,332,269|25,181,582,221|

HF 计算两个独立轨迹并保存 8SV 字节，候选两个角色合计 8TV 字节。读回按两套完整原始 F32 载荷与 128V 字节的逐行余量估算，不含日志、Python、安装环境和分配器。HF 额外计 8 GiB、两份可能相交的 KV 及完整 Prefill 投影余量。产品侧以 `t08_campaign plan` 实测元数据推导的 placement 与 envelope 为准，单项预算取较严者。两族按完整模型单独分时，主存容量至少 48 GiB、有效可用至少 36 GiB、memlock 至少 2 GiB、证据盘余量严格大于 64 GiB 且须覆盖全组日志、读回与导出，启动空闲独显至少 43,008 MiB。外层授权、设备与进程复核、运行时动态保护及至少 600 秒清退期全部保留。以上容量不承诺长时间稳定性或正式性能。

无卡可重复核验 P128+4、P512+16、P1024+32、P2048+64 的离线预算、角色工作计划、手算 NLL 和故意错位输入。隔离安装使用下列命令。仅对开发树的纯离线检查可追加 `--source "$S"`。不得把合成 ID 或预算当作真实设备执行。

```bash
"$CPU" -IB "$E/quality8_probe.py" --out "$NEW_PROBE"
```
