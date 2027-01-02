# T08 首组租前核对

本章增补 R7.5 的首组短诊断。保留原 G 系列模板、118 个正式成员和现有每个任务的运行保护。这个入口只接受同机一张 L40S、单 Rank 上已分别批准的 Llama 3.1 8B Instruct 或 Qwen3 8B，一次预约可有一族或两族。第二族无需在单族预约中提供模型、登记和许可。套件内的两族冻结测试输入仍要齐全。双卡、70B、吞吐选择、稳定性和生产资格另验。

## 1　开发件与部署件

开发候选在隔离安装、代码和依赖检测后仍会以状态 2 报告缺件。以独立保留的 candidate.json 原始 SHA-256 作为 CANDIDATE_SHA，C 指向同时包含 source.zip、content.json、changes.patch 和 kit 的目录。PY 为本版隔离 Python。下列入口不需要模型、网络或设备。未收到可信候选摘要时，脚本可自查结构与内容一致性，不能单凭同一目录提供的摘要建立信任。

```bash
"$PY" -IB -m tools.t08_deploy_check --kit "$C/kit" --candidate-sha256 "$CANDIDATE_SHA"
```

检查未冻结身份、版本字段格式、源 ZIP 与成员清单、增量、wheel 的 Python 文件、包数据、元数据、包版本、入口与 RECORD，以及模型清单、依赖声明与 lock 的对应关系。开发包的 base 和 tree 只是来源声明，干净 checkout 需另验。开发包里即使出现同名额外文件，也不会被识别为已批准的 release。

将来取得合法正式包和实机许可后，在 Linux x86_64、Python 3.10 上使用原 kit 的离线安装流程。K 是正式 kit，R 是私有独立部署根，O 是单独的输出根。先由有权方从独立渠道提供 RELEASE_SHA，核 release.json 的原始字节摘要和安装器来源。不要先运行未经核验的安装器。以下检测使用已安装的本版隔离解释器，不会下载、生成许可或运行模型。

```bash
P="$R/venv/bin/python"
"$P" -IB -m tools.t08_deploy_check --root "$R" --kit "$K" --release-sha256 "$RELEASE_SHA"
```

正式 release 的 schema 为 cascade.rental.kit.v1，目标为 sm89。封存集合含 source.bundle、kit.py、dependencies.json、requirements.lock、site.template.json、permit.template.json、model-pins.json、指定的 cascade_llm wheel 和 suite-sm89 的 110 个文件。工具逐件核摘要、大小、套件索引和内部引用，核 R 下 wheelhouse 内的依赖、installed.json 与 release 原始摘要、src 与 c8 的 commit 和 tree、未跟踪及忽略项、隔离导入与安装版本。为确认 bundle 无需其他仓库即可解出两个版本，会在 R 的临时裸库内解包并核树，预留相应磁盘空间，退出删除本次临时库。不会创建工作树、提交、标签或分支。检查不能替代原 kit 的 pip check、动态库加载及目标机验证。

选定模型时继续通过原 attest 逐文件核模型，按实际路径从冻结套件重建预期索引，并核 R/suite-sm89 的所有绑定成员。模板重绑定只使用路径，不要求未选族的权重。真实模型和分词器在原 prepare / verify 和登记环节复核，不能使用形状样例替代。不要为单族预约执行会下载其他模型的批量准备命令。

## 2　专用许可

空模板见 [t08-rental.empty.json](t08-rental.empty.json)，位于 docs，不加入 kit。字段空值或未确认的布尔量不能启动。每个模型分别由有权方对原计划签发。禁止根据可见卡、预算样例、模型名称或本机运行记录生成许可。许可、授权依据和节点私有文件留在受控目录，不放进导出件。

|字段|填写与校验|
|---|---|
|schema、mode|固定 cascade.t08.rental.v1、pipeline。原 G 系列许可不能替代。|
|node|由目标机 practical_device.node_name() 与租赁记录核对。|
|devices|按真实物理全清单有序，每项只含 uuid 与 pci。完整 GPU UUID 和规范 PCI 地址不得重复。首组恰好一项。|
|ranks|按计算进程顺序填完整 UUID，与计划拓扑一致。首组只有上述唯一 UUID，一个逻辑段覆盖全部层。|
|seconds、plan_sha256|每演员的批准秒数为大于 600 的整数，与任务计划一致。摘要使用 t08_campaign plan 输出的整份 panel 规范摘要，不能用缩进 JSON 文件的原始摘要替代。|
|authorization.target、uuids、basis|目标 l40s，全物理 UUID 顺序严格一致，附明确授权依据。|
|authorization.evidence、evidence_sha256|有权方原件路径，相对路径从许可父目录解析。验非空文件原始 SHA-256。|
|authorization.allow_direct、unmanaged_host|须经有权方明确确认直接使用及非调度管理。拒绝冲突的调度器和设备掩码。|
|authorization.starts_at、expires_at、host_memory_mib|UTC epoch 正整数秒，当前时间必须在有效期内。主机内存授权至少 49,152 MiB，实际需求取更严者。|
|limits|所有值为整数。min_start_free_mib 至少 43,008，min_free_mib 至少 2,048 且低于启动线，max_idle_used_mib 取 0–512，idle_samples 至少 3，sample_interval_s 取 2–60 秒。保持模板原限制或更严。|

用 [R7.5 第 2 节](T08_R75_QUALITY.zh-CN.md) 的受信脚本和面板按实际范围执行 register、prepare 和 plan，保留独立的登记摘要、准备摘要、计划摘要。若仅一族获准，只执行该族的三条命令。取得实际许可后，每族先在对应目标机上核绑定。这里 PLAN_SHA 是该族 plan 打印值，OUT 是该族 campaign 输出目录。

```bash
"$P" -IB -m tools.t08_reservation permit --permit "$PERMIT" --plan "$OUT/plan.json" --plan-sha256 "$PLAN_SHA"
```

该命令复用授权、节点、证据、计划和有序拓扑校验，不查设备。仍需整组入口和运行时每次实际物理采样。不修改设备变量，不按进程选择数量替代物理数量。

## 3　整组预算与执行

由有权方提供独立摘要绑定的一份 JSON 预约清单。顶层恰好包含以下字段，所有路径采用目标机绝对路径，避免链接、重叠或已有 ZIP。每族工作目录保留刚产生的 profile.json、manifest.json、plan.json 及可能存在的 .owner。拒绝已有尝试与身份混杂，恢复场次另走既有核验流程。

|字段|来源|
|---|---|
|schema|固定 cascade.t08.reservation.v1。|
|root、kit、release_sha256|对应本章的 R、K、RELEASE_SHA。|
|deadline、cleanup_seconds|整段租用的最晚 UTC epoch 整数秒、每族独立留出的复审、导出与清理正整数秒。每项内部退出保留与整组最终退出余量另计。|
|studies|按批准顺序列出一至两项，族名不得重复。每项字段见下表。|

|studies 每项|来源|
|---|---|
|model|llama 或 qwen。|
|binding、binding_sha256|quality8.py register 生成的 binding.json 路径及独立核对过的原始摘要，同目录含该族 profile.json。|
|out、pin、plan_sha256|该族 campaign 目录、prepare 输出的规范摘要、plan 输出的规范摘要。|
|permit、permit_sha256|外部签发的许可路径和原始字节摘要。|
|destination|该族全新 ZIP 的路径，父目录须已存在。|

RESERVATION_SHA 是整组预约 JSON 的独立原始 SHA-256。首条命令为有权方完成批准后在目标机执行的非启动预检。第二条只在整组执行也已明确批准后运行。禁止为逃避第二族的预算或授权失败，把两族预约拆为两次单独启动。

```bash
"$P" -IB -m tools.t08_reservation preflight --reservation "$RESERVATION" --sha256 "$RESERVATION_SHA"
"$P" -IB -m tools.t08_reservation run --reservation "$RESERVATION" --sha256 "$RESERVATION_SHA"
```

两个动作均重编并核对所有登记、模型、计划和现有许可，逐个使用 check_group 同一预算函数。首轮设备采样在全部审核后，查实际全清单，无筛选 UUID。run 重新执行入口检查，持有所有输出目录锁，按族依次使用原 campaign 的 run、review、export。每个演员仍经原设备锁、连续空闲采样、运行保护、绑定后资源和退出检查。异常立即停后续启动，保留失败和已完成原件。第一族失败不能用第二族抵扣。原件复审继续依照 R7.5 的 review_one，单独保存实采 identity 和 tip，不能把本入口的预检输出用作实采身份。

时长预算为全体演员 seconds 之和，每族增加 cleanup_seconds，整组再加 600 秒最终退出余量。每个演员原 seconds 内的 600 秒仍保留。各族累计结束加最终余量严格早于本族许可到期及整组 deadline，临近每次启动还核剩余时间。分时资源按峰值核算，上一族回读可能滞留的两份原件在下一族继续占用可用内存。证据及导出按各自文件系统累计留存。各演员的独立资源底线仍适用，含 48 GiB 主机容量、36 GiB 可用主存、2 GiB memlock、4 CPU 与严格大于 64 GiB 证据盘余量。清单中的预算数不是实机测量值。

本地可核缺件、完整性、预算计算和拒绝路径。独立可信摘要、真实许可、真实模型及分词器需要有权方提供。设备全清单、UUID、PCI、实际余量和执行只能在获准目标机验证。

## 离线介质、容量和实际导入

适用本次补充后的工具与安装器。r5 和早期安装器的 offline setup 可能读取同一根中两族模型。不要将新版脚本塞入已签收的旧 kit。保持旧件原样。新版本须获得对应正式发行和独立批准，才能按正式步骤安装。

材料计划用绝对物理路径。`MEDIA/wheelhouse` 保存依赖，`MODEL_CACHE/models/<锁定目录>` 保存获准权重和分词器。同根时让 MODEL_CACHE 等于 MEDIA。分根时两个目录不能嵌套，也不能与安装根重叠。每一类只查明确来源，不在另一根搜索。R 是独立的目标根。安装阶段不选择模型，准备阶段仅选择获准的一族或两族。锁文件本身仍保留两族模板。单族读取公共锁中的目录名以排除别名，不遍历未选模型目录。

在独立核过锁和工具后，使用以下模板生成检查文件。K 指向已核的锁文件目录，O 是新的私有空目录。DEPS_SHA 与 MODELS_SHA 来自独立核验的锁字节。无模型安装只需第一段。安装、准备和容量计划等输入必须在使用前与信任来源核对，不能把同一目录内自行计算的哈希作为独立批准。

```bash
set -euo pipefail
umask 077
export K MEDIA O DEPS_SHA
python3 -ISB - <<'PY'
import os, json
from pathlib import Path
e = os.environ
install = dict(root=e["MEDIA"], dependencies=dict(
    path=str(Path(e["K"])/"dependencies.json"), sha256=e["DEPS_SHA"]))
with (Path(e["O"])/"install.json").open("x") as f:
    json.dump(install, f, sort_keys=True)
PY
# COLD 指向已核源码内的 tools/t08_cold.py。INSTALL_SHA 为已复核 install.json 的原始摘要。
python3 -ISB "$COLD" --materials "$O/install.json" --stage install --sha256 "$INSTALL_SHA"
```

准备前设置 MODEL 为 llama、qwen 或 both。MODEL_CACHE 可以等于 MEDIA。省略 prepare JSON 的 `model_cache` 也沿用同根。无需为了预检把模型和轮包重新复制到一起。

```bash
export MODEL MODEL_CACHE MODELS_SHA
python3 -ISB - <<'PY'
import os, json
from pathlib import Path
e = os.environ
scope = {"llama":["llama"], "qwen":["qwen"], "both":["llama","qwen"]}[e["MODEL"]]
plan = json.loads((Path(e["O"])/"install.json").read_bytes())
plan.update(families=scope, model_cache=e["MODEL_CACHE"],
            models=dict(path=str(Path(e["K"])/"model-pins.json"), sha256=e["MODELS_SHA"]))
with (Path(e["O"])/"prepare.json").open("x") as f:
    json.dump(plan, f, sort_keys=True)
PY
# PREPARE_SHA 必须绑定上面已核对的具体目录及选择范围。
python3 -ISB "$COLD" --materials "$O/prepare.json" --stage prepare --sha256 "$PREPARE_SHA"
python3 -ISB "$COLD" --plan "$PLAN" --sha256 "$PLAN_SHA"
```

容量 PLAN 沿用现有字段。`root` 是 R，`cache` 是 MEDIA，可选 `model_cache` 是 MODEL_CACHE。`dependencies`、`models`、`families` 与准备文件一致。`bounds`、`kit`、`tmp`、`reserve`、`runs` 仍须提供。计划采用实测卷和分配单位，相同设备合并计峰值。未备齐件先在实际来源卷预留；目标上未核实的另计一次导入，已有正确文件避免重复计费。复制按完整字节保守估计，不预支 reflink 节约。分根时安装依赖从 import 起计，所选模型从 models 起计。同根保留直接 prepare 场景的提前导入预算。保持原有 65 GiB 严格余量及其他阶段预算。容量成功但 `unavailable_offline` 非空仍有缺件。`--materials` 必须成功，两个命令均不启动任务或发放资格。

仅在正式版和实际材料已获准的目标环境依次执行。安装器和发行必须同版，分段之间保留原安装根。新版离线 setup 只导入依赖。即使模型同根，也要把该根明确交给 prepare。verify 不接受缓存参数。

```bash
python3.10 -IB "$K/kit.py" setup --root "$R" --offline --cache-from "$MEDIA"
"$R/venv/bin/python" -IB -m tools.t08_deploy_check --root "$R" --kit "$K" --release-sha256 "$RELEASE_SHA"
python3.10 -IB "$K/kit.py" prepare --root "$R" --offline --cache-from "$MODEL_CACHE" \
  --t08-scope "$MODEL" --release-sha256 "$RELEASE_SHA"
python3.10 -IB "$K/kit.py" verify --root "$R" --offline \
  --t08-scope "$MODEL" --release-sha256 "$RELEASE_SHA"
```

## 两版实物与成绩沿用

仅当显式请求继承时，复核方需要两版可读的完整源归档及相应 wheel。SRC 为根下直接包含 pyproject.toml、deployment/docker/versions.env、tools 和 layer_streaming 的源码 ZIP 或 Git tar 归档。WHL 为对应项目 wheel。用可信复核工具读取原件，不能导入待比较的代码来生成证明。Python 3.10 使用既有锁定 pip 的 tomli，3.11 起使用标准库 tomllib。

每一版分别从实物生成 build 内的 source、wheel、files。两项归档摘要都是文件原始 SHA256。完整源清单包含两个包中的 Python 文件、包数据和仅随源码提供的文件。必须保留其他已登记路径，可将其相对路径传入 `extra`。完整性是必要条件，还需另核实入口、设备、软件环境、执行证据及依赖变化。

```bash
"$REVIEW_PY" -IB - "$SRC" "$WHL" "$BUILD_FILES" <<'PY'
import json, sys
from tools.t08_dependencies import build_inventory
obj = build_inventory(sys.argv[1], sys.argv[2])
with open(sys.argv[3], "x", encoding="utf-8") as f:
    json.dump(obj, f, sort_keys=True)
PY
```

由登记方在执行前加入独立核实的 device 和 environment，形成原 v1 build，按原契约绑定计划、收据与外部原始摘要。不得事后改旧收据以补清单。跨版本复核使用新输出路径。

```bash
"$REVIEW_PY" -IB -m tools.t08_regression \
  --plan "$REG" --plan-sha256 "$REG_SHA" \
  --before "$LEFT" --before-sha256 "$LEFT_SHA" --before-source "$LEFT_SRC" --before-wheel "$LEFT_WHL" \
  --after "$RIGHT" --after-sha256 "$RIGHT_SHA" --after-source "$RIGHT_SRC" --after-wheel "$RIGHT_WHL" \
  --output "$OUT"
```

逐侧检查实物、打包规则、文件清单、RECORD 和内容。单独调用 inheritance_changes 只能用于辅助分析差异。清单摘要一致不能证明没有漏项。缺证、错件、执行或评分依赖变化均不能直接继承相应成绩。输出按 inventory、cases、blocked 查原因。没有继承请求时可省去四个归档参数，使用原实跑和独立重放路径。混合报告中正确的新实跑仍逐项判定，不能用其它通过项抵消缺证。该比较不发放正式设备或部署资格。

## 单卡诊断的离线复核与输出目录

本节适用于经过独立核对的同版源码、部署套件和质量脚本。离线安装审计的范围是 `offline-install`，无模型时仍为 `qualification=false`。不提供外部批准、硬件验收或性能结论。部署前保存旧版完整套件及其安装根、原始摘要、脚本和题单。回退只切回该组旧件，不能在同一安装根混装。用原绑定及原审核器回放旧结果，旧审核器不能为新结论提供沿用证明。

在可信源码根用已核 CPU 及独立 HF 参考解释器执行下列检查。`OUT` 必须是全新输出路径。另行执行独立的 Linux 受监督任务。

```bash
"$CPU" -IB deployment/docker/source_integrity.py verify --root .
"$CPU" -IB tools/run_cpu_matrix.py --inventory-only
"$CPU" -IB tools/check_hardcoding.py --root . --strict-inventory
"$REF_PY" -IB tools/run_cpu_profile.py --profile t08_regression --output "$OUT"
"$REF_PY" -B -m unittest -v tests.test_t08_pipe_faults tests.test_t08_pipe_runtime tests.test_t08_rank_physical
```

安装后使用隔离解释器 `P`，对授权取得的单族目录 `CKPT` 生成未批准的候选清单 `MANIFEST`。由独立方核对该版锁、所有原始分片、映射、配置、分词器、模板及结束标记，复算完整对象按键排序、紧凑分隔、ASCII 转义、拒绝非有限值的 JSON 摘要作为 `MODEL_SHA`。须与 prepare 输出一致。另行核实题单与真实分词后的上下文长度。原始文件摘要不能代替规范化对象摘要。

```bash
"$P" -IB -m tools.t08_model prepare --checkpoint "$CKPT" --manifest "$MANIFEST"
# 独立复核后另行提供 MODEL_SHA
"$P" -IB -m tools.t08_model verify --checkpoint "$CKPT" --manifest "$MANIFEST" --sha256 "$MODEL_SHA"
"$P" -IB -m tools.t08_portable pack --help
"$P" -IB -m tools.t08_portable verify --help
```

预约 preflight 和 run 使用同一目录检查。工作目录需要排他文件锁及不可覆盖的硬链接。许可目录须能创建和清理仅当前账号可读写的临时文件（实际模式 0600，在写入前核实）。成功导出路径 `destination` 与事故路径 `destination` 追加 `.incident.zip` 位于同一父目录，各自在本卷临时写入并硬链接发布。两路径均须空闲。工作卷和导出卷可以不同。预检时实际测试相关目录，运行前重新检查。权限、空间或清理失败均应停止，保留现场并查明原因。若持久卷缺少所需语义，先使用已核的兼容目录完成导出，再复制和核实持久副本。

沿用准入结论同样要核实两侧实际依赖。`inherited` 仅说明请求沿用。检查 `inheritance_accepted`、`state`、`issues`、`after` 和总体判定。未能证实等价时应提供该场景的新实测。归档需逐任务逐角色核对登记时的发行摘要、版本和轮包。关机前另存登记文件、独立锚点、工作现场及同版复核材料。成功路径保留原 ZIP，失败路径保留原始现场、观测和事故包。不得打包真实许可或权重。在独立新目录完成回读后再解除现场保留。
