# Native 单卡实用级验收

在干净的 Linux 工作树内启动。控制器、受测 wheel 和安装探针使用同一提交的源码。C8 在另一个干净工作树中固定到 `f277da2637e8ab55e582ae5691781c31ff32a25d`。本工具不会切换服务、设置系统参数或创建后台作业。HTTP 探针只开本地回环临时端口。

## 准备和迁移

将 `configs/native-admission.example.json` 复制到仓库外，填写当前站点的真实值。使用 `hostname -s`，`git rev-parse HEAD 'HEAD^{tree}'` 和 `sha256sum` 取得主机、两个 Git 身份和文件摘要。`paths` 内的相对路径以配置文件所在目录为基准。`installed_python` 指向已装候选 wheel 的虚拟环境解释器，保留该路径的符号链接。建议以绝对路径提供 `--config` 和 `CASCADE_PYTHON`，在代码树外存放权重、虚拟环境和输出。

SM 选择受 `layer_streaming/device_domains.py` 和实际模型入口限制。迁移到别的架构需要新的模型及场景验收。下列命令从交付的 `original-inputs` 恢复基本场景和长输入，分别在新的输出目录执行。模型目录名应与冻结输入里的检查点目录名一致。此处使用本地模型和已安装的分词器，不联网。

```bash
export CASCADE_PYTHON=/absolute/path/to/venv/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
base_sha=$(CUDA_VISIBLE_DEVICES=-1 "$CASCADE_PYTHON" -B -m tools.practical_campaign prepare \
  --inputs "$ORIGINAL_INPUTS" --out "$BASE" --models "$MODEL_ROOT" --sm "$SM")
CUDA_VISIBLE_DEVICES=-1 "$CASCADE_PYTHON" -B -m tools.practical_long_inputs prepare \
  --frozen "$BASE" --sha256 "$base_sha" --out "$SUITE"
sha256sum "$SUITE/inputs.json" "$WHEEL"
bash scripts/resume.sh check --config "$SITE"
```

`check` 屏蔽设备，检查完整权重、分词器、场景契约、计时输入、候选和 C8 工作树以及 wheel。它不验证用卡许可。`inspect` 使用只读的 nvidia-smi 和配置的调度查询，不分配设备或创建 CUDA 上下文。只有在站点允许查看设备时才执行。实际运行还需要可用的 CUDA 驱动、对应的 CUDA 版 PyTorch，以及同一用户可见的进程信息。默认镜像的 Transformers 4.45.2 不含独立 Qwen3 HF 参考类。双模型验证请单独建立 PyTorch 2.4.1 + CUDA 12.1、Transformers 4.51.3 参考环境，与受测进程的依赖及运算策略保持一致。参考依赖覆盖项见 [CPU 复核步骤](../docs/native-cpu-verification.md)，GPU 环境保留 CUDA 版 PyTorch。

## 三种启动环境

* 调度环境使用 `mode=slurm` 和 `scheduler.kind=slurm`。资源申请放在站点启动命令里。分区和 GRES 类型按本地配置填写，账号字段可选。`gres_conf` 使用计算节点上的绝对路径。无法从配置文件确定顺序时，用管理员确认的 `gres_minors` 数组替换该字段，数组按 GRES IDX 排列，值为字符设备次设备号。不要根据 nvidia-smi 显示索引猜测。存在活跃进程时，启动器用本节点的 `scontrol listpids` 核对实际占卡与调度分配。发现矛盾时停止选卡并保留观测，不能从现有进程反推映射。仅接受调度器核实的单节点、单设备、本人正在运行的作业，保留原可见范围。
* 直接运行使用 `mode=direct`。许可文件必须可核验，授权应覆盖实际主机、设备和时段。下方是授权字段示意，尖括号和摘要均须换成真实值。`uuids` 应是完整物理 UUID 列表。只有许可覆盖所有未分配卡时才能用字符串 `"unallocated"`。共享集群明确允许直连且有 Slurm 时继续使用 `scheduler.kind=slurm`，查询跨分区作业、预留及节点汇总，任何不明占用均阻断。没有调度管控且已确认的独立工作站才使用 `scheduler={"kind":"none"}` 并在授权里加入 `"unmanaged_host":true`。
* 独立租机使用 `mode=rental`，遵守直接运行的配置要求，另须填写 `authorization.expires_at`。可设置 `starts_at`。时间使用 UTC Unix 整数秒，结束时刻不含在内。配置及凭据文件的摘要用于记录授权依据，文件本身不产生使用权。

```json
{
  "basis": "<authority and scope>",
  "allow_direct": true,
  "evidence": "approved-access.txt",
  "evidence_sha256": "<sha256>",
  "uuids": ["<full GPU UUID>"]
}
```

```bash
# 已确认许可的直连或租机
bash scripts/resume.sh pairs --config "$SITE"

# 调度示例。在有权限的分区使用站点实际单卡 GRES 表达式
srun --partition="$PARTITION" --nodes=1 --ntasks=1 --gres="$ONE_GPU_GRES" \
  --time="$TIME_LIMIT" --kill-on-bad-exit=1 bash scripts/resume.sh pairs --config "$SITE"
```

保持站点原有的设备可见性。未设置数字掩码时优先绑定 UUID。数字掩码不会被当成物理索引，直连的单数字限制须同时明确唯一 UUID。运行前以 CUDA Driver 复核可见数量、UUID 和 PCI 地址，再在独立进程检查 BF16。监控进程核对设备、剩余显存、图形与计算进程归属、许可有效期和调度归属。只清理本次启动的进程组。同用户的本地锁用于防止重复启动，不能代表整机独占。任何监测间隔都不能排除采样间的短时竞争。

## 阶段和判定

| 启动参数 | 执行范围及依赖 |
| --- | --- |
| `short` | 仅在独立验收允许短验且已取得真实站点授权后执行。先核实设备和 BF16，再对两模型各做 D1 短诊断，然后串行采集各模型 whole、p128、dynamic、holdout 六臂。首次失败立即停止。 |
| `pairs` | 逐模型执行 whole、p128、dynamic，同时核对整段与分块结果。 |
| `numerical` | pairs 通过后继续 primary、holdout、fresh、long512、long1024、long2048。 |
| `service` | 双模型通过全部数值场景，再跑独立文本与停止条件、安装包 CLI、HTTP 和 SSE，核对 p128 普通输出。 |
| `oversize` | 双模型完整数值及自然生成通过后，对超显存模型单独执行对照。授权、材料或主存不足时此阶段拒绝签收。 |
| `d3 --model llama` | 仅指定模型完成数值与自然生成后，执行 HTTP 串行准入和正常调度的诊断配对及三轮交错计时。可改为 `qwen`。 |
| `soak --model llama` | 仅指定模型完成相同前置检查后，在同一前台会话运行 8 小时且至少完成 1,000 个请求。可改为 `qwen`。 |
| `all` | 双模型完整数值和自然生成通过后，复验 C8 并比较短提示、512、1024、2048 和动态并发，最后执行安装探针及具备条件的超显存对照。另行启动 D3 和长稳。 |

在已获许可且受站点约束的终端或分配内逐条执行。调度器使用上节同样的单卡启动前缀。每个命令都重新检查授权与资源。先给装载、参考生成和退出预留时间，再安排长稳。

```bash
bash scripts/resume.sh numerical --config "$SITE"
bash scripts/resume.sh service --config "$SITE"
bash scripts/resume.sh all --config "$SITE"
bash scripts/resume.sh d3 --config "$SITE" --model llama
bash scripts/resume.sh soak --config "$SITE" --model llama
bash scripts/resume.sh oversize --config "$SITE"
```

普通投影、诊断投影、两次独立串行结果按模型、场景、Prefill 和 Decode 分别对 HF 判定。Top-1 至少 99%，Top-5 平均重叠至少 98%，平均 KL 至多 0.001，每行余弦至少 0.995，串行复测逐位相同。自由生成独立检查同前缀实际交付行，包含首次分叉。普通与诊断近并列选词差异单列诊断。无效权重、缺失调用、非有限值和错误所有者仍阻断验收。严格级单列。C8 使用自己的运行时和旧版约束。使用 UUID 时，外部启动器只适配其十进制设备入口并记录适配源码。

每个新会话只复用身份和输入一致且通过重新校验的原始记录。实现或依赖更改、未完成、数值失败或原始文件损坏均不能获得复用资格。跨版本计时使用同一会话 A/B、B/A、A/B 交错三轮。D3 另行复核 8 个子进程的启动参数、时间窗、物理调用和文件摘要。性能一律标为 `SHARED`。详见 [D3 诊断与配对](../docs/maturity-d3.md)和 [D1 排空与替补](../docs/maturity-soak.md)。

超显存对照需要 `paths.over_entry`、`paths.over_requests`、`paths.over_headers` 和已确认的 `authorization.host_memory_mib`。控制器核对实际 BF16 权重字节、主存上限和设备余量，分别执行 [HF + Accelerate 卸载](../docs/maturity-oversize-hf.md)、两次独立 Native 普通生成以及安装包交付复核。一次受控的贪心生成仅能说明这一请求的容量和数值结果。完整模型与生产资格仍须另验。

长上下文无卡首层诊断使用真实 BF16 首层和合成物理分页。该命令不会取得 GPU 资格。

```bash
CUDA_VISIBLE_DEVICES=-1 "$CASCADE_PYTHON" -B -m tools.practical_cpu_replay \
  --checkpoint "$CKPT" --case "$CASE" --case-schedule --out "$NEW_DIR"
```

## 恢复与证据

`00_environment` 保存设备与授权记录、外层监控和子进程日志，`01_cpu_regression` 保存离线结果，`02_gpu_correctness` 和 `03_numerical_diagnosis` 保存按版本、物理 UUID 和会话隔离的真机数据与首差，`04_fixes` 存放修复及恢复材料，`05_performance` 存放计时，`06_over_vram` 和 `07_service` 存放安装探针，`08_failures` 保存错误及原始路径，`09_final_report` 保存阶段完成信息。阶段完成只说明该次请求的范围执行完毕。检查子项的 not_run.json、failure.json 和实际报告后再判断资格。
