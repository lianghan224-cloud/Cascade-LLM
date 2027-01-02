# 单卡 Dense 候选：离线部署、核对与回滚

这是可复现的**研究入口**，不是发布公告。只有显式传入 `--execution-manifest` 才使用以下协议。已有 run/serve/benchmark 与默认后端不变。

## 介质与边界

运营者准备 Linux x86_64、可执行的 Python 3.10、与该 Python 匹配的整套 wheels、带 SHA-256 的发布清单、自己的只读 safetensors/tokenizer 目录和一个新的可写实验目录。不要把 Git 检出目录加入 `PYTHONPATH`。本仓库**不分发模型权重**。小模型资格样例由本地随机数生成，没有下载。真权重使用前独立核查模型卡、许可证、修订及来源。源仓库目前未授予通用开源许可证；不能把本候选当成可公开再分发的已授权作品。第三方依赖保留各 distribution 的 LICENSE/NOTICE；本说明不代替逐项的分发授权审查。不要上传权重、个人路径、密钥、日志中的用户输入。

`cpu_dense_reference` 为单进程全权重 CPU BF16 对照。权重与 KV 默认上限 128 MiB。真实权重见[显式本机额度](native-cpu-verification.md#真实权重的-cpu-对照)。CPU 结果不能签收 CUDA。\
`native_varlen_research`：显式 Native Decode + Gather Prefill、Dense、BF16、单卡、默认关闭。不支持的 Q/K/V 几何、GQA、RoPE、滑窗、dtype、上下文、页数、工作区等必须拒绝。不是 Generic CUDA 已修复、不是 Qwen4/MoE/任意新模型或各 SM 已上卡通过。量化、多机及多卡不在这个入口的范围。

## 安装与来源

在包含 `release.sha256`、已审查程序 wheel、依赖 wheelhouse 的交付目录执行，将 *RELEASE* 替换成版本目录。先验证清单来源（与维护者交付摘要核对）；本地重算哈希不等于验证发布者签名。依赖锁在源码的 requirements/dense-entry-cp310-linux-x86_64.lock，随交付复制为 dependency-lock.txt。依赖锁须与 Python/系统匹配，不要从浮动 PyPI 安装：

从独立核准的发布记录读取 `PROJECT_WHEEL` 文件名和 `PROJECT_SHA256` 摘要。本版分发名为 `cascade-llm-runtime`。旧分发名 `cascade-llm` 在 PyPI 上对应其他软件。使用独立的全新环境，不要把旧包改名后安装。

```sh
set -eu
: "${PROJECT_WHEEL:?set the exact local wheel filename from the trusted manifest}"
: "${PROJECT_SHA256:?set its independently verified SHA256}"
case "$PROJECT_WHEEL" in
  *[!A-Za-z0-9._+-]*) exit 1 ;;
  cascade_llm_runtime-[0-9]*-py3-none-any.whl) ;;
  *) exit 1 ;;
esac
test -f "./$PROJECT_WHEEL"
test ! -L "./$PROJECT_WHEEL"
printf '%s\n' "$PROJECT_SHA256" | grep -Eq '^[0-9a-f]{64}$'
printf '%s  %s\n' "$PROJECT_SHA256" "./$PROJECT_WHEEL" | sha256sum -c -
sha256sum -c release.sha256
python3.10 -m venv RELEASE/env
RELEASE/env/bin/python -m pip install --no-index --find-links ./wheelhouse --require-hashes -r dependency-lock.txt
RELEASE/env/bin/python -IB -m pip install --no-index --no-deps "./$PROJECT_WHEEL"
RELEASE/env/bin/python -m pip check
unset PYTHONPATH
RELEASE/env/bin/cascade --version
```

无 ensurepip 且无管理员权限：`python3.10 -m venv --without-pip RELEASE/env`，用已有支持 `--python` 的 pip 将上述安装定向至 `RELEASE/env/bin/python`；无需写系统 Python。CPU 对照可以使用带 CUDA 扩展的 PyTorch wheel，但运行时固定 `CUDA_VISIBLE_DEVICES=-1`，不初始化或探测 CUDA。

## 最短离线验收

```sh
export CUDA_VISIBLE_DEVICES=-1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=RELEASE/env/bin/python; CLI=RELEASE/env/bin/cascade
"$PY" -I -m tools.make_manifest_tiny_checkpoint ./tiny-recipe --seed 550
"$CLI" run --execution-manifest ./tiny-recipe/manifest.json --requests ./tiny-recipe/requests.json --output run.json
"$CLI" benchmark --execution-manifest ./tiny-recipe/manifest.json --requests ./tiny-recipe/requests.json --output bench.json
"$PY" -c 'import json; a,b=(json.load(open(n)) for n in ("run.json","bench.json")); assert a["identity"]==b["identity"]; assert [r["token_ids"] for r in a["results"]]==[r["token_ids"] for r in b["results"]]==json.load(open("tiny-recipe/hf_expected.json")); print(a["identity"]["plan_sha256"],a["observation"]["dispatch"])'
"$CLI" serve --execution-manifest ./tiny-recipe/manifest.json --port 8109
```

也可不手工占用端口，停止上述临时服务后运行独立的一次性验证；命令自行创建 loopback 服务、检查 3 条 HF 对照并停止自己的进程：

```sh
"$PY" -I -m tools.verify_manifest_release_http --cli "$CLI" --fixture ./tiny-recipe --log ./loopback-check.log
```

手工检查服务使用第二个终端：

```sh
curl --noproxy '*' -fsS http://127.0.0.1:8109/healthz
curl --noproxy '*' -fsSN http://127.0.0.1:8109/v1/generate -H 'Content-Type: application/json' \
  -d '{"prompt_tokens":[1,3,6],"sampling":{"temperature":0,"top_k":1,"max_new_tokens":3},"eos_token_ids":[]}'
```

健康端点返回实际装配后的身份与计数：启动时次数为零是正常现象；请求完成后再查询观察 prefill/decode。SSE 的 token_id 按顺序拼接；text 是截至当前 token 的累计解码文本，不可把累计文本重复拼接。客户端应核对终止事件和最后的文本。错误至少分为 invalid_input、queue_full、local_io 和 execution_error；启动时错误不应变成成功的就绪响应。运维中同时保存 stderr、退出码、manifest、请求、接收 token 和报告。静态计划不是实际算子或完成 fence 收据；CPU 的 reference provider 不得抵作 CUDA Native。

## 配置与替换

换权重/模型路径：修改 manifest 的 checkpoint（相对路径以 manifest 文件为基准），使用 `python -m layer_streaming.entry_manifest digest PATH` 在冻结目录重算 **权重、config、tokenizer 的组合摘要**。不给摘要/摘要不符则拒绝；不要为了掩盖文件意外变更重算可信摘要。保护模型目录只读。校验真模型读取实际分片一次，启动会耗时，不能把冷启动哈希、加载、预热和稳态吞吐混为一谈。改 max_active/max_batch_size/max_queued 和页预算使用 limits；修改并行请求的 prompt_tokens 和 max_new_tokens 编辑 requests.json；服务端口用 --port。CPU 不接受 GPU 预算。CLI 和 benchmark 都从同一 scheduler 提交整组请求、逐请求收集结果，不会为每行重新加载权重。单组 wall_seconds 不代表稳定提速；正式性能使用独立资格套件、多次样本与真实设备。

GPU 计划的最小示例（仅在另行实测时解除隐藏 GPU；需填真实摘要，不可在 CPU 替换后端）：

```json
{"schema":"cascade.entry.v1","profile":"native_varlen_research","checkpoint":"/data/models/Dense","checkpoint_sha256":"REPLACE_WITH_DIGEST",
 "limits":{"max_active":3,"max_batch_size":3,"max_queued":8,"page_size":16,"page_count":48,"prefill_chunk_tokens":8},
 "native":{"sm":"sm89","max_context":64,"workspace_mib":128,"prefill_batch_tokens":24}}
```

## 回滚与失败

每个候选用独立的版本目录和虚拟环境，不原地覆盖旧服务。记录旧 wheel/hash、启动参数、配置和依赖；先在不同 loopback 端口预检新服务。失败则停止新接单，排空或明确取消在途请求，再停服务；按原环境/原命令/原配置启动上一版。旧版可能没有 manifest 协议，不要带新参数去执行旧版。对原冻结输入核对逐 token 结果与 HTTP 可用性再切换流量；不要迁移旧 KV / 未完成的会话状态。保留错误证据，不改历史数据。生产上线前仍需真实目标 GPU、HF 两种轨迹、长序列、容量、压力与硬件性能验收。
