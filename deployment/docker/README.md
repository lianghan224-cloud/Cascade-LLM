# Cascade-LLM Docker 快速开始

此处是 Qwen3-8B BF16 Native 短序列演示的候选入口，没有可供拉取的已发布镜像。新入口的实际容器、离线迁移及 GPU 结果以交付验收报告为准。已有的 Llama Generic 冒烟走另一条路径，见下文。

## 准备

- Linux 主机：安装并能使用 Docker Engine，启动器只需要 Python 3.9 或更新版本的标准库。真实演示还需要兼容的 NVIDIA 驱动、NVIDIA Container Toolkit 和获准独占的一张物理 RTX 3090（当前演示门禁仅接受此型号）；无卡可运行 `doctor` 和 `plan`。租卡容器里若 Docker 客户端或 daemon 不可用，请换到允许 Docker 的宿主机或让管理员配置，不要把 Docker socket 暴露给不可信容器。
- 准备合法的本地 Qwen3-8B BF16 权重，包括配置、tokenizer、索引和分片。目标目录须对当前用户可读、可遍历。模型只读挂载；先将 Hugging Face 缓存中的符号链接物化到一个自包含目录。宿主仍能改动这个目录，开始后不要同时替换分片、索引或 tokenizer。Docker Engine 需支持只读、禁用递归的 bind 挂载。不需要其他模型、数据集、项目源码或宿主 PyTorch。
- 优先使用验收报告中指定的完整镜像 ID 或固定摘要，并事先准备好镜像。先把离线包的镜像 tar、对应 `.sha256` 与 `.inspect.json`、`import_image.sh` 和 `cascade_quick.py` 放到同一目录。校验值和镜像身份须来自可信渠道，镜像自报信息不是发布认证。

## 导入、预览与演示

下面从启动包目录执行，将示例变量改成实际值。预览不初始化 GPU、不物化权重；计划通过不等于**权重已通过实测**。已知交付源码 SHA 时，给各命令加上 `--source-commit 完整40位SHA`，让启动器拒绝不匹配的镜像。

```bash
bash ./import_image.sh --verify-only /绝对路径/cascade-llm.tar
bash ./import_image.sh /绝对路径/cascade-llm.tar
IMAGE='sha256:填入 IMAGE_READY 输出中的完整镜像ID'
MODEL='/绝对路径/Qwen3-8B'
python3 ./cascade_quick.py doctor --image "$IMAGE"
python3 ./cascade_quick.py plan --image "$IMAGE" --model "$MODEL"
```

真卡用户用 `nvidia-smi -L` 查看 UUID，并只填写获准使用的卡：

```bash
GPU_UUID='GPU-填入完整UUID'
python3 ./cascade_quick.py demo --image "$IMAGE" --model "$MODEL" --gpu "$GPU_UUID"
```

如交付记录提供可信聚合权重摘要，可给演示加 `--checkpoint-sha256 完整64位摘要`。单条命令在容器内走回环请求，将生成文本和执行摘要写到终端，不映射端口。没有可信摘要时输出的是本机文件指纹，不是来源认证。如需同时保留日志和退出状态，用 Bash 的 `set -o pipefail` 再把命令输出接到 `tee`。配置允许的并发上限不是实测批宽，单请求不能证明 B4。常驻 `serve`、`stop` 与宿主 SSE 本轮不交付。演示不代表已完成 HF 逐元素数值、性能、长上下文、显存放不下权重或 70B 验收。

| 失败位置 | 先查什么 |
| --- | --- |
| Docker/镜像 | `docker version` 是否能连到服务端、当前用户有无权限。未导入镜像则先检查离线包及可信摘要，不要把相近标签当同一镜像。 |
| 模型 | 确认给的是完整本地模型目录；检查路径权限、索引指向的分片与模型标识。把读权限或错误文件修好后重试，不要借用 Llama 清单。 |
| GPU、内存或锁 | 核对完整 UUID 和容器 GPU 可见性；确认有效 RAM、显存和 memlock 满足报告要求。GPU 锁冲突请等另一个任务结束，不要杀进程或绕过锁。 |
| 回滚 | 中止本次前台演示即可，原模型不写入、不替换在用服务。要换回旧版启动包，重新选择此前验证的固定镜像 ID；不要用浮动标签替代。 |

## 可选：源码构建与旧版 Llama Generic 冒烟

以下是维护者及已有 Compose 用户的独立流程，不是上面的 Qwen 快速开始所需步骤。旧版冒烟使用单独的 Llama 模型和配置，不能作为 Qwen 或 Native 的验收证据。

### Build on a CPU-capable Docker host

```bash
cd /path/to/Cascade-LLM
python3 -I deployment/docker/source_integrity.py verify --root .
./deployment/docker/build.sh
mkdir -p /absolute/path/image-bundle
./deployment/docker/export_image.sh /absolute/path/image-bundle/cascade-llm.tar
```

Build needs image/apt/Python package network access. The concrete wheel versions are locked, but no wheelhouse, wheel hashes, base-image digest or apt snapshot is bundled. A successful image export is required before claiming offline image portability. The lock includes CUDA12.1/Torch2.4.1+cu121/Transformers4.45.2. Python is the Ubuntu22.04 Python3.10 series, not an independently pinned distro patch release. No NVIDIA kernel driver is installed in the image.

### Transfer and configure the legacy Compose host

For the legacy Compose smoke only, transfer the exact source snapshot identified by the image, the image tar and its checksum/inspection files, and local model and datasets separately. Never transfer .git/.venv/cache/reports into the image. Preserve model LICENSE/USE_POLICY; no model redistribution permission is implied.

```bash
rsync -a --partial /path/to/source-snapshot/ USER@HOST:/srv/cascade/Cascade-LLM/
rsync -a --partial /path/to/image-bundle/ USER@HOST:/srv/cascade/images/
rsync -a --partial /path/to/models/Llama-3.1-8B-Instruct/ USER@HOST:/srv/cascade/models/Llama-3.1-8B-Instruct/
rsync -a --partial /path/to/datasets/ USER@HOST:/srv/cascade/datasets/
```

The target administrator installs Docker Engine/Compose v2, an appropriate NVIDIA host driver and NVIDIA Container Toolkit. Official setup: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html . generic supports sm80/86/89/90, not arbitrary future architectures. CUDA12.1 minimum compatibility is not a universal PTX-JIT guarantee; verify the maintained target driver.

```bash
cd /srv/cascade/Cascade-LLM
python3 -I deployment/docker/source_integrity.py verify --root .
(cd /srv/cascade/models/Llama-3.1-8B-Instruct && sha256sum -c /srv/cascade/Cascade-LLM/deployment/docker/MODEL_SHA256SUMS)
./deployment/docker/import_image.sh /srv/cascade/images/cascade-llm.tar
mkdir -p /srv/cascade/{config,results,logs,cache}
cp -n deployment/docker/.env.example .env
# Edit .env: authorized full GPU_UUID and all absolute directories, including CASCADE_SOURCE_ROOT.
./deployment/docker/deploy.sh
```

With the same configured .env and image already loaded, `docker compose up --abort-on-container-exit --exit-code-from cascade` uses root compose.yaml and runs the same one-shot smoke. `docker load -i cascade-llm.tar` alone does not configure mounts, UUID, permissions or driver runtime.

deploy.sh holds a cooperative host flock through Compose exit, selects one GPU UUID, uses logical cuda:0, and executes preflight then 4-token greedy base-model smoke. It is foreground and has no automatic retry. The lock cannot prevent other users' GPU allocation; use an exclusive rented GPU. Container preflight checks actual Driver UUID, one visible device, supported SM, allocator/capture/default stream, free VRAM/RAM/memlock, full model SHA and image source SHA. Those device checks have NOT_RUN here.

The runtime image is read-only; model/data/config are read-only mounts; results/logs/cache are writable and inference network is disabled. Outputs use a fresh results/llama8b-smoke-* directory and retain argv/PID/exits, stdout/stderr, JSON report/status and hashes. Current smoke is baseline model integration only. `--return-full-logits` computes logits but the CLI does not persist full per-step tensors; status explicitly blocks full-logit/numerical/Dense qualification. Cleanup proof is not inferred from process exit.

Normal smoke reads the single configs/llama8b-smoke.json configuration and does NOT enable --experimental-dense-decode. R6.8 opt-in remains separately GPU-qualified; C4 PARTIALLY_VERIFIED/C5 NOT_RUN, G05 pending-window and G08 retained-state limits remain. See docs/STATUS.md and REMAINING_BLOCKERS.md.

Recommended first rented host (estimate): single RTX3090 24GB or compatible sm86 card, 8+ CPU cores, 32GiB RAM with 24GiB actually available, 150GB NVMe, x86_64 Ubuntu22.04. 64GiB RAM and a 48GB GPU give more room for staged scale tests. No performance or model correctness guarantee is attached.

### Source verification and recovery

The Python verifier checks both content and completeness. `SOURCE_SHA256SUMS`
owns Docker build/deployment and executable source; `TEST_SHA256SUMS` owns
`tests/`. `DOCKER_SOURCE_LAYOUT.json` binds executable bits and portable
in-tree relative symlinks. The Docker context is deny-by-default. Runtime
verifies those same inputs against a build-time stamp outside the source tree
before dispatch, including when hardware preflight is intentionally disabled.
Direct Dockerfile/Buildx builds enforce the same gate before package
installation or project import. The CUDA/model preflight is still separate:
it requires the existing GPU, model-hash, memory and allocator checks, rejects
optimized Python, and continues to use machine-wide MemAvailable, not a
replacement for checking the job's cgroup memory budget.

For a newly reviewed source candidate only, from a clean checkout intended
for distribution, deliberately regenerate using:

```bash
python3 -I deployment/docker/source_integrity.py generate --root . --replace
python3 -I deployment/docker/source_integrity.py verify --root .
```

Review scope and manifest diffs before committing. CI and Docker builds never
regenerate manifests. The stamp detects source drift within an identified
image; trust the separately verified image digest/archive rather than an
untrusted image's self-reported manifest. An optional provider-bundle build
needs its own qualified binary and is not the generic image smoke.
Do not confuse passing checksum, source CPU tests, or the CPU-only container
smoke with NVIDIA target, numerical, service or performance qualification.
Historical evidence remains outside the image; see docs/HISTORY_ARCHIVE_INDEX.md.

Root aliases remain for compatibility. compose.dev.yaml is an explicit development override, not a second default. Optional provider bundle helpers do not grant qualification to R6.8 Dense.
