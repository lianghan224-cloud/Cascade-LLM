# 本地 CPU 复核与安装验证

在 Linux 的干净 Git 检出目录执行。只使用 CPU 版 PyTorch。默认依赖与独立 HF 参考分开安装。参考环境覆盖 Transformers、tokenizers、huggingface-hub 和 NumPy，保留相同的 PyTorch、safetensors 与 Accelerate。默认镜像继续按自身锁文件构建。

## 两个独立环境

使用 Python 3.10、Bash 和仓库外的新目录。安装阶段需有包源或对应的本地 wheel 缓存。模型生成与测试使用本地文件。

```bash
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES=-1 NVIDIA_VISIBLE_DEVICES=void
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
set -a
source deployment/docker/versions.env
set +a
ROOT=$(pwd -P)
OUT=$(mktemp -d)
python3.10 -I -B deployment/docker/source_integrity.py verify --root .
python3.10 -I -B tools/check_hardcoding.py --root . --strict-inventory
for name in default reference; do
    python3.10 -m venv "$OUT/$name"
    p="$OUT/$name/bin/python"
    "$p" -m pip install "pip==$PIP_VERSION" "setuptools==$SETUPTOOLS_VERSION" "wheel==$WHEEL_VERSION"
    "$p" -m pip install --no-deps "torch==$PYTORCH_VERSION+cpu" --index-url https://download.pytorch.org/whl/cpu
    "$p" -m pip install -r requirements.cpu.lock
    if [[ "$name" == reference ]]; then
        "$p" -m pip install -r requirements/cpu-hf-reference.lock
    fi
    "$p" -m pip check
done
PY="$OUT/default/bin/python"
REF="$OUT/reference/bin/python"
```

## 测试收据

`tests/cpu_profiles.json` 指定所有组、使用参考环境的组及受限方法。矩阵校验解释器、包版本、执行命令、测试 ID、调用记录和结果。检查 `plan.json` 与 `summary.json`，每个模块的原始输出仍保留在各自目录。新建输出目录复跑，保留历史失败。网络隔离的矩阵之外单独运行本机回环测试。

```bash
"$PY" -I -B tools/run_cpu_matrix.py --reference-python "$REF" --output "$OUT/ci-cpu"
"$PY" -I -B tools/run_cpu_loopback.py --output "$OUT/ci-loopback"
```

回环进程只允许本机数字回环地址。每个模块完整发现后与 `loopback` 中的预期 ID 对账。调用外部地址、漏跑、重复、跳过、超时或异常都会使该步骤失败。与普通矩阵一样，CPU 版 Torch 的可用性与设备数由守卫固定为 false 和 0。检查两个目录下的 `summary.json`、命令、子进程回执和标准错误。手工单跑 unittest 可用于定位，不能代替这两步。

## 从 wheel 验证交付

生成一个随机小模型。独立 HF 预测、已安装命令和本地 HTTP 服务使用同一份权重。HTTP 检查保留流式数据、请求 ID、停止原因和关服证据。升级和回滚使用已记录 SHA-256 的完整 wheel。同一版本号的不同候选需要明确指定文件，重装后复核全部 Python 文件和 CLI。

```bash
"$PY" -I -B -m pip wheel --no-deps --no-build-isolation -w "$OUT/wheels" .
wheels=("$OUT"/wheels/*.whl)
test "${#wheels[@]}" -eq 1
WHEEL="${wheels[0]}"
sha256sum "$WHEEL" | tee "$OUT/wheel.sha256"
for p in "$PY" "$REF"; do
    "$p" -I -B -m pip install --no-index --no-deps --force-reinstall "$WHEEL"
    "$p" -I -B -m pip check
done
(
    cd "$OUT"
    default/bin/cascade --help
    "$PY" -I -B -m tools.make_manifest_tiny_checkpoint "$OUT/tiny"
    "$PY" -I -B "$ROOT/tools/entry_probe.py" --manifest "$OUT/tiny/manifest.json" \
      --requests "$OUT/tiny/requests.json" --cpu-expected "$OUT/tiny/hf_expected.json" \
      --wheel "$WHEEL" --out "$OUT/fixed"
    cat "$OUT/fixed/comparison.json"
)
```

回滚前在同一依赖环境保存旧 wheel 和校验清单。下面的 `OLD_SUMS` 指向旧 wheel 的 SHA-256 清单，文件名应与 `OLD_WHEEL` 的绝对路径一致。回滚后使用旧候选自己的探针。执行期间停止向该虚拟环境派发请求。

```bash
sha256sum --check "$OLD_SUMS"
"$PY" -I -B -m pip install --no-index --no-deps --force-reinstall "$OLD_WHEEL"
"$PY" -I -B -m pip check
(cd "$OUT" && default/bin/cascade --help)
```

CPU 回执只证明该解释器和工作负载的结果。托管 CI、[单卡验收](../deployment/native-practical.md)、生产准入和[开源授权](OPEN_SOURCE_READINESS.md)分别记录。

## 真实权重的 CPU 对照

`cpu_dense_reference` 默认限制单进程权重与已配置 KV 合计 128 MiB。已确认本机主存额度时，进程启动方可为一次显式单进程 CPU 清单指定正整数 `CASCADE_CPU_REFERENCE_RESIDENT_MIB`。清单和权重文件不能提升这个额度。普通 CPU 服务、Gloo PP、其他 CPU 研究入口和 Native 路径保持各自的限制。对照的执行身份记录实际额度，加载后更改额度会使清单失效。

```bash
# CPU_MANIFEST 与 REQUESTS 指向已核对的 CPU 清单和本地请求。RESIDENT_MIB 由主机操作者给出。
CUDA_VISIBLE_DEVICES=-1 CASCADE_CPU_REFERENCE_RESIDENT_MIB="$RESIDENT_MIB" \
  "$OUT/reference/bin/cascade" run --execution-manifest "$CPU_MANIFEST" --requests "$REQUESTS" --output "$NEW_RESULT"
```

在 `cpu_dense_reference` 清单顶层显式写入 `"cpu_attention": "legacy_gather_sdpa_reference"` 可以选择现有分页写读和 PyTorch SDPA。run、serve 及 benchmark 应使用同一份清单并核对实际身份和执行回执。省略时沿用原默认，默认路径的实测资格需单独取得。

原动态用例的每请求分块长度为 15，同一步所有请求合计最多处理 24 词。为精确重放，可在 CPU 清单的 `limits` 中设置 `max_work_item_tokens` 与 `max_context_tokens`，分别对应数值用例的 `max_batch_tokens` 与每请求上下文上限。两者均须为正整数。检查回执中的 `effective_limits` 及每步实际 token 数。省略时保留原调度行为。Native 仍使用独立的 `native` 预算。

当权重与 KV 合计超过 128 MiB 时，Linux 主机和已知 cgroup 的可用空间还需达到合计值的两倍，给文件映射和临时计算留出余量。此检查在分配前执行，不能替代主机的内存隔离与峰值监控。该入口只用于 CPU 对照，输出资格保持 `cpu_reference_only`。
