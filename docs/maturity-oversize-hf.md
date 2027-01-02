# 超显存模型的独立 HF 参考

参考进程使用本地官方 Transformers、PyTorch SDPA 和 Accelerate 的 `cpu_offload`。请求文件须只含一个固定贪心请求，`eos_token_ids` 为空，`max_new_tokens` 至少为 2。模型独立执行整段提示，取提示末位的全词表预测，然后每步使用自己的上一枚贪心 token 和 KV 缓存。一次长度 3 的生成保存一行 Prefill 和两行 Decode。

受监控的启动器须先取得单卡及主存授权。以下是其内部子命令，单独传 `--allow-cuda` 无法取得授权。

```bash
python -B -m tools.practical_oversize_hf --allow-cuda \
  --manifest "$OVER_ENTRY" --requests "$OVER_REQUESTS" \
  --headers "$OVER_HEADERS" --output "$NEW_HF_DIR"
```

* 先核对 driver、UUID、PCI、SM、NVML 与 nvidia-smi。连续 BF16 张量载荷必须严格大于两种物理容量读数。主存检查覆盖授权上限、可用余量、cgroup、权重、最大分片和进程占用。显存预算覆盖最大的参数模块、KV、临时激活及安全余量。内存估计用于启动前筛查，仍需持续监控及实测峰值。
* `admission.json` 只记录加载前的检查。Accelerate 将空闲参数切换为 `meta` 后，工具从每个卸载钩子的 CPU 权重表读取实际 BF16 张量，核对名称、形状、别名和内容摘要。每一步都检查实际参数模块的执行设备、精度和调用覆盖，实卡另核对每层的 ATen Attention 调用。
* `raw.pt` 保存单个请求的提示、贪心 token、逐步输入、KV 形状、算子记录和 `[生成步数, 词表大小]` 的 BF16 行。HF 若把输出提升为 FP32，须与原始 BF16 输出头投影完全相等。`reference.json` 保存来源、设备、版本、权重、峰值及证据摘要。仅有加载回执无法复算。
* 在同一源码及依赖环境中调用 `validate(folder, manifest, requests, headers, binding=binding)` 可离线回读，返回元数据和记录列表。实卡仅输出 `SHARED` 参考。候选对齐、实用级阈值及独立复测由集成评分执行。

无卡回归使用 CPU 版 PyTorch、Transformers、Accelerate 和本地随机小权重。

```bash
CUDA_VISIBLE_DEVICES=-1 python -B -m unittest -v tests.test_maturity_oversize_hf
```

小模型从同一份 safetensors 分别重载为常驻和卸载模型，逐位比较全部保留行。直接将构造中的模型整体转为 BF16 会同时转换非持久化的 RoPE 缓冲区，测试保留这项差异作为诊断。CPU 回执仅标记 `CPU_ONLY`，不提供任何实卡资格。
