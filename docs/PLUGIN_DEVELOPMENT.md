# Cascade-LLM 插件开发契约

Cascade 使用 Python entry point 发现三类插件：

```text
cascade_llm.providers
cascade_llm.model_adapters
cascade_llm.quantizers
```

入口实现位于 [plugins.py](../layer_streaming/plugins.py)。执行型命令采用 strict 加载：任一已安装插件加载失败都会拒绝运行；`doctor` 会保留错误并输出诊断报告。

## ProviderPlugin

Provider 插件必须暴露：

- 唯一名称；
- 完整 `ProviderCapability`；
- `create_provider()`；
- wheel 内精确 `.so` 路径；
- build metadata；
- 架构/ABI/layout 精确匹配的 Numerical Contract。

示例 entry point：

```toml
[project.entry-points."cascade_llm.providers"]
w8a16_sm86 = "cascade_provider.provider:create_plugin"
```

Bundle 安装器不会递归扫描共享库。它只安装 JSON 中明确列出的
`performance_qualified` 或 `production` package，并在构建 wheel 前验证 ABI 和
compiled architecture。

## ModelAdapterPlugin

插件通过 `model_types` 和可调用的 `create_adapter` 注册。普通方法工厂可用于发现模型和检查元数据。即使该方法返回内置 Dense Adapter，注册阶段也不会调用它来猜测模型的数学语义。只有显式声明逐层语义、使用受支持的 Dense 类工厂，并通过模型和权重校验后，外部模型才能使用 Manifest 执行入口。

以下示例将已兼容的标准 Llama Dense 权重注册为新别名。将入口声明加入插件自己的 `pyproject.toml`。

```toml
[project.entry-points."cascade_llm.model_adapters"]
example_dense = "example_adapter:ExampleDense"
```

在插件模块 `example_adapter.py` 中直接将类赋给 `create_adapter`。无需编写新执行器。

```python
from layer_streaming.adapter import LlamaModelAdapter
from layer_streaming.model_contracts import StandardAttentionLayer

class ExampleDense:
    name = "example_dense"
    model_types = ("example_dense",)
    architectures = ("ExampleDenseForCausalLM",)
    layer_semantics = StandardAttentionLayer("dense", "none")
    independent_attention_width = False
    create_adapter = LlamaModelAdapter
```

应用也可以在读取模型前调用 `register_model_adapter`。这项注册仅在当前 Python 进程内有效。独立启动的 CLI 和服务需要在各自环境中安装插件。插件发现结果按进程缓存，更换插件后应在新进程验证。

标准 Qwen3 Dense 等价别名应使用 `layer_streaming.qwen3.Qwen3ModelAdapter`、`StandardAttentionLayer("dense", "per_head")` 和 `independent_attention_width = True`。这两种类工厂及其兼容子类沿用对应实现的默认值。模型类型与架构名需精确匹配。未知语义、Q/K 归一化冲突、投影尺寸或权重角色不符都会阻止执行。

在全新 CPU 虚拟环境中离线安装框架和插件 wheel。将测试副本的 `config.json` 中的 `model_type`、`architectures` 改为插件的声明值，用 `python -m layer_streaming.entry_manifest digest PATH` 重新计算 `checkpoint_sha256`。按照[统一入口示例](DENSE_ENTRY_RELEASE.zh-CN.md#最短离线验收)用同一份 Manifest 检查 `run`、`benchmark` 和 `serve` 的 HTTP JSON、SSE 结果。显式选择 Gather 对照时，在 `cpu_dense_reference` Manifest 顶层设置 `"cpu_attention": "legacy_gather_sdpa_reference"`。核对实际回执中的 `adapter_origin`、`model_type`、`phase_providers` 与模型输出。外部注册不会自动开放旧式直达命令，也不授予设备资格。

CPU 参考按 Transformers 4.51.3 的 Qwen3 SDPA 因果掩码处理窗口。在 `use_sliding_window` 为 `false` 或省略时，`sliding_window` 省略取 4096，显式 `null` 可见完整因果前缀，正整数 W 使位置 q 仅可见 `q - W < k <= q` 的键。此范围同时用于整段、分块和逐词 Decode。显式启用分层滑窗或声明混合层仍会被拒绝。Native 动态计划仅接受上下文不超出有效窗口的配置。

## QuantizationPlugin

插件暴露唯一 `name` 和 `run(argv)`，负责完整转换、metadata、缓存 key 与错误回滚。Core 当前注册 `int8_per_channel`，内部复用现有 checkpoint 转换工具。

新增物理布局时，缓存 key 必须包含 Provider layout 和 ABI，禁止覆盖旧缓存。

## 资格边界

插件能够被发现不等于硬件兼容。Provider 必须依次满足：

```text
declared → compiled → smoke_passed → numerically_qualified
         → performance_qualified → production
```

只有 `performance_qualified` 或 `production` 项允许进入正式 Bundle；SM86 contract
不能用于 SM89，ABI/layout/dtype 变化也必须创建新 contract。
