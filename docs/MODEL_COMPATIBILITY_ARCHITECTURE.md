# 模型兼容架构

模型接入分为识别、权重描述、能力检查、绑定具体执行器、状态协调和配置级验收。配置识别成功不等于可运行，更不等于生产资格。

## 接入流程

1. `layer_streaming.model_registry.resolve_model` 从本地原始 JSON 精确解析 model_type、architectures 与文本子配置，返回 ModelSpec 和逐层 LayerSpec。未知、冲突的模型不推断为 Llama。插件表拒绝来源冲突。
2. `model_inspection.inspect_checkpoint` 统一报告模型身份、几何、逻辑 WeightBinding、矩阵规格与结构证据；融合专家按专家轴和 gate/up 切片，特殊视觉/MTP 权重明确排除。元数据仅验证头和索引，不读取整份权重，不宣称内容哈希或 GPU 资格。
3. 原 Dense 模型仍沿用 ExecutionPlan v1、原执行器与 MixedDtypeRuntime。SparseMoEStreamingEngine 复用权重对象、路由、专家装载与缓存，由具体语义适配器提供注意力和路由差异。Qwen3-MoE Q/K Norm 与 RoPE 沿用 Qwen3 语义，不将 OLMoE 的投影宽度归一化直接套过去。
4. 新混合状态通过原 ContinuousBatchScheduler 的显式 hybrid_binding 联合预留；详见 [混合状态与配置级准入](HYBRID_STATE_QUALIFICATION.md)。旧标准 KV 路径仍用旧 ABI。资源账是逻辑预算，CPU 研究入口并非 CUDA 真实分页。
5. 新路径必须显式获得模式、真实对象身份和精确配置资格；没有生产证据就拒绝，研究/参考入口不会成为自动回退。

## 入口与报告

```bash
python -m layer_streaming.cli validate --checkpoint "$MODEL" --metadata-only --output compatibility.json
python -m layer_streaming.cli serve --checkpoint "$MODEL" --device cpu --mode single --page-size 16 --plan-only
```

两者的 model_compatibility 应使用相同模型识别、结构/权重和静态能力事实。计划输出 runtime_qualified=false 不等于错误的结构；它明确表示尚不能证明运行资格。运行、聊天、benchmark、服务各自能支持的任务应单独检查。HF 参考服务是显式独立路径，不隐藏在默认 Cascade 执行中。

## 当前边界

| 模型 | 当前候选功能 | 资格限制 |
| --- | --- | --- |
| Llama 3.1 / Qwen3 / OLMoE | 保持原执行对象、权重与计划，统一识别入口 | 历史 GPU 样本不是本版本重新 GPU 验收 |
| Qwen3-MoE | 共享专家运行时，逐头 Norm，显式 tiny CPU paged BF16 eager 参考与研究工厂 | 真 30B 与 CUDA B1/B2 未验收；32/4/128 非旧 Native 规格 |
| Qwen4-MoE 文本 | 真实 checkpoint 结构，DeltaNet/QSA/HC/PLE/MoE CPU 研究 B1，联合状态 | contiguous CPU backing，非物理分页 GPU。128-token 研究上限；B2、视觉、MTP、量化、一卡卸载未验收 |
| 其他架构 | 已知元数据或插件声明 | 必须有明确适配器、真实运行绑定和独立资格；未知拒绝 |

Qwen3-MoE tiny 参考（只接受小型 fixture，不用于真实 30B 的完整加载）：

```bash
python -m layer_streaming.moe.research --checkpoint TINY_DIR --tokens 1 2 --decode 3 4
```

CPU eager BF16 路径是显式研究参考，不修改原 Generic/Native Attention。不能将 B2 CPU 数值符合等同 GPU batching 或 PCIe 权重复用性能。

## 新模型的最小接入清单

- 注册精确配置身份，明确配置别名和任务，防止同名插件覆盖。
- 提供源张量到逻辑角色的覆盖、几何、明确切片/共享及排除规则；权重格式不可悄悄转换。
- 复用现有执行计划、运行时、专家对象和调度器；新增数学或状态类型必须有定向独立测试。
- 统一 metadata/plan 结论，执行入口明确拒绝缺失能力或未资格配置。
- 按原数值标准与独立参考验证 Prefill、Decode、不同批宽、页/状态边界及异常释放。记录实际设备、权重内容身份、后端、精度和配置。禁止使用静态声明代替真实 GPU、资源或性能证据。

## 兼容层收敛候选（2026-12-21）

在原 N0–N6 与 PR1–PR4 候选基础上，进一步将精确模型注册、逐层语义、执行器与入口能力、
权重头检查的模型专属判断移至模型声明。通用调度、BackendPlan、KV/状态和权重传输继续复用。
模型声明只描述实现及其限制，不能自行扩大资格。安装插件是受信任的进程内代码；checkpoint
不能凭任意 Python 导入或同名冒用取得执行资格。

新增模型先声明头几何、注意力类型、FFN、Norm、RoPE、残差及持续状态，再实现已有 ModelAdapter
的权重枚举、几何、验证与执行计划契约。外部模型只能通过显式 phased 服务及实际执行器绑定
取得现有契约范围内的准入，不凭注册自动开放 run/chat/benchmark 或新数值/批宽资格。
特殊模型可有独立的权重布局、状态预算、语义算子及私有研究入口，不能把 QSA/DeltaNet 当作普通 GQA。
静态 Native 规格匹配要求非空、逐层标准头几何相符，且仍只是规格匹配，不是资格。

上述表格的 Qwen4 CPU 参考现已另有真实 CUDA 流式执行代码（N0–N6），但 GPU_NOT_RUN；B2 尚未接线。
Qwen3-MoE 30B 缺真实权重，私有 CUDA B1 代码已接线，GPU_NOT_RUN。详见
[N0–N6 验收](N0_N6_RESEARCH_ACCEPTANCE.md) 与 [BackendPlan](BACKEND_PLAN_RESEARCH.md)。
Generic 数值问题、默认后端、旧资格和所有 HF 门槛保持原状。
