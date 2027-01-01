# Native 执行与验收分支的架构检查

## 复核范围

以 `ba8409c` 的 935 个位置指纹、967 次命中为起点，逐项比对候选和已交付冻结版本。使用仓库原有 `tools/check_hardcoding.py`，保留全部规则。对保留的表达式，清单按路径、消费函数、规则和摘要给出逐条理由与回归测试 ID。测试 ID 是复核入口。分支运行覆盖仍须看各次测试收据和实际算子证据。

最初的静态命中包含真实错误。已用反例确认等价身份能绕过未实现的投影偏置拒绝，缺少存储边界的页复制也能进入后端。两处均已在调用前拒绝，见 `tests.test_maturity_evidence`。CPU 面板按注册执行器解析，写入器探针增加实际单卡绑定校验。移除失效分支后重新查看新增指纹。不得用被删除的旧记录为新条件抵扣。

## 收回的 32 个计数

| 消费处 | 收回 | 旧判断及接替它的验证 |
| --- | ---: | --- |
| `adapter.LlamaModelAdapter.build_geometry` | 2 | 移出型号与架构字符串分支。注册身份与家族声明共同校验。未知身份、模型与架构冲突仍拒绝。 |
| `NativeVarlenResearchBackend.validate_profile`、`NativeVarlenResearchPlan.verify_registry`、`_Scope.checked` | 4 | 旧版将唯一 Varlen 名称用于策略、注册实例、Decode 与作用域。所选计划绑定实际提供者、几何、两阶段和资源边界。 |
| `batch_schedule_compat._project_batch_capability` | 4 | 取消对名称列表和重复 Prefill 名称的直接推断。入口校验计划与执行能力、配置和已选注册实例，测试含等能力的新提供者。 |
| 三个缓存 `append_only` | 3 | 旧版由 `past == 0` 或 `token_count > 1` 推断阶段。有 WorkItem 的 Request 与 ragged 路径按显式阶段处理，保留 Q=1 的 Prefill。无调度的 fixed、无元数据的 Request 和显式 legacy ragged 合用 `_legacy_phase`，只有允许无阶段调用的后端可继续推断。见 `tests.test_hc_ragged_contract.HardcodeRaggedTest.test_legacy_constructor_replays_old_mixed_step_without_weakening_scheduled`。 |
| `Llama31DecodeExecutor._linear` | 2 | 旧版多请求开关和原始形状表达式已不在该函数。逐请求实际分段和紧凑行数校验见 `test_practical_compute`。 |
| `model_families` | 3 | 两个执行器工厂和家族表进入显式的数学声明，包含归一化、几何和绑定检查。 |
| Qwen3 Adapter 与执行器 | 2 | 两次对字面型号的限制替换为可信家族契约。外部注册不豁免 QK Norm、权重和头宽校验。 |
| `resource_accounting.validate_soak` | 1 | 3,660 秒排空间隔移入共享的时窗校验，保留 8 小时和 1,000 次完成请求。 |
| `d3_score.inspect_diag` | 8 | 保留一个原位置的宽度核验，删除另一次重复。记录长度、事件、角色、提交数、物理宽度及宽度序列改由路由与逐层操作数核对。逐请求 SDPA 和打包 Decode 证据分开。 |
| `ActualCapture.attach.finish` | 1 | 旧版对每个输入分段都要求末行。当前按实际应出词的所有者恢复原输出行。全行诊断单独验收。 |
| `release_d2_routes.validate_routes` | 2 | 旧版仅允许打包实现。按显式提供者、阶段、事件和物理调用尾部核对，未指定时保留旧版约束。 |

32 次中有 31 个指纹完全退役，另一个计数由 2 收到 1。在 Linux Python 3.10 上按同一规则从 `ba8409c`、`f277da2`、`14f3010` 逐个还原旧表达式。首轮的 153 个新增位置中，安装端的 1 条 SSE 完成计数检查移到公共解析器，连同请求身份、顺序和结束原因一起复验。后续增加 4 条检查，最终相对基线保留 156 个新增位置。当前合计 1,060 个指纹和 1,091 次计数。计数随分支变化，复核依据是具体表达式与行为。

## 复验

```sh
python -I -B tools/check_hardcoding.py --root . --strict-inventory
python -B -m unittest tests.test_hardcoding_audit -v
```

固定模型面板、检测阈值、旧配方和真实张量 ABI 的条件只对各自的消费者有效。架构检查无法给设备、模型、生产服务或新提供者授予运行资格。
