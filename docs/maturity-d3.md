# D3 逐请求 SDPA 配对测量

`native_practical_sdpa` 和 `native_varlen_research` 分别采集、分别复算。D3 比较同一配置下的 HTTP 串行准入与正常调度。C8 与新版本的跨版本比较仍由 `practical_bench` 完成。

## 采集与复算

先完成同版本、同卡、同模型的独立正确性验收。SDPA 采集必须在受监控的单卡授权进程内启动。启动器负责检查权限、独占状况与资源冲突。D3 在每个子进程加载前检查唯一可见设备，加载后交叉核验 driver、PCI、UUID、SM、整卡容量、执行计划、写入器和权重。下列命令是启动器内部调用示例，输出目录及复算文件均须不存在。

```bash
python -B -m tools.d3_benchmark suite --manifest model.json --workload workload.json \
  --allow-cuda --warmups 2 --repeats 3 --output results/d3-001
python -B -m tools.d3_benchmark score results/d3-001/{diagnostic,timing}-*.json \
  --output results/d3-001-recomputed.json
```

复算可离线进行。一次套件至少包含两份诊断与六份计时回执，每份有独立进程和至少两次预热。任一轮输出漂移、输入归属不符、缺层或缺完成事件都会阻止配对。诊断采集服务线程上的 ATen 事件，计时仅记录实际调度、逐层调用、返回的算子计数和 CUDA 完成事件。诊断耗时不计入吞吐。输入格式和统计规则见 [D3 测量说明](D3_MEASUREMENT.md)。

## 如何读结果

* `diagnostic.batch.per_layer_calls` 按步骤和层给出调度请求数、算子物理宽度、调用次数。`operator_calls` 按 Prefill 和 Decode 分别汇总所有层。
* 调度器选中 3 个请求时，逐请求 SDPA 每层做 3 次宽度 1 的 Attention。诊断核对每个请求的 Q 视图、可见 KV 长度及 SDPA 入口和叶子算子的 Q/K/V 形状。Flash 叶子内部的子调用只属于本次 SDPA。旧 Varlen Decode 要求一次宽度 3 的打包调用及相符的累积偏移。
* `scheduled_multi_request_decode` 和 `physical_multi_request_decode` 分别描述调度和算子。逐请求 SDPA 可观察到调度收益，无法据此认定一次物理多请求 Decode。保留旧硬件合批提速及超显存资格门槛。
* 受监控采集按 `SHARED` 报告，`exclusive_claim` 为假。合成回执仅测试判据。配对成功不授予模型数值、独占性能或发布资格。
