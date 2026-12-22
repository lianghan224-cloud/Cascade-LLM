# Unified backend execution (research candidate)

## Contract

Model metadata and task + hardware/operator capability + explicit resource budgets
are resolved into a BackendPlan. The existing ContinuousBatchScheduler chooses
work within that plan. WorkItemMeta records phase, request IDs and row order,
starts, query lengths and state identity. The execution layer consumes the same
work-item contract, shares weight transfers where supported, and preserves
per-request KV/recurrent state. Only completed operation/fence evidence permits
state publication and output. A failed operation must not silently select another
provider or replay a submitted model step.

Separate three types of claims:

1. **Implementation capability**: exact operator ABI, dtype, geometry, page
   layout, and supported phase; continuous request-width domain, not a list of
   independently implemented batch widths.
2. **Admission**: actual token counts, context, request capacity, physical
   pages, resident/staging/temporary workspace and device budget.
3. **Qualification**: immutable tested model/checkpoint, code, runtime,
   hardware, provider, phase and numerical evidence. A plan or a CPU pass does
   not qualify the GPU. A broader implementation domain is not authorization
   to advertise all profiles as production ready.

## Standard dense and MoE attention

`NativeVarlenResearchPlan` explicitly binds the CUDA target and ordinal,
head geometry, page size and maximum work-item width/context/workspace. The
new single provider `native_flash_sdpa_decode_varlen_research` uses variable
lengths and offsets to pack visible KV tokens per request, not width-specific
kernels or whole-batch padding. The explicit Gather prefill uses a singleton
full prompt; chunked prefill / multiple simultaneous full prompts are not
qualified by this path. Current packing repeats grouped KV heads to the actual
ATen varlen operator's operand layout; it is not zero-copy direct paged attention.

The default and previous B1/B2/B4/serial profiles remain the frozen comparison
paths. The research route does not silently fall back to any of them.

Example: plan without initializing CUDA:

```sh
CUDA_VISIBLE_DEVICES=-1 python -m tools.serve_native_varlen_research \
  --research-sm sm89 --research-max-context 2050 \
  --research-max-requests 9 --research-workspace-mib 1024 -- \
  --checkpoint /path/to/checkpoint --max-active 9 --max-batch-size 7 \
  --prefill-chunk-tokens 2048 --page-count 1024 --plan-only
```

OLMoE additionally requires an explicit `--gpu-memory-budget-mib` for plan-only.
The same implementation is considered for MHA, GQA and MQA subject to true
provider/adapter constraints. Individual checkpoint claims still require HF
numerical validation. No native CUDA numerical qualification follows from
this plan-only example.

## Hybrid execution

Hybrid models keep model-specific operator semantics (QSA, DeltaNet, PLE,
expert routing) while using shared host request scheduling and per-generation
resource accounting. StateCoordinator group transactions and QSA physical page
transactions stage by request, validate budget/ownership, wait one completion
proof, and publish the group only after all members are complete. Unproved
device completion retains/quarantines owned resources.

The Qwen4 research data path executes in layer-major order, loading common
weights once per layer, then selecting the union of demanded expert weights
across requests; per-request computation can preserve prior GEMM shapes.
The final mixer and each streamed/resident output-head tile are shared across
the work item. The existing B1 route remains a reproducible comparison, not
an automatic fallback. Transfer ledger byte counts are software payloads
and must not be described as measured PCIe traffic.

## Acceptance

Run all existing guarded CPU profiles plus the independent dynamic-packing,
host scheduler, physical group, and hybrid reference cases. For production
eligibility, run an independent HF reference with frozen ATOL/RTOL 0.05/0.05,
ordered Top-10 and free greedy trajectory, across representative odd/even
batch widths, ragged lengths/page boundaries, request join/finish/cancel,
and resource-budget rejection. Capture actual operator/provider and completed
layer/weight-transfer/fence evidence, track real allocated/reserved and device
peak memory, TTFT/TPOT and throughput. Do not extrapolate exact GPU acceptance
from CPU/simulated evidence. Generic CUDA numerical qualification is separate
and has not been established by this architecture change.
