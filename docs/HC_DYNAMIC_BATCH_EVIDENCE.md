# Dynamic batching: scope, reproduction and exclusions (HC07–11)

This is an implementation/CPU review, **not** a GPU qualification. It does not change the selected attention implementation, release eligibility, or the HF tolerances.

| Item | Independently checkable change | What is not established |
|---|---|---|
| 07 | The new varlen binding consumes the declared geometry, budgets, page size and operator contract; the fixed B2/B4/2K and original Llama checks live in the legacy recipe module. New widths 6, 11, 13 still bind with the old recipe poisoned. Plan-only with installed Llama 8B, Qwen3 8B and OLMoE headers returned plans at widths 6, 11, 13 respectively without CUDA queries. | A metadata plan does not execute the checkpoint. Nothing authorizes an unverified width/device/model for release. |
| 08 | Actual tiny BF16 CPU model through the scheduler: 6 active, up to 4 requests per step, 15 per row, 24 total tokens. A 16-token prompt splits 15+1; join, normal finish, cancel and replacement are recorded. Same scheduler exercised actual selected Decode widths 1→3→5→9→4→1. | A scheduler width, CPU call counter or mocked varlen leaf is not a physical fused CUDA call. N=5 single-call Decode requires device evidence. |
| 09 | The scheduled constructor always emits one authoritative homogeneous WorkItemMeta. The packed adapter checks request identity, generation, lengths and layer; it rejects missing/replaced metadata and stale actual positions. New public manifest→actual service→attention has three real steps in the controlled fixture: Prefill/Decode/Decode; generated IDs match the independent HF oracle. | Greedy equivalence on this tiny example is not full-logit HF qualification. The check protects ordinary tensor/metadata use, not malicious writes through storage aliases or concurrent mutation. |
| 10 | The packer requires explicit dimensions, page size, length and workspace, separately from the old four-argument Lookup and legacy defaults. CPU indexes/K/V compare against logical reference for 16 widths × three head geometries × two page sizes; over-budget and context overrun reject. Torch storage live-set observed during CPU packing: 22,272 new bytes against a 115,584-byte bound for the specific 11-row fixture. | This is not process RSS, CUDA allocator peak or hardware bandwidth. The Native packed leaf intentionally gathers KV. |
| 11 | The direct FA2 path passes original pool storage and actual page tables to each singleton-row leaf. N scheduled rows are N singleton operator calls, not one fused N-row operation. Negative ABI/layout/budget checks in test_flash2_physical_domain remain active. | CPU capture cannot prove physical GPU reads, backend-internal copies, or HF equivalence. No production qualification. |

## Constructors and evidence
Use `ContinuousBatchScheduler.scheduled(...)` for new services. It does not accept a phase override. The historical unqualified constructor and `.legacy(...)` remain for existing callers: in a mixed unbound schedule their emitted work-item order is preserved. Neither may weaken a bound provider's restrictions. Low-level legacy replay must call `RaggedBatchKVCache.legacy(...)` explicitly. A one-token remaining prompt is Prefill, not Decode. Do not infer phase from tensor shape. The private `TinyQwen3MoeReference` is a CPU reference/replay helper, not a logical route to the public service.

The strict runner constructs canonical packed positions from validated host ranges once per work item. On a device the actual position tensor must remain the bound object and version; no per-layer readback or synchronization is added for validation. CPU low-level callers can provide an independent Long tensor; it must equal the expected absolute positions. In the regression (three prior tokens then Decode), correct position 3 returns [3.75]×4; stale position 1 used to return [1.5]×4 with a completed event, and now rejects before attention dispatch.

From the checkout and its existing Python environment (no installation required):
```sh
export CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1
python tools/run_cpu_file.py test_hc_ragged_contract --out /tmp/hc-cpu
python tools/run_cpu_file.py test_dynamic_varlen_route_independent --out /tmp/hc-route
python tools/run_cpu_file.py test_flash2_physical_domain --out /tmp/hc-direct
```
Each guarded isolated run emits result.json with IDs/failures/errors/skips and production-calls.json with observed code lines. Capture stdout for HC08_WORK_ITEMS and HC10_CPU_PACK_PEAK. Physical allocation/ABI/fence and HF logits require a separately authorized device run; preserve their NOT_RUN status until that run.
