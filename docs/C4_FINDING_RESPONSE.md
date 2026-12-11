# Response to the original C4 findings

Original C4 report, critical gaps and matrix were read and copied unchanged into the external audit directory C4-original/. Its PARTIALLY_VERIFIED conclusion remains historical; C5 is NOT_RUN. This cleanup is not an independent re-signature.

| C4 gap | Current action and remaining scope |
|---|---|
| Constructor negative missed the body | Full eight positional arguments and a message-specific TypeError assertion now reach the real token gate. If only the signature rejects input the test fails. |
| Repeated close name did not repeat the same Guard | Test captures the actual acquired Guard, calls that same Guard.close twice after proof, checks the same Fence and one release. |
| No positive dynamic function trace / leaf file identity | Guarded runner now writes actual Python production function/line/call-count records, module __file__/SHA and test IDs. Background-thread labels identify the active test time window, not causal branch coverage. Original logs are never backfilled. |
| Public no-replay was inferred from a private seam | Added a public runtime.attend exception propagation test with explicitly forced Fake admission. This proves Host control flow under that injection, not canonical provider admission or GPU launch. |
| Static string inspection named as behavior | Renamed the helper inspection test to state its lexical source scope. It still is not dynamic proof of no indirect allocation. |
| Canonical provider versus Mock execution | Remains separate evidence. Fake provider engine labels are not real execution, even with a positive Host trace. |
| Real kernel/ABI/allocator/stream-order proof | NOT_RUN. No CUDA or Driver experiment was executed. |
| Entire transaction/cancel/publication interleaving space | PARTIAL; selected CPU rollback/close tests ran, not exhaustive branch coverage. |
| Full producer/read/event partial order | Fake and Host tests retain bounded scope; device-side proof remains NOT_RUN. |
| Metrics identities and concurrency | Completed/failed/pending Host states improved and tested; provider labels and untested concurrent sinks are not hardware facts. |

Numeric tolerances and production kernel math were not changed. New trace evidence is for the current merged source only. The externally preserved first failures remain inspectable.
