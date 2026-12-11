# Behavioral fixes and regression evidence

| ID | Trigger / impact | Minimal correction | Focused regression |
|---|---|---|---|
| B1 | C3 completion ledger merged with main leaves old public attention counters empty, falsely hiding engine calls | metrics.as_dict projects aliases from authoritative ledger | test_cleanup_contracts.test_metrics_legacy_fields_follow_actual_ledger |
| B2 | submitted call lacks registered Fence; pending count based only on the map reports zero | count tracked unresolved operations plus untracked submitted calls; failed tracked Fences remain pending | test_submitted_without_proof_is_never_reported_completed, test_failed_fence_remains_pending_until_completion_proof, test_kv_b21_closure |
| B3 | standalone/import-qualified tests use ambient `from test_plan` and fail unless tests/ is injected into sys.path; possible module ambiguity | 37 test files use tests.* imports; tests/__init__.py owns namespace | test_run_report and relevant adapter/config/weight/parser regressions |
| B5 | Package metadata admitted Python3.8/3.9 although production uses Python3.10 union annotations | requires-python now >=3.10,<3.13; no runtime interface changes | test_python_metadata_rejects_unsupported_interpreters |
| B6 | Portable smoke accepted legal token IDs with missing/non-finite or mismatched sampled logits | require actual four greedy Top-1 records with finite values and matching output IDs | test_smoke_rejects_missing_nonfinite_and_mismatched_evidence; no full-logit claim |
| B4 | root Dockerignore omitted reports/datasets/local agent state from COPY . | exclude local evidence/model/data/agent state in the single build ignore | test_portable_deployment.test_local_evidence_cannot_enter_the_image |

Two integration defects were corrected before acceptance: mixed helper signatures/workload variables and an initial pending-count formula that omitted failed retained Fences. Their failures are preserved; no tolerance or expected resource retention was weakened.

Test-arrangement repairs: three corruption/provider fault tests now construct a valid two-token history before one-token decode. The RGKV test prefetches then evicts its selected page explicitly. Its summary assertions verify actual engine/path/status; configured provider alone is insufficient.

Docker/template corrections: quoted tmpfs as one YAML entry; image export default tag matches build; canonical locks contain concrete versions; explicit UUID/offline mounts and source hashes are required. These are CPU/static deployment checks, not image/GPU proof.

No Generic kernel math, numerical tolerance, PagePool ownership algorithm, hot-cache watermark policy or model-specific path was introduced. C3's prior fixes are documented as integrated provenance, not counted as newly discovered cleanup bugs.

## C4 test validity corrections

The constructor negative now passes the full signature and checks the token-gate message. The repeated-close test now closes the same captured Guard twice. A public Host no-replay test states its forced-admission boundary. See C4_FINDING_RESPONSE.md; these are test validity fixes, not newly discovered GPU defects.
