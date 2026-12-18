> Publication copy: machine-specific paths are anonymized; exact original evidence remains private.

# CPU test status

Final explicit acceptance: **344 unique tests PASS, 0 failures, 0 errors, 0 skips**. This is CPU Host/Fake CUDA evidence, not device qualification.

| Module | Tests | PID | Scope |
|---|---:|---:|---|
| test_api_contract | 5 | 1885494 | CPU/static/Host; inspect mocks |
| test_cleanup_contracts | 5 | 1885540 | CPU/static/Host; inspect mocks |
| test_numerical_contract | 2 | 1885341 | CPU/static/Host; inspect mocks |
| test_plan | 5 | 1885317 | CPU/static/Host; inspect mocks |
| test_policy_resolution | 6 | 1885412 | CPU/static/Host; inspect mocks |
| test_quantization_spec | 3 | 1885333 | CPU/static/Host; inspect mocks |
| test_run_report | 1 | 1885507 | CPU/static/Host; inspect mocks |
| test_vocab | 2 | 1885406 | CPU/static/Host; inspect mocks |
| test_dense_decode_execution | 25 | 1885602 | CPU/Fake |
| test_dense_decode_validator | 12 | 1885633 | CPU/Fake |
| test_dense_r68_lifecycle | 50 | 1885647 | CPU/Fake |
| test_dense_side_stream_contract | 13 | 1885745 | CPU/Fake |
| test_active_tier_coordinator | 99 | 1885947 | CPU/static/Host; inspect mocks |
| test_active_tier_runtime | 37 | 1885815 | CPU/static/Host; inspect mocks |
| test_gpu_hot_cache | 9 | 1886280 | CPU/static/Host; inspect mocks |
| test_kv_b21_closure | 13 | 1886299 | CPU/static/Host; inspect mocks |
| test_kv_lifecycle_hardening | 14 | 1886206 | CPU/static/Host; inspect mocks |
| test_pinned_cpu_store | 15 | 1886214 | CPU/static/Host; inspect mocks |
| test_tiered_fences | 14 | 1886168 | CPU/static/Host; inspect mocks |
| test_docker_contracts | 6 | 1890736 | CPU/static/Host; inspect mocks |
| test_portable_deployment | 8 | 1890752 | CPU/static/Host; inspect mocks |

Raw acceptance results, commands, stdout/stderr and source identities: `<private-cleanup-evidence>`.
Exact selected groups: `['verified-traced-basic', 'verified-traced-dense_fake', 'verified-traced-lifecycle', 'verified-deployment-config-final']`. FINAL_TEST_IDS.json has all unique IDs. FINAL_CPU_ACCEPTANCE.json binds each result and positive trace hash.

The function-call records are actual observed Python code entries with file/line/thread/count, including module/class initialization frames. Test-window association is not causal branch coverage for background work. Fake backend labels are not kernel launches. No complete line/branch coverage is claimed.

Intermediate failures and tool errors are preserved in ALL_CPU_ATTEMPTS.json and individual directories. Corrected-source validations are separate attempts; they are not added to the unique total. No unchanged failed GPU experiment was retried. A mistakenly requested nonexistent test_config_and_compatibility module is NOT_RUN/tool-selection-error, not a test PASS. Existing config_cli and compatibility modules were tested separately.

Explicit conditional modules were inspected separately. test_kv_metrics retains one actual CUDA Event skip; test_page_local_sdpa is GPU_REQUIRED and its two cases were skipped, not passed. Other mixed device suites have explicit skips. These partial runs are not included in the zero-skip acceptance total.

C4 constructor and same-Guard reclose gaps are corrected, public no-replay remains explicitly forced Fake admission, and current Host call traces are captured. Historical C4 PARTIALLY_VERIFIED/C5 NOT_RUN are unchanged. See the [original C4 responses](BUGFIX_REPORT.md#response-to-the-original-c4-findings).

Tests retain stable source locations. CPU layers are defined by tests/cpu_profiles.json, not forced directory moves. Unknown-side-effect/device/model/benchmark tests are excluded by default. Static full-tree test definitions are not runtime-collected test IDs.
