# Explicit single-GPU Dense manifest: CPU development receipt (not a CUDA qualification)

Base `8c49255cae8d4d01153f8ff9a535a963a0fc388d`, B1/B2 code `202e9c5e64b4b38605c3f24a220c58981c7750d3`. Profiles and integrity manifests are integrated by the release maintainer. Neither a tiny checkpoint nor static SM89 resolution grants Native CUDA production approval.

| Gate | Reproduction | Observed |
|---|---|---|
| B1, actual V1/V2 checkpoint maps | guarded `test_manifest_model_mapping` | 8 tests, no errors/failures/skips/guard violations: identical executor and runtime on standard vs previously unlisted/differently named Dense physical weights; 3 ragged rows × 3 tokens match independent HF per request. Two explicit SM89 Native plans compared *statically*. Missing K, wrong K shape, wrong RoPE type/scaling, conflicting architecture/QK norm refused. Old 8B qualification refuses this tiny checkpoint. |
| B2, same executable | guarded `test_unified_entry_manifest` | 4 tests, no errors/failures/skips/guard violations. Identity, generated IDs and real provider receipts compared across two entry commands. Unknown backend, changed checkpoint/manifest, over-limit requests refused. |
| B2, real localhost | `python -m unittest -v tests.test_unified_entry_loopback` separately | 1 test passed. Concurrent HTTP completions from the common engine, observed multirow work, 400 over-limit, real disconnected owner's cancellation observed and next request succeeded, KV allocation returned to zero. |
| D4, installed program | versioned guide and `python -I -m tools.verify_manifest_release_http` | Independent venv, no checkout in PYTHONPATH, real generated BF16 weights/tokenizer, offline dependency wheels, unchanged 3-row input. CLI, benchmark, HTTP had the same identity and per-row token IDs; original pre-manifest wheel could serve those same requests under its legacy HTTP command after rollback, and restored candidate was retested. |
| Original directed regressions | guarded `test_dynamic_varlen_independent`, `test_native_varlen_research`, `test_typed_dense_weights` | 5 + 6 + 5 passes, zero skips/violations. These include mocks and source checks, not GPU runs. |

**Measured host only:** x86_64 Linux, Python 3.10, torch 2.4.1+cu121 used with CUDA hidden, Transformers 4.45.2. The generated independent HF rows for seed 550 were `[37,75,76]`, `[76,75,76]`, `[20,63,26]`. Neither performance nor logits on the production-size checkpoints are established by this result. No GPU was queried or used.

**Release boundaries:** see [offline install and rollback](DENSE_ENTRY_RELEASE.zh-CN.md) and [licensing status](OPEN_SOURCE_READINESS.md). No project LICENSE grant is present; a public redistribution claim or OSI-certified release is unsupported. Runtime candidate wheel and source digest must be rebuilt and frozen again after integration, without reusing these development hashes. The maintainer must perform separate HF and hardware qualification on the chosen real checkpoint.
