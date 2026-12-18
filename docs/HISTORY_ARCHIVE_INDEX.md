> Publication copy: machine-specific paths are anonymized; exact original evidence remains private.

# External historical evidence index

Archive root: `<private-cleanup-evidence>/archived-generated`.
Full restorable repository: `<private-cleanup-evidence>/main-complete-before.tar`.

Reports and first failures were moved, not destroyed. Original relative paths below map to the archive root. Raw content is not included in the Docker image. Transfer this evidence archive separately for forensic review.

| Original tree | Files | Location |
|---|---:|---|
| reports | 1243 | `<private-cleanup-evidence>/archived-generated/reports` |
| build | 251 | `<private-cleanup-evidence>/archived-generated/build` |
| cascade_llm.egg-info | 6 | `<private-cleanup-evidence>/archived-generated/cascade_llm.egg-info` |
| tests/__pycache__ | 128 | `<private-cleanup-evidence>/archived-generated/tests/__pycache__` |
| tests/numerical/__pycache__ | 3 | `<private-cleanup-evidence>/archived-generated/tests/numerical/__pycache__` |
| tests/contract/__pycache__ | 2 | `<private-cleanup-evidence>/archived-generated/tests/contract/__pycache__` |
| tools/__pycache__ | 78 | `<private-cleanup-evidence>/archived-generated/tools/__pycache__` |
| layer_streaming/__pycache__ | 74 | `<private-cleanup-evidence>/archived-generated/layer_streaming/__pycache__` |
| layer_streaming/numerical_contracts/__pycache__ | 3 | `<private-cleanup-evidence>/archived-generated/layer_streaming/numerical_contracts/__pycache__` |
| layer_streaming/kv/__pycache__ | 31 | `<private-cleanup-evidence>/archived-generated/layer_streaming/kv/__pycache__` |
| layer_streaming/kv/selection/__pycache__ | 12 | `<private-cleanup-evidence>/archived-generated/layer_streaming/kv/selection/__pycache__` |
| layer_streaming/kv/reuse/__pycache__ | 6 | `<private-cleanup-evidence>/archived-generated/layer_streaming/kv/reuse/__pycache__` |
| layer_streaming/kv/stores/__pycache__ | 9 | `<private-cleanup-evidence>/archived-generated/layer_streaming/kv/stores/__pycache__` |
| layer_streaming/experimental/__pycache__ | 2 | `<private-cleanup-evidence>/archived-generated/layer_streaming/experimental/__pycache__` |
| layer_streaming/hardware/__pycache__ | 8 | `<private-cleanup-evidence>/archived-generated/layer_streaming/hardware/__pycache__` |
| layer_streaming/moe/__pycache__ | 14 | `<private-cleanup-evidence>/archived-generated/layer_streaming/moe/__pycache__` |
| layer_streaming/providers/__pycache__ | 3 | `<private-cleanup-evidence>/archived-generated/layer_streaming/providers/__pycache__` |
| layer_streaming/providers/sm80/__pycache__ | 2 | `<private-cleanup-evidence>/archived-generated/layer_streaming/providers/sm80/__pycache__` |
| layer_streaming/providers/sm86/__pycache__ | 2 | `<private-cleanup-evidence>/archived-generated/layer_streaming/providers/sm86/__pycache__` |
| layer_streaming/providers/generic_cuda/__pycache__ | 6 | `<private-cleanup-evidence>/archived-generated/layer_streaming/providers/generic_cuda/__pycache__` |
| layer_streaming/providers/sm89/__pycache__ | 2 | `<private-cleanup-evidence>/archived-generated/layer_streaming/providers/sm89/__pycache__` |
| layer_streaming/providers/sm90/__pycache__ | 2 | `<private-cleanup-evidence>/archived-generated/layer_streaming/providers/sm90/__pycache__` |
| layer_streaming/providers/cutlass/__pycache__ | 3 | `<private-cleanup-evidence>/archived-generated/layer_streaming/providers/cutlass/__pycache__` |
| layer_streaming/attention/__pycache__ | 1 | `<private-cleanup-evidence>/archived-generated/layer_streaming/attention/__pycache__` |
| layer_streaming/attention/paged/__pycache__ | 10 | `<private-cleanup-evidence>/archived-generated/layer_streaming/attention/paged/__pycache__` |

All per-file hashes: `<private-cleanup-evidence>/ARCHIVED_GENERATED.json`. Backup tar hashes and full member verification: `<private-cleanup-evidence>/BACKUP_VERIFICATION.json`.

Dated documents retain their original descriptions and may refer to the original reports/ paths. Resolve those paths through the archive map; they are not current execution instructions.

## Historical material retired from the current tree

The links below are pinned to the pre-V3 publication commit. They keep the
original findings and recovery path without presenting the dated files as
current instructions. No raw result or Git history was removed.

- [docs/BRANCH_CLEANUP_REPORT.md](https://github.com/lianghan224-cloud/Cascade-LLM/blob/de6e690cd1e0283d6ced6470601dd3bd7913ddc5/docs/BRANCH_CLEANUP_REPORT.md): Historical local ref cleanup; not a record of current remote ref changes.
- [docs/CASCADE_CURRENT_STATE_FOR_GPT_REVIEW_2026-12-02.md](https://github.com/lianghan224-cloud/Cascade-LLM/blob/de6e690cd1e0283d6ced6470601dd3bd7913ddc5/docs/CASCADE_CURRENT_STATE_FOR_GPT_REVIEW_2026-12-02.md): Pre-V3 review handoff and workstation notes; current entry point is [Status](STATUS.md).
- [docs/CASCADE_STAGE_REPORT_2026-11-15.md](https://github.com/lianghan224-cloud/Cascade-LLM/blob/de6e690cd1e0283d6ced6470601dd3bd7913ddc5/docs/CASCADE_STAGE_REPORT_2026-11-15.md): Prior milestone and environment-specific test results; not current qualification.
- [tools/build_kv_current_mechanism_report.py](https://github.com/lianghan224-cloud/Cascade-LLM/blob/de6e690cd1e0283d6ced6470601dd3bd7913ddc5/tools/build_kv_current_mechanism_report.py): Dated report renderer using out-of-tree August 2026 JSON and a fixed checkpoint config; no maintained caller found. The original renderer remains available for archive replay.

- [Original C4 response ledger](https://github.com/lianghan224-cloud/Cascade-LLM/blob/a094b2733974e2274bec3719a6be8efffd8b70e0/docs/C4_FINDING_RESPONSE.md): merged in full into [behavioral fixes](BUGFIX_REPORT.md#response-to-the-original-c4-findings), including outstanding observations. This is not an independent re-signature.

- [Historical PA-2/R2 handoff](https://github.com/lianghan224-cloud/Cascade-LLM/blob/a094b2733974e2274bec3719a6be8efffd8b70e0/PA2-CANDIDATE.md): source-only review; the [original candidate code](https://github.com/lianghan224-cloud/Cascade-LLM/tree/65bbba19bf719ca6e8d54eff8195107e286ed4a7) corresponds to a limited single-3090 20-case subset with 244 full-vocabulary comparisons. This did not qualify the R2 image, long-running service, or general configurations, and is not V3 evidence.
