> Publication copy: machine-specific paths are anonymized; exact original evidence remains private.

# Source reconciliation

Main baseline: work/cascade-maintenance @ 2b4a21b597ede0cab05aa60d8b5245d199cf1c10, tracked binary diff 7cf6ad2625257ade61d64219630fef9b4b94708c8087a2078dda6e4ad4bc74a9; 18 modified + 3 untracked. C3 is an independently backed-up working tree, not automatically authoritative.

All shared files were compared to the common HEAD using three-way merge. Full per-file before hashes, diffs and tentative merge text are in `<private-cleanup-evidence>/comparison/` and SOURCE_COMPARISON.json. There were 39 differing common files, 7 C3-only and 3 main-only files. The current main working tree is the only integrated/default source; C3 was not edited.

## A — straightforward merges

Readiness API plumbing, lifecycle locking/close helpers, retention fields, typed resource errors, generation/epoch checks, completion ledger, CPU tests and route reporting were ported where changes were nonconflicting. C3's seven new files (ready.py, runtime_close.py and five test modules) were retained. Main's reference/SDPA fixes, workload classifier, RGKV Tiered policy and three untracked diagnostic tools remain.

## B — semantic integration

execution.py conflicts combined authoritative workload classification with C3's bounded stream/readiness/retention path. The device-hit helper accepts main's workload and keyword-only Dense diagnostic options; the Tiered helper retains main's explicit selected-entry bridge and C3 completion ledger. metrics.py/runtime_profile.py/reporting.py now use the completed/submitted/failed ledger; the prior counter aliases no longer remain empty alongside actual calls.

Test imports use the tests package. Legacy fault fixtures with sequence_length=1 and explicit decode were corrected to real suffix contexts so they reach their intended corruption/provider seam. The RGKV migration fixture now arranges a known resident-to-cold transition instead of assuming a commit did not already evict it. Assertions retain their safety targets and numeric tolerances.

## C — retained or isolated

R6.8 GPU behavior is retained behind experimental_dense_decode=False. It is not a qualified default. C4 PARTIALLY_VERIFIED and C5 NOT_RUN remain unchanged. Original C3 source and every old failure are in the verified external backups.

The dated shared-GPU matrix runner was archived outside production: no CLI dispatch, import/config/doc caller was found, its default configuration was archived historical data, and it selected shared GPU/ignored memlock by historical flags. Existing public CLI and benchmark modules with callers/tests were preserved. No new worktree/branch or separate default runtime was created.

Actual integration actions are recorded in MERGE_ACTIONS.json; ordinary three-way success alone was not considered hardware evidence. C3-only functionality is experimental until independently GPU/model-qualified. Raw first integration failures and corrected regressions remain in the execution log directory.

## Publication projection

The remote tree is a privacy-reviewed projection of the immutable transfer snapshot.
Local AGENTS/.codex guidance, full machine inventory, private final state and raw
execution logs are not public source. Machine paths in prose are anonymized;
the CPU-only launcher derives the original model-asset prefix from the user's
home directory rather than embedding the original account path. Equality on
the original environment was checked without importing Torch or running tests.
Source/test checksum lists bind this public tree separately. The 344 historical
CPU results belong to the frozen cleanup epoch; no tests, GPU/model runs or
Docker builds were repeated for publication. CLEANUP_COMPLETE_WITH_BLOCKERS,
C4 PARTIALLY_VERIFIED and C5 NOT_RUN are unchanged.
