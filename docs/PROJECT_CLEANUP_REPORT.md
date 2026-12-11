> Publication copy: machine-specific paths are anonymized; exact original evidence remains private.

# Cleanup result — CLEANUP_COMPLETE_WITH_BLOCKERS

## Completed changes

- Inventoried 30898 observed paths (includes Git/venv state and newly integrated files during discovery). The original main backup contains 30888 regular files. Semantic/source analysis is separate from simply enumerating vendor/environment files.
- Protected both dirty trees, Git metadata/refs, untracked files and ignored evidence with complete restorable external tar archives. All members were compared with original bytes before mutation; backup identities are in BACKUP_VERIFICATION.json.
- Three-way reviewed 39 shared-file differences, integrated 7 C3-only files and preserved main-only tools and fixes. Default R6.8 Dense is now explicitly off. No second default runtime was created.
- Moved 1901 generated/evidence/cache/build files outside the repository; quarantined one dated unreferenced shared-GPU runner. Permanently destroyed files: 0. Production modules deleted: 0. Original PASS/FAIL/NOT_RUN data remains in the external archive.
- Unified six deployment definition families using seven canonical aliases (including Dockerignore); old public paths continue resolving. AST duplicate candidates were reviewed conservatively; unreferenced-by-import alone was never deletion proof.
- Fixed 6 behavioral/metadata/deployment issues (BUGFIX_REPORT.md), corrected C4 test validity defects, normalized 37 helper-import files, and established explicit CPU profiles with real Host-call traces.
- Changed/added 54 test Python files, including 8 new files. Most changes preserve IDs/behavior and qualify imports; new regressions test concrete failure conditions. Default CPU acceptance: 344 unique cases.
- Removed one safely merged, unoccupied local branch using branch -d. No force deletion or remote changes.

## Protection/recovery

Audit root: `<private-cleanup-evidence>`. Complete original main archive: `main-complete-before.tar`; C3 archive: `c3-complete-before.tar`. Binary diffs, original tracked/untracked source copies and branch/worktree refs are retained beside them. Full archive and file hashes are in the audit bundle. Extract backups into an empty recovery directory first, compare and restore selected files only; do not overwrite an active .git or use reset/clean to recover.

The main branch/HEAD are unchanged, the index remains empty, and C3 source bytes are unchanged. Git status is intentionally dirty because this task forbids automatic commits. A clean repository structure does not mean a clean Git status.

## Boundaries

No GPU, nvidia-smi, actual model inference, HF run, performance test, worker, commit or push was executed. Numeric tolerances, provider CUDA math and hot-cache policy were not changed relative to the initial main state. Docker image NOT_BUILT.

Eight remaining blockers/qualification gaps are in REMAINING_BLOCKERS.md. None is concealed by repository cleanup. GPU/model/Dense qualifications remain NOT_RUN / NOT_QUALIFIED, separately from CPU acceptance. Current support is docs/STATUS.md; dated reports are historical records.

## Evidence limitations

Whole-repository AST/import inventories are static. Core source was semantically reviewed around the merge and resource contracts; this is not a proof that every dormant model/backend/branch is correct. No deletion was inferred solely from age, size or no static importer. Four static import SCC groups remain; observed core imports succeed, and lazy/conditional cycles are not mechanically rewritten.
