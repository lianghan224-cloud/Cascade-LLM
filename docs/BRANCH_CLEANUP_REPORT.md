> Publication copy: machine-specific paths are anonymized; exact original evidence remains private.

# Local branch cleanup

Before state: `<private-cleanup-evidence>/logs/main-branches.stdout`, main-worktrees.stdout and main-refs.stdout. Git objects/refs are also inside main-complete-before.tar.

Removed exactly one local branch: framework-v0. `git merge-base --is-ancestor framework-v0 HEAD` returned 0; no worktree occupied it; `git branch -d framework-v0` returned 0. Exact command/PID/stdout/stderr are in BRANCH_ACTION.json and logs/branch-delete.*.

Kept work/cascade-maintenance (current), work/b1-r2-single-page-review (occupied C3), every remote-tracking ref, and all commits. No force deletion, new branch, worktree, checkout, reset, stash, commit or push. The deleted local ref can be recreated at 2f8ed329fda4af2db324921b8bd359e91e5f3837 if needed; that operation was not performed.
