# Open-source Release Readiness

## Completed repository hygiene

- Runtime source, tests, tools, Docker definitions, dependency lock, and
  reviewed technical documentation are kept in the repository.
- Model checkpoints, virtual environments, compiled providers, credentials,
  local configuration, raw reports, traces, and real-result payloads are
  ignored.
- Maintainer-only agent instructions, internal handoff material, machine
  migration notes, and absolute-path documents have been removed.
- Public contribution, security, architecture, status, and documentation-index
  pages are present.

## Required before publishing

- [ ] The copyright holder selects an open-source license and adds `LICENSE`.
- [ ] The repository owner confirms the third-party notices and all included
      source provenance are complete.
- [ ] A maintainer reviews the staged diff for tokens, private prompts, model
      paths, host identifiers, and generated binaries.
- [x] The pull request workflow reads the checked-in CPU profile inventory and runs loopback tests separately.
- [ ] A maintainer checks hosted CI receipts for the exact release tree. See [offline verification](native-cpu-verification.md).
- [ ] Before a production release, complete the [device and workload gates](../deployment/native-practical.md) on the target hardware. The execution manifest currently rejects production intent.
- [ ] The project owner decides the public support and release-version policy.

Until the first item is complete, the repository is prepared for review but is
not licensed for public redistribution.
