# Release readiness

Original Cascade-LLM material remains under the control of its rights holders. No open-source license has been granted. See [NOTICE](../NOTICE) and the [third-party inventory](THIRD_PARTY_NOTICES.md). Visibility of this repository does not establish a general right to redistribute its contents.

## Before testing a release candidate

- Record the exact commit, tree, dependency locks, wheel and deployment hashes. Retain the previous working version and a verified recovery procedure.
- Check the hosted CPU, packaging and Docker runs. For a pull request record the head SHA and the checkout tree that actually ran. Keep skipped, simulated and device-only checks distinct.
- Build the kit from the selected tree, verify each member and install into an empty offline root. Confirm the installed metadata and notice against the same wheel.
- Verify model access, storage, device availability, budget and shutdown conditions independently. Record the model manifest, configuration, numerical thresholds and comparison inputs before the run.

## Before distributing an artifact

- Specify recipients, allowed uses and support scope. Obtain permission for any use outside the existing grants. A test receipt does not grant distribution rights.
- Check code and evaluation input provenance and preserve all applicable notices. Inspect the final diff and package contents for private material. Use a clean source snapshot for a source delivery. Do not ship development history, private verification bundles, model weights, machine-specific configuration or raw traces as part of the project wheel.
- Review the exact third-party dependencies, binaries and operating-system layers for each additional artifact. Record what is excluded from the delivery.
- Reconcile test evidence against the artifact to be shipped. Repeat affected checks after a change. Record device and workload limits, known failures, recovery instructions and the destination of the release. See [CPU verification](native-cpu-verification.md) and [hardware validation](../deployment/native-practical.md).
