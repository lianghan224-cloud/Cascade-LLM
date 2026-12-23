# Hardware, provider and release decisions (HC03-06)

An implementation being callable is not a release qualification. These scopes
use the same declaration and have distinct decisions:

| Device | Known | NVRTC paged operator / D2 probe scope | Dense Native research manifest | Production from SM alone |
|---|---|---|---|---|
| SM75 | yes | no | no | no |
| SM80, SM90 | yes | yes | no | no |
| SM86, SM89 | yes | yes | yes | no |
| unknown | no | no | no | no |

Actual geometry, dtype, budget, loaded ABI and method-specific checks still apply. No device or model is qualified by this table. New recognized devices must explicitly declare each scope. A D2 capture still needs physical device, exact binary environment and independent numerical evidence. Low-level default CUDA KV still selects Generic for legacy callers. The manifest supports CPU reference or explicit Native research only. Requesting production intent is refused before checkpoint I/O, identically across run, serve and benchmark. SM86 attention and its writer now both report compiled; neither is a model quality claim. Existing historical compatibility reports for a named legacy Linear operator are not model release receipts.

The CUTLASS loader verifies an opened artifact's digest, SASS, SONAME and ABI before exposing the implementation. It pins the FD, loaded library and resolved operator and checks these actual objects on selection and dispatch. Changing the display label is immaterial. A stale FD, substituted operator, binary receipt, library object, backend or ABI is rejected. Distinct devices and matrix layouts still require independent validation. A local build and trusted process are assumed; this is not an isolation boundary against arbitrary native code changing process memory. No new production profiles were enrolled.

The two NVRTC caches contain **loaded handles**, not just immutable PTX. Reusing one across same-SM devices is incorrect. Keys now separate process/device, architecture and ABI, and pin the driver's unique context lifetime. A cache hit, launch and unload require the owning context; a driver without cuCtxGetId explicitly refuses this path. The symbol and ABI exist in the CUDA 12.1.105 header; this is not a supported driver matrix. A different generation without prior teardown requires restart or clearing in the original live context, not silent reuse. Call close_current_modules with a concrete CUDA device **from the owning context after quiescing users** for explicit process-cache teardown. No per-request synchronization was added. A shared handle's lock orders host submission against teardown; teardown waits for GPU completion before unload; failed drain/unload quarantines the module until close succeeds. Pre-fetched handles cannot submit after close. If the owner already destroyed the original context, fail closed and restart. No background eviction.

Evidence scope: tests/test_hardcode_hardware_domains.py exercises simulated SM/entry decisions, true manifest command rejection, loaded-object drift, fake-driver context replacement, concurrent acquisition, submission, drain failure and cleanup retry. The CPU guard deliberately prohibits entry to a real CUDA launch method, so actual provider cache wiring is checked statically as well. Separate CPU-host smoke loads the two real SM80/86 compiled SASS artifacts with the GPU driver blocked; verifies exact ABI/SM/digest, reruns with alternate display name and rejects four stale bindings. Neither proves device execution. Real cross-device submission, context teardown and numerical/throughput qualification are NOT_RUN. Measure the per-call context check overhead on hardware; do not assume it is free. Roll back the isolated commits to restore the old baseline in a separate checkout; do not run the legacy cache across contexts.

### Residual SM literals: disposition (source audit, not GPU qualification)

- The direct paged FA2 adapter and aligned BF16 wrapper share one pinned third-party target (SM86), one vLLM version and Torch build set. This narrower operator ABI is intentionally **not** every NVRTC-capable SM. The registry/paired writer, declared capability and runtime device guards use the same target; SM89 is a negative case even though generic paging recognizes it.
- The legacy phased batch proof without an explicit research plan uses the fixed historical attention target. An explicit research plan supplies and verifies its own target. Do not expand frozen qualification when growing a physical domain.
- SM-named paged providers are historical, explicitly selectable implementation classes with their own tuning and writer pairing. The default registry and legacy soak CLI now consume the same declarations. Class names are **not** release authorities: a recognized SM75 does not create a named paged provider.
- The pinned legacy CUTLASS SM86 artifact identity and exact architecture of the actual ELF are deliberately separate from the broader artifact builder. Neither a display name nor a new SASS image grants production admission. Numerical corpus labels, hardware observation strings and explicit historical validation cases are not dispatch points.
