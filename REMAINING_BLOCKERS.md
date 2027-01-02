# Remaining blockers and qualification gaps

Current candidate: [status and verified cells](docs/STATUS.md) and [validation queue](docs/VALIDATION_QUEUE.md). The list below records the earlier **R6.8** cleanup epoch, not a blanket assertion that V3 has had no real-model or HTTP testing.

## Historical R6.8 checkpoint

1. **GPU lifecycle NOT_RUN**: current source lacks real pending-device/allocator/Event/M3 fault validation. Earlier partial GPU epochs are not transferable certification.
2. **Trusted-code stream bounds**: ready-Q is a producer declaration, not autonomous provenance discovery; provider switch-and-restore/concurrent mutation remain bounded assumptions.
3. **UNPROVEN recovery incomplete**: safely retained objects do not imply successful cleanup; some retained states have no supported recovery and require context abandonment.
4. **Real model/numerical NOT_RUN**: full per-step logits capture is not provided by the smoke CLI; historical HF strict/L2/L3 issues remain. Dense model actual-hit validation is pending.
5. **Scale/performance NOT_RUN**: long contexts, server CUDA concurrency, multi-GPU and performance need separate qualification. Active Tier append/attention remains batch1.
6. **Docker/supply chain NOT_VERIFIED**: Docker unavailable locally; no built/saved image, validated target GPU mapping, hashed wheelhouse, base digest or apt snapshot. Pinned-version availability was not proven by a build.
7. **Independent re-review pending**: C4 original PARTIALLY_VERIFIED and C5 NOT_RUN are preserved. New code/test/trace corrections have not been externally re-signed; static import SCCs are not universal import proofs.
8. **Distribution scope**. The project grants no public license to its original material. Before shipping any artifact, confirm its audience, permissions and third-party notices. See [NOTICE](NOTICE).

R6.8 stays default-off. These constraints restrict qualification; they do not justify claiming that all current source paths were executed or that CPU/Fake CUDA is hardware proof.
