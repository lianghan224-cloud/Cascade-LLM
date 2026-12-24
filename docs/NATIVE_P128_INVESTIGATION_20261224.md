# Native research candidate: not production-qualified

Origin: sealed A 0d182d3be079d113db3976fa16cf07a440d533c9; requestwise RMSNorm fix 65514f3ab59c0f37c7fc3f012f766df5b21490e2. This candidate preserves the Native backend and existing frozen gates. Direct Paged is not qualified or substituted.

## Actual L40S results (Torch 2.4.1+cu121, BF16)

- Primary frozen 16+32 panels, Llama 3.1 8B and Qwen3 8B: corrected five-arm strict/practical PASS, each 384 rows. N4 vs independent N1 bitwise equal; free generation 8/8 each. Original A failed strict.
- 127/128/129-token p128 panels: STRICT_FAIL and PRACTICAL_FAIL for both models. Both N3 vs N1 and repeated N1 bitwise equal; each 383/384 Prefill rows and 9/9 Decode rows have elemental outliers. Llama Prefill/Decode max absolute differences 0.40625/0.1644287109375, Qwen 1.09375/0.34375. Causes not fully isolated. First 64-token Prefill dispatched Flash SDPA, second chunk dispatched Efficient Attention, while independent full HF reference was Flash. The first position already differs; changing the second chunk alone is not proof of repair.
- T1 original eight GPU processes completed but completion witness extraction failed; no formal performance score. Measurement-only fix retains original event before the mutable fence is cleared; actual GPU rerun NOT_RUN. CPU tests cover actual metrics confirmation with simulated events and negative identities/state.
- Independent HF prompt partition probe is diagnostic only; it never substitutes a chunked reference for the frozen full-HF qualification gate. Tiny CPU tests use official HF Llama and Qwen models with real cache, not real GPU. Full-model localizer and GPU requalification pending.

No production/default promotion. No performance improvement claim. Neither Direct Paged nor long-context/over-VRAM qualification is complete. All new actual GPU experiments remain NOT_RUN until explicitly authorized.
