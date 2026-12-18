# Numerical accuracy and qualification

For the V3 BF16 experiment, compare each full-vocabulary row to the frozen
HF reference using `abs(x-r) <= 0.05 + 0.05*abs(r)` and ordered Top-10,
plus the recorded greedy and any fixture-specific EOS, total-variation and
log-probability checks. Compare against isolated B1 bitwise where required.
Maximum absolute error by itself is not an acceptance gate. The [status table](STATUS.md)
identifies the tested checkpoint, shape and V3 source inventory.

| Classification | Evidence and limits |
|---|---|
| A: within-gate floating point differences | The verified V3 Native fixtures passed. Qwen short rows can differ from HF by up to 0.0625 in absolute value while passing the combined tolerance and Top-10; they all matched B1 bitwise. |
| B: numerically incompatible path | Historical Llama Generic agreed with independent high-precision attention replay, but not the strict HF end-to-end gate. Qwen Generic also failed strict HF acceptance; a CPU one-ULP RoPE-frequency witness explains some local differences, not the entire GPU error. Do not infer a universal root cause. |
| C: semantic, layout, lifecycle or ABI defect | Incorrect KV/position mapping or an invalid V dtype is not a rounding difference. The public Host/Device ABI checks K and V separately; this does not certify all execution shapes. |

Do not merge these statuses across providers. Native results do not fix Generic.
The failure cases, diagnostic tools and original numerical contract are
retained. See [historical diagnosis](NUMERICAL_DIAGNOSIS_2026-12-04.md),
[KV numerical contract](KV_NUMERICAL_CONTRACT_V2.md) and
[verification queue](VALIDATION_QUEUE.md) for reproduction and outstanding work.

## Evidence boundary by capture

- **Llama attention diagnostic, not end-to-end acceptance:** layer 0, BF16,
  Prefill IDs `[128000, 9906]` followed by Decode `[11]`. Initial and
  paged K/V were elementwise equal. With identical rotated Q/K/V, the
  production provider and an explicit FP32 replay each differed from HF
  by up to 0.000244140625; page-local SDPA matched this local fixture.
  Restoring all-layer HF attention activations passed a diagnostic comparator;
  it did not qualify the production path. See the [fixed input and layer
  observations](NUMERICAL_DIAGNOSIS_2026-12-04.md).
- **Qwen and Llama are not the same witness.** The Qwen host-built
  FP32 rotary-frequency witness described above explains specific local
  rounding only; it does not establish the first GPU divergence. A reported
  33-token counterexample has no attributable capture/revision in this
  public checkout. Its precise route, input IDs and first failing comparison
  are **UNKNOWN here**. Synthetic length-33 page/metadata tests are not its
  reproduction. Do not infer another route failed or relax acceptance.
- **Gather and pool handling:** a Gather Prefill pass is neither a Decode
  pass nor proof every position is visible. Keep the explicit phase
  and provider identity. Host and device Decode reject a single mismatched
  K or V pool dtype (see `tests/test_native_profile_admission.py`, method
  `test_both_abis_reject_wrong_k_or_v_dtype_without_device_assert`).
  This is an ABI contract independent of floating-point comparisons.
