# Benchmarks

Use `cascade benchmark --help` for the maintained benchmark entry point. The [retired cache ablation](https://github.com/lianghan224-cloud/Cascade-LLM/blob/a094b2733974e2274bec3719a6be8efffd8b70e0/benchmarks/ablate_legacy_kv_cache.py) is available in Git history for reproducing historical comparisons, not as a current backend.

### Comparing preset-token microbenchmarks

Use `tools/benchmark.py --baseline PATH` for like-for-like comparisons. Schema 3
records the weight-shard and config digests, effective device routes and
resource policy, and hardware/software and measurement evidence. File paths
alone are not weight identities. Weight hashing is outside the measured token
intervals; run against a stable checkpoint snapshot. Missing evidence or
duplicate matching cells produce an incomparable row, not a performance ratio.
Older JSON can still be read for raw metrics but is not comparable automatically.

To vary exactly one resource dimension across the two runs, pass
`--baseline-factor gpu_resident_weight_budget_bytes`, `kv_block_size`, or
`vocab_chunk_bytes`. Other settings and the measured routing must still match.
Keep exactly one result per comparison cell in each report. Hardware evidence
binds comparison to the same GPU and reported PCIe envelope; it does not prove
identical traffic, thermals, or sustained H2D bandwidth. One repeat has
`insufficient_samples` for variability, not a stable result.
