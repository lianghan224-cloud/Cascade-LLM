# C2: request-private, tiered sparse-selection research (CPU only)

**Not a supported public backend.** No service permission, production default,
GPU qualification, speed claim or waiver of the frozen numerical gates follows.
The grouped exact Active Tier, Quest-style and RGKV results are not interchangeable.
Legacy 'quest'/'quest_flat' remains a deprecated spelling of RGKV for compatibility.
Only the separate explicit 'quest_headmean_research' policy and scope select the
head-mean algorithm; it is not an implementation of every variant of Quest.

- Research admission: create a fresh PagedKVRuntime with sparse BF16, request-only
  reuse, GPU/CPU tier policy, positive page/recent budgets, CPU-reference scorer;
  bind TieredDenseRaggedPlan.bind_sparse(..., strategy=...). A CPU tensor factory
  runs the same actual page tables, stores, transfers and release logic on host
  tensors. Do not describe the resulting payload counts as physical PCIe traffic.
  The scope rejects public service binding, borrowed strategy identities and a
  changed scorer or budget. Public CLI flags and JSON reject the research
  policy; public KVPolicy.require_executable_supported does likewise.
  Impossible private policy combinations (e.g. GPU-only storage or zero page
  budget) are rejected before store construction. With structurally valid
  tier budgets, creating a private runtime allocates its bounded tier stores,
  but no request can enter until binding. Stats mark an unbound or bound
  private scope explicitly as not publicly qualified. Unknown modes do not
  switch to another backend.
- Prefill, including a one-token suffix, processes the full causal context.
  Decode selects separately for each request at each layer. The Quest-style
  index summarizes tokenwise head-mean keys; its relevance budget is additional
  to the mandatory recent pages. RGKV indexes keys per KV head and the recent
  pages count against its total budget. Each owner has a page receipt binding
  request ID, phase, layer, logical page, generation, data epoch, committed
  length and valid tail. Selection is checked before the first residency pin.
- Both paths use bounded page waves, not full padded batches. No new scheduler
  or model-specific batching implementation. No guarantee that a CPU-reference
  selector is efficient on CUDA; that device was not initialized.

## Reproduction (isolated checkout, CPU PyTorch 2.4.1+cu121, Transformers 4.45.2)

Set CUDA_VISIBLE_DEVICES=-1, PYTHONDONTWRITEBYTECODE=1, PYTHONPATH to the absolute
checkout, HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1. Use new output paths.

    python tools/run_cpu_file.py test_sparse_tier_requests --out /tmp/c2-operators-new
    python tools/run_cpu_file.py test_sparse_tier_hf --out /tmp/c2-quality-new
    python tools/qualify_sparse_tier_cpu.py --out /tmp/c2-raw-new
    python tools/probe_tiered_hf_intervention.py --out /tmp/c2-interventions-new.json

A passing test for the measurement harness is **not** a passing HF quality
test. The raw artifact includes the actual and independent full-HF logits,
request/phase positions and selection/migration traces. Tiny checkpoints built
on CPU, not full production checkpoints. Repeated per-position calls to an
independent full-context HF model are not compared after divergent greedy prefixes.

## CPU evidence: operator vs model quality

Two owners, unequal lengths, 16-token pages, two layers, five hot slots,
forced migration, cancellation and reuse by a third owner. Each selector
matched its own independent page scoring and independent FP64 attention
reference on all 278 owner/layer/token rows; maximum absolute output error
0.006482 (BF16 result). Both log-sum-exp and outputs are checked separately.
Quest-style: 41 materializations/45 evictions (83,968/92,160 payload bytes).
RGKV: 30/35 (61,440/71,680 bytes). Immediately after cancellation, exactly
four surviving pages, zero pins. At shutdown, zero allocated pages and pins.
Negative coverage includes stale receipt after real release/reallocation, other
owner/duplicate physical page, epoch/generation, tail, phase, algorithm,
over-budget or missing-recent selection. Failed metadata checks do not read a page.

Tiny BF16 Llama (8 owners, 4 panels, 97-token vocabulary, 32 observed Prefill
chunk output rows and 64 teacher-forced Decode rows). Full non-truncated logits,
HF greedy and ordered Top-10 as well as practical metrics are recorded. This
panel is not the full D2 panel. Neither sparse Decode configuration qualifies.

| Strategy, phase | Rows | Greedy equal | Top-5 overlap | Min cosine | Mean KL (nat) | .05/.05 | Ordered Top-10 (both tie rules) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Either, exact Prefill | 32 | 32 | .99375 | .999988 | 6.10e-8 | 32 | 27 |
| Quest-style, Decode | 64 | 60 | .884375 | .983701 | 7.06e-5 | 60 | 0 |
| RGKV, Decode | 64 | 50 | .815625 | .963558 | 2.27e-4 | 23 | 0 |

## Exact Tiered: isolate the 33-row historical Top-10 failure

CPU tiny fixture only. Old singleton and grouped/chunked Tiered produce the same
33 final vocabulary rows; both fail the same strict gate. The diagnostic retains
that baseline and independently changes two factors in process-local probes,
never changing the algorithm or fixture used for qualification.

| Fixture RoPE buffer dtype matched | Same-operands full CPU SDPA substitution | Non-bitwise rows | Torch ordered Top-10 mismatches | Stable token-ID Top-10 mismatches |
|---|---|---:|---:|---:|
| No | No (actual Tiered) | 27 | 4 | 6 |
| Yes | No | 27 | 4 | 6 |
| No | Yes | 1 | 0 | 0 |
| Yes | Yes | 0 | 0 | 0 |

HF construction in this fixture uses Module.to(bfloat16), rounding the second
inverse frequency to 0.010009765625; the BF16 executor builds its rotary buffer
in FP32 at 0.009999999776482582. Input layer normalization plus raw Q, K and V
projections agree bitwise at layer 0 on all five surviving requests. Three have
a first measured difference at post-RoPE Q/K; matching the buffer removes every
such layer-0 operand difference. On identical operands, page-wise Tiered vs full
CPU SDPA have distinct attention outputs. Keeping the measured Tiered leaf and
matching the buffer does not remove the Top-10 failures; replacing the leaf
removes them for this panel. The two interventions together remove all observed
full-vocabulary differences. This does not prove either leaf wrong vs real
arithmetic or justify replacing bounded streaming by dense SDPA. Neither the
strict baseline failure nor this fixture-specific attribution may be lifted to
other models, RoPE variants, loaders, GPUs, or production acceptance.
