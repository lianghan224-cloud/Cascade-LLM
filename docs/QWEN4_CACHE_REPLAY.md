# PR5C: CPU route replay (Qwen4 private B1 research path)

The router receipt keeps each token's ordered raw top-k IDs and a digest of its matching weight tensor. Demand is sorted unique IDs per (model instance, step, layer), as in the current executor. This is not slot-major physical submission order: slot/token dispatch is reconstructed independently by filtering the transpose of the raw ID matrix. Unknown geometry, duplicate top-k IDs, missing layers, wrong positions/chunks, changed file hashes and changed producer identities reject.

Use an offline environment, an explicitly trusted checkpoint and non-overwriting output paths. Python module entry points from checkout root:

    export CUDA_VISIBLE_DEVICES=-1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$PWD"
    python -m tools.qwen4_cache_replay export --raw INPUT.pt --expected-sha SHA256 --producer-sha PRODUCER_SHA --checkpoint CHECKPOINT --out TRACE.json
    python -m tools.qwen4_cache_replay sweep --traces TRACE.json --out cache_sweep.csv
    python -m tools.verify_qwen4_cache_ledger TRACE.json transfers.jsonl --slots 0

For Cascade, add --report-sha with the simulator report digest (also pins head_rows); producer SHA means the runner's module fingerprint; pass --source-root with the original source checkout if the current implementation has changed. For historical HF, producer SHA means the exporter file digest; pass --exporter-file, --source-root and --historical-run with the original G3 Git checkout and its SHA256SUMS + oracle-head.txt. Both the raw digest and pinned exporter are checked. For new HF exports, an embedded producer digest is checked against --exporter-file. Old HF references predate embedded source identity. Neither receipt metadata nor an index digest alone is a fresh hash of every weight byte.

If the checked-out exporter has since changed, provide --oracle-source with the exact exporter file from the frozen producing commit; mismatches reject.

For a **new**, explicitly authorized large host-memory run only: run a single monitored reference process with Torch 2.8.0+cpu / Transformers 5.27.0. No GPU or full-vocabulary on-disk tensors. The input prompt list, train/holdout split, tokenizer version, checkpoint receipts, oracle file source and EOS/max token rules are frozen before inference.

    python -m tools.capture_qwen4_cache_oracle --checkpoint CHECKPOINT --out NEW_RAW_DIR
    python -m tools.analyze_qwen4_cache_corpus --oracle-dir NEW_RAW_DIR --checkpoint CHECKPOINT --out NEW_RESULTS_DIR

Report cold new instances (including first fixed-weight fill), subsequent decode steps of that request, repeat of an identical request and chronological cross-request cache (hypothetical persistent model instance) separately. No continuation from a prompt may be used as an independent holdout. Cache capacities are identical upper bounds and actual allocated bytes are reported. Global uses (layer,expert) keys, per-layer uses floor(total/layers) plus the remainder in increasing layer order. Fixed alternatives keep the complete output head, a prefix of its existing chunks (4096 rows in canonical HF counterfactuals, actual recorded head_rows for Cascade), or first fitting whole groups in declared execution order (including final mixer). No new executor implementation of those counterfactuals is implied.

Modeled payload includes routed experts, common weights and head: exclude invariant embedding/PLE/control transfers for these differences. Each expert miss is one packed H2D submission; cache fill has three D2D copies. Fixed groups first load to final storage once; no prefetch or speculative fill is assumed. Physical PCIe bytes, bus timing, observed extra GPU memory and speed are **not measured**. A reduction in modeled traffic does not qualify a kernel, alter the default or demonstrate higher TPS. Tiny, historical prefix, short verified 2+1 and new independent CPU oracle evidence are distinct classes.

### Optional private B1 dispatch packing (research, not a production capability)

`--pack-dispatch-indices` changes only how the existing Qwen4 streaming binding
moves the two integer selectors. The default remains off; it does not enable or
alter expert caching or LM-head residency. It is valid alongside an explicit
`--resident-head-tiles N`. Both switches are private runner options.

For a layer of Q tokens with K selected experts/token, the existing blocking
router-ID readback (8 Q K logical bytes) still occurs on the compute stream.
After it completes, sorted expert groups partition the original slot-major,
then token-major pairs. One nonblocking compute-stream copy submits a contiguous
16 Q K byte payload rather than two per expert group, with the same total bytes.
The original expert gate/up/down operations and index-add order are unchanged.
A fixed 16 Qmax K byte pinned buffer and same-size device buffer are budgeted,
plus a separate conservative CPU scratch allowance (not measured RSS).
No new CUDA host wait or staging-slot reuse is introduced. An unknown enqueue
or consumer failure quarantines the binding; it does not silently complete,
retry a step, switch dispatch strategy, or reuse live storage.

In the CPU simulator the legacy transfers alias CPU tensors; the packed path
executes an actual CPU-to-CPU copy into separate simulated device storage.
Its `dispatch_indices_packed` ledger group counts submitted payload only in
the appropriate domain. These counters are not physical PCIe bytes or evidence
of a speedup. GPU parity, GPU resource lifetime and timings require a card.
