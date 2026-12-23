# D1: local Dense resource and drain acceptance

This test addresses one process serving a standard Dense checkpoint through the
manifest entry. It does not qualify MoE, CPU-offloaded/tiered KV, shared prefixes,
QSA, another process/rank, or the numerical accuracy of the model against HF.
The reference is the same loaded service serving each prompt in isolation, not HF.
CPU and CUDA have separate outcomes; there is no simulated GPU pass.

## What runs

Use a frozen entry manifest for the checkpoint and device under test, and a
JSON workload using `cascade.d3.workload.v1`. Supply at least two requests with
different prompt lengths, at least three output tokens each, a unique first
prompt, and enough distinct visible tokens to cross a KV page. All prompts
must be within the model vocabulary and context limit. The manifest's batch
and queue budgets must admit all requests. Example for page size 16:

```json
{"schema":"cascade.d3.workload.v1","requests":[
  {"id":"cancel","input_ids":[2,3,4],"max_new_tokens":4},
  {"id":"cross","input_ids":[2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18],"max_new_tokens":4}
]}
```

Run from the clean candidate checkout with its tested Python environment.
Give each run a new output path **outside the checkout**. The file is created
exclusively; previous evidence is never overwritten. The workload driver uses
a separate localhost HTTP client process. It does not install dependencies,
flush allocator caches or issue forced garbage collection.

```sh
# CPU only. 500 waves with the two-request panel finish 1,000 requests.
CUDA_VISIBLE_DEVICES=-1 python -m tools.soak_dense_release \
    --manifest "$CPU_MANIFEST" --workload "$WORKLOAD" \
    --output "$EVIDENCE/cpu-d1.ndjson" --cpu-cycles 500

# Real hardware only after the operator enables an exclusive physical GPU.
# CPU cycles cannot shorten this run. The outer watchdog also covers deadlocks.
timeout --signal=TERM --kill-after=30s 12h python -m tools.soak_dense_release \
    --manifest "$CUDA_MANIFEST" --workload "$WORKLOAD" \
    --output "$EVIDENCE/gpu-d1.ndjson" --allow-cuda
```

The service cancels one real request after it publishes its first token in every
other wave. The client issues the replacement on the cancelled stream's terminal
without waiting for surviving streams. A bounded arrival barrier outside the
service lock gives the replacement time to submit; no scheduler step, request
result or KV operation is fabricated. The run must observe a surviving original
on submission, admission, and in the same actual executed work item as the
replacement. Each cut wave logs the IDs and positions. Successful
requests must match the entire isolated reference; cancelled requests must
return a proper, nonempty prefix. The server retirement ledger must match the
actual request IDs. This tests server cancellation during inference, not network
disconnect detection. Warmup fills bounded retirement and timing histories and
is excluded from formal counts. Both mixed lengths and crossed pages must be
observed at execution, not just specified in the workload.

## Evidence and rejection rules

Read each NDJSON record, including failure records. A timeout, nonzero exit,
truncated file, absent final record or missing prerequisites is **not** a pass.
CPU formal runs emit a comparable drain every 100 waves and at completion; the
only successful CPU status is `CPU_LIFECYCLE_ONLY`. Repeated CPU samples can
still fail the frozen RSS growth test. Retain any failures even if another
length or environment produces a different result.

The CUDA test runs for at least 8 hours and finishes at least 1,000 requests.
It requires a clean frozen checkout; manifest, checkpoint and plan hashes;
a real streamed GPU runtime; whole-device UUID/SM/physical capacity; and
matching in-process per-drain observations. Initial, hourly and final drains
must exist (no interval > 3,660 s). Resource owners, KV pages/references, fences,
pending appends and transfers must all be drained. Failure, quarantine or an
unaccounted request rejects acceptance. For RSS and (on CUDA) active CUDA
bytes, a rise above max(64 MiB, 5% of initial), or a strictly increasing
sequence of at least four comparable drains, fails. A pass for a finite panel
does not establish boundedness for every possible workload. Redaction or
offline reconstruction of selected JSON fields does not reproduce a GPU pass.

Rank plan estimates, configured persistent pools, observed current resource
owners, allocated/reserved Torch peaks, and whole-card used bytes are distinct:
Torch peaks are process allocator peaks; CUDA-visible used bytes include other
processes. RSS includes pinned host memory already. Never add pinned memory
twice or describe these quantities as measured physical PCIe traffic.
