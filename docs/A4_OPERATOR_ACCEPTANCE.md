# A4: physical attention operators, not model qualification

Run from an isolated clean checkout. Freeze a matrix outside the checkout using
`python -m tools.acceptance_matrix_v1` and the target model's actual checkpoint.
Use a representative matrix for each geometry that is claimed; one checkpoint does not prove three geometries.
Record the matrix SHA-256 independently before running. Do not alter the matrix or an old result directory.
Example (shell variables point to the pinned checkout, checkpoint, and a **new** evidence directory):

```sh
export PYTHONPATH="$PWD"
python -m tools.acceptance_matrix_v1 --checkpoint "$MODEL" --target-sm sm86 \
    --max-active 6 --max-width 5 --page-size 16 --max-context 2052 --max-chunk 16 \
    --max-batch-tokens 64 --workspace-mib 1024 --include-fa2 --out "$EVIDENCE/matrix"
M="$EVIDENCE/matrix/matrix.json"
sha256sum "$M"
# Copy the frozen digest to MATRIX_SHA. Choose a separate output directory for each arm.
CUDA_VISIBLE_DEVICES=-1 python -m tools.a4_operator_capture --arm cpu-reference \
    --matrix "$M" --matrix-sha256 "$MATRIX_SHA" --out "$EVIDENCE/cpu"
```

Only when hardware experiments are separately authorized, on a dedicated card with functioning CUPTI:

```sh
# Native/Gather: exact pinned ATen/Torch 2.4.1+cu121 build; real GPU must match the frozen target.
CUDA_VISIBLE_DEVICES=0 python -m tools.a4_operator_capture --arm native --cuda-execute \
    --matrix "$M" --matrix-sha256 "$MATRIX_SHA" --out "$EVIDENCE/native-gpu"

# Direct FA2: separate pinned vLLM 0.10.1 + Torch 2.7.1+cu126 or +cu128 env, actual SM86 only.
CUDA_VISIBLE_DEVICES=0 python -m tools.a4_operator_capture --arm fa2 --cuda-execute \
    --matrix "$M" --matrix-sha256 "$MATRIX_SHA" --out "$EVIDENCE/fa2-gpu"
```

The CUDA process must be at exactly the clean revision that produced the matrix.
Wrong visible device count, SM or op ABI, missing correlated CUDA kernel events,
wrong operator counts, unexpected fallback, unconfirmed fences or incomplete cleanup fail the run.
New directories contain hashed per-case JSON. Partial runs keep completed files and a failing summary.
The native/FA2 GPU commands are implemented but **not hardware-verified** by the CPU run.

**What is compared:** deterministic nonuniform BF16 Q/K/V, an explicit absolute causal suffix,
and a CPU FP64 per-query/per-head oracle using logical tokens only. Both Prefill and the following
Decode must pass the frozen per-element 0.05/0.05 comparison. Two page owners are held, the first
real page is allocated, and physical page 0 is released for reuse (first owner's table begins 2,0
when it crosses a page). Invalid tail slots are filled with NaN. Every valid physical K/V slot
is read back after writes. Runtime page/request counts must return to zero. A second shorter
request is included when the frozen width permits it. In addition to page boundaries, test
63/64/65, 2047 through 2051 when applicable, the exact admitted context, and +1. Out-of-domain
requests are passed to the actual selected research provider's host admission function *before*
constructing the runtime. The case's physical visible length and the service's decode reservation
are different things; a successful operator test does not qualify the service at that length.

**What each arm proves:**

* CPU: actual CPU paged runtime and Torch KV writer, actual CPU Gather/SDPA, exact comparison of
  Native Decode's packed K/V and offsets, and validation of direct FA2 host-row packing/views
  with only the CUDA leaf replaced by an explicitly named CPU SDPA substitute. This does not
  execute Native Flash or the vLLM CUDA op.
* Native GPU: separate real CUDA writer probe (`append_kv_u16` device event), Gather Prefill
  (one observed SDPA per owner) and an actual packed varlen Decode (one observed ATen op).
* FA2 GPU: observed writes into the paired Torch K/V store, direct registered CUDA operator
  receiving the original strided K and V page pools, exact table/used lengths per owner, and
  one observed CUDA operator per **physical N=1** row. The diagnostic detects materialized
  BF16 tensors derived from the live page pool in host-visible Torch operations. It does not
  assert absence of all opaque allocations inside a third-party GPU kernel.
* Each CUDA attention call needs its own completed runtime CUDA fence and CUPTI-correlated device
  kernel. Per-call and whole-case allocator peaks are diagnostic **process PyTorch allocator**
  bytes, including live outputs; neither whole-board memory nor scratch-only bytes. Not a speed benchmark.

No full-model checkpoints are executed by this tool. No HF logits, HTTP scheduling, broad
geometry qualification, throughput, production support or success of any unrun GPU command is implied.
