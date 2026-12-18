# Continuous batching: experimental profiles

Read the [verified scope and limitations](STATUS.md) before choosing a profile.
The ceilings below are execution bounds, not blanket numerical qualification.

### Experimental Native short two-request Decode

This opt-in Llama 3.1 8B BF16 profile is not an established deployment path.
The pre-existing single-request Native providers and framework defaults are
unchanged. On the pinned SM86 stack, use the localhost-only single-device
service's plan command before an authorized hardware run:

    python -m tools.serve_gloo_pp_cpu --checkpoint /path/to/llama-3.1-8b --mode single --device cuda --native-b2 --max-active 2 --max-batch-size 2 --prefill-chunk-tokens 64 --plan-only

The request reservation is at most 64 tokens. Prefill is always one complete
prompt through the explicit Gather provider; Decode uses the existing Native
operator for a singleton or one packed Native Flash operator for two
independent cached requests, including unequal lengths. It rejects unsupported
phases instead of retrying elsewhere. Legacy routing counts still count the
configured Prefill phase; this is not a reference or failure fallback. Existing
Gather uses PyTorch's own SDPA dispatch. K/V is copied and repeats 8 KV heads
to 32; this is not a paged zero-copy kernel or compact GQA. The per-layer 4 MiB
admission reserve is a planning bound, not a measured peak. No B4, 2K,
suffix/mixed Prefill, public listener, CUDA graph, or other model is claimed.

### Experimental Native short four-request Decode

The separately opt-in Short B4 profile extends the same Llama 3.1 8B BF16
layout. It does not replace Native B1/B2 or any default. Plan on the local
machine first; no physical device is touched by the plan:

    python -m tools.serve_gloo_pp_cpu --checkpoint /path/to/llama-3.1-8b --mode single --device cuda --native-b4-short --max-active 4 --max-batch-size 4 --prefill-chunk-tokens 64 --plan-only

The profile requires loopback, a single SM86 device, the pinned
Torch 2.4.1+cu121 Native ABI, page16 and at least 16 pages, the resident
BF16 head, and independent request-only dense exact KV. Prompts run as
singleton full Prefills through explicit Gather. Four ready Decode rows
use one packed Native Flash call with true per-row lengths. The scheduler
preselects the existing width-2 route when three rows are ready and rotates
the deferred request; a raw width-3 provider call is unsupported. Widths 1
and 2 delegate to existing Native numerics. Failed calls abort without
retry or fallback. At most two new full Prefills can run before an already
ready Decode must run; normal FIFO page admission still applies.

The per-request reservation remains 64 tokens. At four visible prefixes of
64 each, repeated packed KV, its shared row lookup and cumulative lengths
total 4,259,880 bytes per layer. The 16 MiB reserve is a planning estimate,
not a measured peak. The path copies KV; does not use direct paged Flash or
compact GQA; and does not claim longer contexts, mixed/suffix Prefill,
another model, or hardware qualification.

### Experimental Native two-request 2K Decode

This is a distinct BF16 Llama 3.1 8B opt-in, not a change to Short B2/B4,
Native B1/2K, or any global default. Preview the exact plan without loading
weights or touching CUDA:

    python -m tools.serve_gloo_pp_cpu --checkpoint /path/to/llama-3.1-8b --mode single --device cuda --native-b2-2k --max-active 2 --max-batch-size 2 --prefill-chunk-tokens 2048 --page-count 258 --slots 2 --prefetch-depth 2 --gpu-weight-budget-mib 3072 --pinned-budget-mib 512 --host-budget-mib 19456 --plan-only

The historical option spelling `--prefill-chunk-tokens` sets this profile's
**full, singleton** Prefill ceiling; it does not enable chunks. Mixed Prefill
and Decode, suffix Prefill, more than two rows, invalid page generations or
aliases, reservations above 2051 and visible prefixes above 2050 are rejected.
Use page16 with at least 258 usable GPU pages, in addition to any reserved-free
pool pages. The one-card profile uses independent request-only, exact dense
BF16 KV on SM86 and the pinned Torch 2.4.1+cu121 native Flash ABI. It keeps
Transformer units and embedding streamed, stages weights through two
pinned slots at prefetch depth two, and holds the untied LM head on the GPU.
Weights and pinned staging budgets are separate from KV and the sum of the
attention workspace estimates.

A singleton Decode uses the existing Native B1-2K operator; two ready terminal
Q1 rows use one ragged Flash call with genuine per-row lengths. The scheduler
chooses the width before calling attention. Operator failure cleans up requests
without restarting them, switching providers or falling back; the legacy
configured-Prefill counter can still increment for the explicit Gather phase.
Singleton linear math uses the original GEMM shape; for paired work each row
retains its requestwise GEMM shape. Full singleton Prefill uses the existing
explicit Gather SDPA path, not the packed Decode operator.

With 258 slots, compact BF16 KV on 32 layers is 516 MiB. At two 2050-visible
prefixes, one layer copies 67,174,400 bytes of physically repeated K/V and
allocates a 1,049,600-byte shared device index plus 24 bytes of length metadata
(68,224,024 bytes total before CUDA allocator or Flash workspace). About
2.00 GiB of repeated K/V is produced cumulatively across layers per paired
Decode tick, not simultaneously resident memory or measured device traffic.
The implementation reads bounded metadata back to the host and builds a CPU
index before transferring it; it is not direct paged Flash, compact GQA, or
zero-copy. The separate 128 MiB Decode and 128 MiB Prefill reserves are only
initial estimates in addition to planned activations, the actual KV capacity,
weight/staging budget, and the ordinary GPU margin. No device peak, performance,
other model, unbounded context or production qualification is implied.

### Experimental 2K paired streaming with serial Native attention

This separate opt-in keeps two decode requests in one model work item, holding
the same staged Transformer weights while both output rows are produced. It
uses one exact existing Native B1-2K attention invocation **per request**,
sequentially on the existing stream. This is two ATen calls, not fused
attention; each call can itself launch SplitKV and combine CUDA kernels. It is
a selected backend, not a fallback from the packed B2-2K route. The original
B1-2K, Short B2/B4, experimental packed B2-2K and all defaults remain unchanged.

    python -m tools.serve_gloo_pp_cpu --checkpoint /path/to/llama-3.1-8b --mode single --device cuda --native-b2-2k-serial-attention --max-active 2 --max-batch-size 2 --prefill-chunk-tokens 2048 --page-count 258 --slots 2 --prefetch-depth 2 --gpu-weight-budget-mib 3072 --pinned-budget-mib 512 --host-budget-mib 19456 --plan-only

The 2048 full singleton Prefill, 2050 visible and 2051 reservation limits and
the 258-usable-page minimum are unchanged. No chunked/mixed Prefill, reference,
packed operator, or failed-op replay is permitted. The original coordinator
validates and pins the pair before all-row terminal/physical metadata checks;
both rows pass validation before the first operator. Both calls use the
existing B1-2K HND-backed K/V geometry, BF16 operands, no mask for a validated
terminal Q1, and the same scale. A failed second call cannot return a partial
model work item or leave the requests active. A surviving singleton is
selected directly by the scheduler before the next work item.

Serial attention keeps the 516 MiB compact KV plan for 258 slots across
32 layers. At 2050 tokens one row's repeated K/V tensor payload is 33,587,200
bytes, plus its temporary compact gathers and split/allocator scratch. The
row operands are not retained into the next call; actual peak memory and
stream allocator reuse must be measured. The mode does not build or copy a
packed index, but still validates host metadata and physically repeats K/V for
both rows. Total repeated payload across all layers for a maximum pair is
about 2.00 GiB per decode tick, not a measured traffic or peak memory number.
The existing independent admission estimates of 128 MiB for Decode and 128
MiB for Gather Prefill remain conservative provisional plan inputs, separate
from weights, activations, pages and the ordinary margin. This alternative
must pass the same frozen stock HF and Native B1-2K GPU gate before any
performance or qualification claim.

### Batch scheduler capability boundary

The common scheduler selects work from immutable
`layer_streaming/batch_schedule.py` declarations, separate from model weights,
CUDA operators, and output measurements. Existing CLI flags, service choices,
providers and defaults are unchanged. The legacy construction translation in
`layer_streaming/batch_schedule_compat.py` retains exact existing provider and
executor checks; the scheduling loop itself has no model-class dispatch.

The legacy mixed/chunked policy uses the same FIFO admission, page budgets,
token-limited work items and round-robin order. Native strict schedules name
exact full singleton Prefill and Decode routes, legal widths, visible and
reserved context, and fair maximum consecutive Prefills in the presence of
ready Decode work. The largest admitted Decode width fits the current work
limits; as before, three ready rows under Short B4 select width two before
launch and rotate the deferred row to the front. A phase profile does not
imply a model or hardware qualification. KV ownership, per-request and
operator admission, ready/fence checks, numerical policy, workspace planning
and original failures remain authoritative outside this scheduler contract.

For future trusted in-process bootstrap, an explicit binding is identity
bound to the actual initialized runtime/registry, its phase providers and KV
kernel, the local requestwise executor and its work runtime. It accepts only
an exact matching capability, not a client property or geometry-only model
guess. The explicit phased launcher below cannot select an arbitrary executor
or expand the qualification matrix. The data-only scheduler does not control SSE delivery
or model-specific semantics.

### Optional shared consumer-demand lifecycle (CPU-validated)

An internal service bootstrap can explicitly supply `BatchDemandPolicy` to
the existing pull-delivery service, after installing an exact
**phase-separated** scheduler. It stays default-off; only an explicit
phased launcher opts in. Legacy single-request pull and the existing
Native aliases keep their wire behavior.

Each stream can grant one credit for more output, and retains at most a
credited token plus a terminal event. Work is selected only from demanded
requests, FIFO among demanded queued clients within the existing scheduler
and KV page limits. Prefill is still singleton/full. With multiple demanded
Decode rows the existing contract selects the largest admitted width, not
necessarily the number of clients; one consumer can progress independently.
No mixed/chunked or otherwise unqualified demand schedule is inferred. An
uncredited stream can release its own capacity after the 1–120 second idle
lease; a credited waiter or already admitted work item is not preempted.
The existing model work, ownership, pin/append/attention fences and release
path remain authoritative. No extra CUDA synchronization is introduced.

Loopback SSE borrows the local output queue before attempting response
headers but does not grant a credit until delivery consumes events. A
terminal owner is retired without losing any already borrowed ordinary
token/done/error events. Accepted SSE writes have a timeout of at most five
seconds and no longer than the idle lease. This is a write-side deadline,
not an HTTP ingress/read deadline and not proof a client application read
data accepted by TCP. A broken transport cannot be guaranteed delivery.
A failed readiness or launch does not retry; unsafe cleanup is never turned
into proved ownership release. CPU tests exercise autonomous localhost
delivery, actual TCP nonreader write timeout and reset, and host ownership
ordering with hardware computations explicitly mocked.

### Explicit common phased Dense service (candidate, not a production claim)

`tools/serve_gloo_pp_cpu.py --checkpoint CHECKPOINT --mode single --device cuda
--native-phased-decode native_flash_sdpa_decode_b2_2k_serial_attention
--kv-prefill-backend gather_sdpa_prefill --max-active 2 --max-batch-size 2
--prefill-chunk-tokens 2048 --page-count 258` selects the existing registered
phase pair. Add `--plan-only` to inspect the allocation plan without loading
weights or touching CUDA; separate flags set the application memory budgets.
The provider's 2048/2050/2051 prefill/visible/reservation ceilings are
implementation bounds, **not evidence of Qwen3 numerical acceptance at those
lengths**. It admits no width 4. Legacy Qwen3 singleton serve is unchanged.
A failed binding, capacity check or operator call does not fall back.

The separate **experimental short Qwen3-8B** opt-in selects the already
registered `native_flash_sdpa_decode_b4_short` for `--native-phased-decode`,
with `--max-active 4 --max-batch-size 4 --prefill-chunk-tokens 64 --page-count 16`.
Keep the explicit Gather prefill and single CUDA device above. That route
admits terminal Decode widths 1, 2 and 4 with at most 64 visible tokens, not
long B4 or all Qwen checkpoints. The short singleton uses the existing dense
Native operator. Widths 2 and 4 use the existing packed variable-length
operator, with distinct valid K/V lengths per request. Three ready rows do
not launch a width-3 kernel. Its 16 MiB workspace is an admission estimate,
not a measured peak. Short packed GPU correctness has its own qualification
gate and cannot be inferred from the serial B2-2K route.

Llama and Qwen3 use the same public rank engine, paged runtime, scheduler,
work-item runner and HTTP demand policy on this path. The adapter chooses
its original deterministic vocabulary policy: resident output weights for
the qualified Llama route; for Qwen3-8B, a streamed deterministic projection,
per-head Q/K normalization, and FP32 rotary frequencies initialized on the
host. A registered Dense adapter supplies a qualified provider list, its own
executor type and vocabulary policy, rather than per-width handlers. Packed
projection reuses each staged weight unit, but serial attention is two
singleton dense ATen calls over separate valid K/V prefixes, not fused
two-row attention, a full padded batch gather or proof of an H2D speedup.

`tests/test_phased_qwen.py` exercises plan/refusal, actual executor construction
with emulated resources and two localhost SSE streams in one packed Q1 step.
The HTTP test uses real page ownership and stubs GPU math/weights. It cannot
establish full-vocabulary logits, HF parity, GPU memory, transfer or speed.
Require a separate independently scored GPU report for each accepted
checkpoint, context and width.
