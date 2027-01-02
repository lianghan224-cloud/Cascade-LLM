# Current status

## T08 integration candidate

This branch combines the Native runtime, Docker Quickstart and the T08
single-GPU validation tools. The release inputs still need to be frozen,
built and installed in a clean environment. No 8B result is claimed for
this source revision. The first planned study uses one approved dense
BF16 model on one L40S. Validation applies only to the tested revision,
model, hardware and configuration.

See the [local entry points](T08_R7_ENTRY.zh-CN.md), [single-card
preflight](T08_R77_DEPLOY.zh-CN.md) and [quality checks](T08_R75_QUALITY.zh-CN.md).
The external verification files and deployment media are supplied separately.
The historical results below refer to their original builds.

## Unified continuous batching V3 test candidate

Source inventory tested on one RTX 3090 (SM86), Torch 2.4.1+cu121:
`d9e1f690c266ec878875ad2b74176db3aba07f6013478142569e56ce02a8d330`.
The first public candidate (a094b27) retained the tested V3 runtime and
test files. The later C6 cleanup changes diagnostic tools, documentation and
CPU test coverage and removes the orphaned legacy cache and lifecycle table.
The active scheduling, attention and model paths are unchanged. The C6
patch is not a new GPU qualification; the table below is V3 evidence only.

| BF16 checkpoint | Verified fixture | Not established by this result |
|---|---|---|
| Llama 3.1 8B | B2 at ~2K, 6/6 logits rows pass HF and match isolated B1 bitwise | Short B4 was tested at V2, not rerun at exact V3 |
| Qwen3-8B | Short actual B1/B2/B4; 32/32 rows pass HF and match B1 bitwise; KV page crossing observed | 2K, all short inputs, or B8 |
| OLMoE-1B-7B-0924 | Short B2; 16/16 pass HF and match B1 bitwise; 528 exact router-layer rows | B2 page crossing, B4, or arbitrary router margins |

The shared scheduler handles admission, ragged KV, per-request positions,
cancellation and resource reclamation. Model adapters declare the contract
and own model semantics; MoE additionally owns routing/experts. Paired work
shares staged weights. Short GQA can use packed varlen Native attention;
Llama ~2K B2 and short OLMoE B2 make separate Native calls per request.
There is no new global default and no automatic provider fallback on this path.

- **CPU:** 107 focused V3 tests passed in the recorded validation environment.
  Full-suite status is not all-green. Whole-matrix GPU lifecycle and PP are not qualified.
- **Numerics:** [frozen acceptance and limits](NUMERICAL_ACCURACY.md).
  Generic CUDA is not promoted by the Native results.
- **Production:** not qualified. Physical backend caps are not checkpoint-bound
  acceptance; B8, 70B, real-model HTTP cancellation with physical page reuse,
  a Docker image from this release, and general performance remain unverified.
- **Scope:** see [experimental profiles](CONTINUOUS_BATCHING.md),
  [validation queue](VALIDATION_QUEUE.md) and [deployment](DEPLOYMENT_READINESS.md).

## Historical R6.8 cleanup checkpoint

The following records the earlier baseline; its NOT_RUN statements are not
the status of the exact V3 fixtures above.

| Capability | Current statement |
|---|---|
| Llama BF16/FP16 streaming engine | Implemented; current merged CUDA/model path NOT_RUN in this cleanup |
| CPU policy/metadata/runtime contracts | See TEST_STATUS_REPORT.md for actual file-by-file results, IDs and evidence |
| R6.8 Dense caller-stream implementation | Integrated into the common coordinator; experimental, off by default |
| Dense opt-in | KVPolicy(experimental_dense_decode=True), or run --experimental-dense-decode; selecting dense pages alone does not enable it |
| Default GPU/reference/Active Tier fallback | Preserved; RGKV explicit tiered decode retained; no post-submit Dense replay |
| R6.8 resource lifecycle | PARTIAL: bounded source and CPU fake evidence; hardware retention/allocator closure pending |
| GPU / real Llama8B / HF numerical qualification | NOT_RUN for this merged source. Prior partial qualifications are not promoted |
| C4 / C5 | C4 PARTIALLY_VERIFIED, C5 NOT_RUN; not replaced by cleanup self-review |
| R6.6 HF strict and L2/L3 issues | Unresolved historical issues retained |
| Performance / long context / multi-GPU | NOT_RUN for this source |
| Docker | One default deployment/docker entry; statically checked; image NOT_BUILT, no Docker installed in PATH |
| Production qualification | NOT_QUALIFIED |

For that earlier milestone, see [architecture](ARCHITECTURE_FINAL.md), [test status](TEST_STATUS_REPORT.md), [merge provenance](SOURCE_MERGE_REPORT.md) and [deployment](DEPLOYMENT_READINESS.md).

The generic NVRTC provider supports only sm80/sm86/sm89/sm90 in its current code. GPU/model experiments require a separately authorized target GPU and fresh environment checks. A single request short smoke is the first target; full logits, model correctness, Dense actual hits and cleanup proof are separate gates.

The project reserves rights in its original material. See [NOTICE](../NOTICE) and the [third-party inventory](THIRD_PARTY_NOTICES.md) for the scope of this decision.
