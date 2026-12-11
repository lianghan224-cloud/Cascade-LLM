# Current status

This is the single current capability summary. Dated reports describe their own code/device epochs; they do not override this page.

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

Start with [architecture](ARCHITECTURE_FINAL.md), [test status](TEST_STATUS_REPORT.md), [merge provenance](SOURCE_MERGE_REPORT.md) and [deployment](DEPLOYMENT_READINESS.md).

The generic NVRTC provider supports only sm80/sm86/sm89/sm90 in its current code. GPU/model experiments require a separately authorized target GPU and fresh environment checks. A single request short smoke is the first target; full logits, model correctness, Dense actual hits and cleanup proof are separate gates.

The repository has no maintainer-selected LICENSE. Private local testing does not settle redistribution rights; preserve third-party and model licenses.
