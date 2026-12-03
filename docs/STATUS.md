# Current Status

## Overall

Cascade-LLM is a **research prototype**. It has demonstrated short dense
single-GPU runs with model weights substantially larger than VRAM, but it is
not production qualified and is not yet a general-purpose serving system.

## Implemented and testable

- Llama-family checkpoint metadata validation, CPU weight arenas, bounded
  staged transfer, GPU memory preflight, and dense decode execution.
- Explicit BF16/FP16 and INT8/INT4 fallback paths, with capability-gated
  SM86 W8A16 provider support.
- Paged KV ownership with page generations, reference/pin accounting,
  copy-on-write, prefix reuse, rollback, and exact reference routing.
- MoE building blocks: weight-object catalog, router, dispatch, expert cache,
  and streaming primitives. Dense execution remains on its dense hot path.
- Experimental `cascade serve` for BF16 untied Llama on CPU single rank or
  N-rank Gloo PP. PP=2/3/4 tiny HTTP generation passes; N=8 has topology
  fixtures only. CUDA single-rank and NCCL N-rank paths use rank-local bounded
  staging and slots, with device qualification pending.
- `cascade run --device cpu` provides an explicit local HF reference for tiny
  Llama and OLMoE, and a Cascade executor reference for tiny Qwen3 Dense.
  OLMoE CUDA single-card code uses streamed attention and
  exact routed Expert transfers; its numerical/device qualification is pending.
- `cascade serve --mode single --device cuda` now constructs the OLMoE streaming
  engine with one shared paged KV pool and bounded batch token budget. A tiny
  CPU dependency-injection test covers the public service and Expert scheduler;
  actual CUDA serving remains unqualified.
- Streaming run/chat/serve report configuration-bound initialization, sampled
  first-token latency and complete-generation wall time. The preset-token
  benchmark is marked as a microbenchmark; AirLLM comparison requires matched
  full-generation records. CPU fake-clock tests pass; device timing is pending.

## Not qualified or incomplete

- Real 70B W8A16/W4A16 correctness and end-to-end performance qualification.
  The pinned RedHatAI 70B W8A8 compressed-tensors metadata is accepted as
  INT8 per-channel weights with an explicit W8A16 dequantization fallback;
  activation INT8 execution and real-checkpoint numerics are unverified.
- Long-running, exclusive-GPU dense qualification at long context lengths.
- Real-model and GPU qualification of continuous batching, cancellation,
  rank failure, and long-lived service operation. DP, EP and TP service
  combinations are rejected; PP>4 execution awaits a Gloo/device check.
- Real-checkpoint MoE qualification and measured expert-cache behavior.
- Mixtral, Qwen3-MoE and MoE×PP public execution remain future work.
- Real NVMe/GDS KV data plane, production Active Tier behavior, and RGKV
  quality qualification.

## Evidence rules

`FUNCTIONAL`, `CUDA_SMOKE`, and synthetic tests are not real-model performance
qualification. A blocked hardware, checkpoint, or exclusive-GPU experiment is
reported as blocked, never as a pass. Historical reports can be useful context
but do not supersede the contracts and implementation currently in the tree.
