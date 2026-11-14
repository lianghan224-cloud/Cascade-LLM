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
  two-rank Gloo PP. Both use the continuous batch scheduler and SSE endpoint.
  A CUDA single-rank and NCCL PP=2 path is wired but awaits device qualification.

## Not qualified or incomplete

- Real 70B W8A16/W4A16 correctness and end-to-end performance qualification.
  The pinned RedHatAI 70B W8A8 compressed-tensors metadata is accepted as
  INT8 per-channel weights with an explicit W8A16 dequantization fallback;
  activation INT8 execution and real-checkpoint numerics are unverified.
- Long-running, exclusive-GPU dense qualification at long context lengths.
- Real-model and GPU qualification of continuous batching, cancellation,
  rank failure, and long-lived service operation. DP, EP, TP, and PP>2 service
  topologies are not connected.
- Real-checkpoint MoE qualification and measured expert-cache behavior.
- Real NVMe/GDS KV data plane, production Active Tier behavior, and RGKV
  quality qualification.

## Evidence rules

`FUNCTIONAL`, `CUDA_SMOKE`, and synthetic tests are not real-model performance
qualification. A blocked hardware, checkpoint, or exclusive-GPU experiment is
reported as blocked, never as a pass. Historical reports can be useful context
but do not supersede the contracts and implementation currently in the tree.
