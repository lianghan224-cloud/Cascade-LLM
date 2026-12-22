# Direct paged FA2: contract, not numerical qualification

The historical default-name provider retains its exact SM86/BF16, (32,8,128),
16-token page, B≤16, Q≤512, context≤16384 and 256 MiB envelope. It is **experimental**;
it does not establish model/HF acceptance. Existing Native singleton decode has
its own admission profile, not this provider's limits.

An explicit Python research plan can call the same physical leaf for a bounded
request profile, without extending the public default registry, numerical receipts,
CLI or automatic fallbacks:

    from layer_streaming.attention.paged.flash2_bf16 import Flash2PagedResearchPlan
    plan = Flash2PagedResearchPlan(device_index=0, geometry=(6,2,24), page_size=32,
        max_batch_requests=17, max_visible_length=1025, max_query_tokens=513,
        workspace_bytes=256<<20)
    bundle = plan.registry().get("flash2_paged_bf16_physical_research")

The above is a plan construction example, not a tested CUDA configuration.
Separate questions are (1) whether the operand and op ABI is implementable,
(2) whether the real paired writer and requested budget admit it, and (3)
whether a checkpoint/profile has matched independent HF on the specified GPU.
Only a real GPU run addresses (3).

* [Pinned vLLM dependency](https://github.com/vllm-project/vllm/blob/v0.10.1/cmake/external_projects/vllm_flash_attn.cmake).
  Its [FA2 source](https://github.com/vllm-project/flash-attention/blob/57b4e68b9f9d94750b46de8f8dbd2bfcc86edd4f/csrc/flash_attn/flash_api.cpp#L495-L575)
  consumes exact dense causal suffixes, page size divisible by 16, D divisible
  by 8 and ≤256, and Hq divisible by Hkv. The wrapper keeps BF16/SM86 and the
  repository's two Torch 2.7.1 CUDA builds (12.6/12.8); other builds fail closed.
  Registration checks the [actual operator signature and CUDA dispatch](https://github.com/vllm-project/flash-attention/blob/57b4e68b9f9d94750b46de8f8dbd2bfcc86edd4f/csrc/flash_attn/flash_api_torch_lib.cpp#L99-L105),
  not merely a package name or callable Python symbol. Local source overrides are
  not authenticated by version/schema: weight+environment identity and independent GPU
  qualification remain necessary.
* A causal forward row maps physical page IDs using its own valid tokens and
  absolute suffix positions. Pools stay HND, with a stride-only transpose for the
  leaf; only small int32 page tables/offsets may be copied. Per-request calls
  are expected (not one fused ragged invocation). No whole-KV gather or padding.
  Conservative HND/stride/index restrictions and the paired writer's pages
  (16/32) are integration constraints; they are not universal FA2 limits.
* Budget includes the batch output, one current-stream row's LSE, Q1 GQA swizzled
  temporaries and [≤128 split accumulators](https://github.com/vllm-project/flash-attention/blob/57b4e68b9f9d94750b46de8f8dbd2bfcc86edd4f/csrc/flash_attn/flash_api.cpp#L641-L648),
  and row page metadata. This is a conservative tensor budget, **not** observed
  GPU peak/driver workspace or PCIe. Fixed reservations simplify scheduling.
  A legacy shape without max_query_length omits exact Q; its estimate assumes
  min(max_visible,max_query_tokens). Actual requests still check the query cap.
* CPU tests exercise finite suffixes/NaN tail slots, permuted physical pages,
  MHA/GQA/MQA and independent FP64 reference plus rejection. They do not run or
  qualify the CUDA operator, or prove SM portability, performance or model parity.
