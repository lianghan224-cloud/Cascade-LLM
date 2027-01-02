"""Private Qwen3-MoE B1 qualification driver. Planning never queries a device.

Inputs are explicit token IDs; no tokenizer download, alternate weights, fallback
or implicit GPU execution. Run as python -m layer_streaming.moe.research_b1.
"""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from ..backend_plan import resolve_backend_plan
from ..model_config import load_local_model_config
from .olmoe_engine import _plan_moe_streaming
from .research import REFERENCE, Qwen3MoeResearchStreamingEngine, Qwen3MoeModelAdapter, geometry


@dataclass(frozen=True)
class Limits:
    gpu_bytes: int
    host_bytes: int
    pinned_bytes: int
    margin_bytes: int
    cache_bytes: int
    context: int
    prefill: int


def prepare(checkpoint, tokens, continuation, limits, prefill_backend, decode_backend, *, config_only=False):
    config = load_local_model_config(checkpoint)
    binding = resolve_backend_plan(config, "qwen3_moe_private_b1", device="cuda:0", width=1,
                           prefill=prefill_backend, decode=decode_backend).require()
    g = geometry(config)
    if (not tokens or not all(type(x) is int and 0 <= x < g.vocab_size for x in [*tokens, *continuation])
            or not 1 <= len(tokens) <= limits.prefill <= limits.context <= g.max_position_embeddings
            or len(tokens) + len(continuation) > limits.context
            or min(limits.gpu_bytes, limits.pinned_bytes, limits.host_bytes) <= 0
            or min(limits.cache_bytes, limits.margin_bytes) < 0):
        raise ValueError("invalid token IDs, request lengths or research budgets")
    policy = binding.policy(config, embedding_mode="streamed", lm_head_mode="streamed",
                            slots=2, prefetch_depth=2, vocab_chunk_bytes=4 << 20)
    _, reserve = Qwen3MoeResearchStreamingEngine._bounded_attention_plan(
        config, policy, limits.context, limits.prefill, decode_backend, prefill_backend)
    budgets = dict(max_batch_tokens=limits.prefill, max_context_tokens=limits.context,
                   expert_cache_bytes=limits.cache_bytes, gpu_budget_bytes=limits.gpu_bytes,
                   pinned_budget_bytes=limits.pinned_bytes, host_budget_bytes=limits.host_bytes,
                   safety_margin_bytes=limits.margin_bytes)
    adapter = Qwen3MoeModelAdapter()
    sidecar, plan, budget = _plan_moe_streaming(adapter, config, policy, **budgets,
                                               attention_workspace_bytes=reserve)
    if not config_only:
        adapter.validate_checkpoint(checkpoint, config, policy).raise_for_error()
    shape = {k: list(s) for k,_,s in adapter._attention_shapes(g)}
    report = dict(family=binding.spec.model_type, executor=binding.executor, max_requests=1,
                  inputs={"prompt":list(tokens),"forced":list(continuation)},
                  device="cuda:0", precision="BF16", allow_fallback=False,
                  prefill=prefill_backend, decode=decode_backend, geometry=shape,
                  heads=[g.num_attention_heads,g.num_key_value_heads,g.head_dim],
                  experts=sidecar.moe_config.num_experts, top_k=sidecar.moe_config.experts_per_token,
                  normalized_routes=sidecar.moe_config.normalize_topk, layers=g.num_hidden_layers,
                  limits=asdict(limits), budget=budget.as_dict(), weight_bytes=plan.host_arena_bytes,
                  checkpoint_headers="NOT_CHECKED" if config_only else "PASS",gpu_acceptance="GPU_NOT_RUN", production=False)
    return binding, config, policy, budgets, report


def verify_dispatch(stats, expected):
    summary = stats.get("actual_attention_execution_summary")
    if not isinstance(summary,dict):
        raise ValueError("actual Attention completion ledger is missing")
    records=summary.get("executions",())
    if (not records or summary.get("total_calls") != expected
            or any(summary.get(key) != 0 for key in
                   ("failed_calls","fallback_calls","pending_calls","unresolved_error_calls"))
            or stats.get("provider_fallback_count") != 0
            or sum(r["count"] for r in records) != expected
            or any(r.get("engine") != REFERENCE or r.get("status") != "completed"
                   or r.get("fallback_reason") is not None for r in records)):
        raise ValueError("private B1 Attention route missing, changed or unconfirmed")
    return summary


def execute(checkpoint, tokens, forced, prepared, output):
    import torch
    from safetensors.torch import save_file
    binding, config, policy, budgets, report = prepared
    if report["checkpoint_headers"] != "PASS":
        raise ValueError("config-only plan cannot be executed")
    # All gates, metadata and the declared budget passed before the first CUDA call.
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing CPU fallback")
    from tools.qwen3_moe_artifacts import checkpoint_identity
    identity = checkpoint_identity(checkpoint)
    device = torch.device("cuda:0")
    actual_free, _ = torch.cuda.mem_get_info(device)
    budgets = dict(budgets, gpu_budget_bytes=min(budgets["gpu_budget_bytes"], actual_free))
    output.mkdir(parents=True, exist_ok=False)
    (output/"planned.json").write_text(json.dumps(report, indent=2))
    rows = {}
    def capture(layer, stage, value):
        key = {"expert_ids":"ids", "routing_weights":"weights", "aggregate":"experts",
               "attention":"attention"}.get(stage)
        if key:
            name = f"{layer}.{key}"
            if name in rows:
                raise RuntimeError("duplicate observation: "+name)
            rows[name] = value.detach().reshape(-1,value.shape[-1]).cpu().contiguous()
    with torch.inference_mode(), binding.factory()(
        checkpoint, config, policy, device, **budgets, top_k=10,
        kv_attention_backend=binding.decode, kv_prefill_backend=binding.prefill,
        diagnostic_callback=capture,
    ) as engine:
        engine.executor.return_full_logits = True
        engine.executor.trace_callback = lambda stage, layer, value: capture(layer,stage,value)
        with torch.cuda.stream(engine.runtime.compute_stream):
            for step, ids in enumerate([tokens]+[[x] for x in forced]):
                rows.clear()
                state = engine.executor.begin(torch.tensor([ids],dtype=torch.long,device=device))
                state = engine.run(engine.executor, state)
                logits = engine.executor.finish(state).logits
                if tuple(logits.shape) != (1,len(ids),config.vocab_size):
                    raise RuntimeError("missing full-vocabulary output rows")
                rows["logits"] = logits[0].float().cpu().contiguous()
                expected = {f"{l}.{k}" for l in range(config.num_hidden_layers)
                            for k in ("attention","experts","ids","weights")}
                if set(rows) != expected | {"logits"}:
                    raise RuntimeError("incomplete or unexpected layer observations")
                save_file(rows, str(output/f"step-{step:03}.safetensors"))
        torch.cuda.synchronize(device)
        actual_attention = verify_dispatch(engine.executor._owned_kv_manager.profile_stats(),
                                           config.num_hidden_layers*(1+len(forced)))
    if checkpoint_identity(checkpoint) != identity:
        raise RuntimeError("checkpoint changed during execution; evidence not comparable")
    (output/"completed.json").write_text(json.dumps({"checkpoint_sha256":identity,
        "inputs":report["inputs"],"actual_attention":actual_attention,"layers":config.num_hidden_layers,"vocab_size":config.vocab_size,
        "tokenizer_usage":"fixed input IDs, no template","steps":1+len(forced),
        "rows":len(tokens)+len(forced),"gpu_execution":"completed","hf_numerical_acceptance":"NOT_COMPARED",
        "production":False}, indent=2))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan-only",action="store_true")
    mode.add_argument("--config-only",action="store_true",help="Shape/budget only, no claim weights are present")
    mode.add_argument("--execute-cuda",action="store_true")
    parser.add_argument("--checkpoint",required=True,type=Path)
    parser.add_argument("--tokens",nargs="+",type=int,required=True)
    parser.add_argument("--forced",nargs="*",type=int,default=[])
    parser.add_argument("--prefill-backend",choices=(REFERENCE,),required=True)
    parser.add_argument("--decode-backend",choices=(REFERENCE,),required=True)
    parser.add_argument("--output",type=Path)
    for name,default in (("gpu-mib",24576),("host-mib",98304),("pinned-mib",1024),
                         ("margin-mib",1024),("expert-cache-mib",0),
                         ("max-context",32),("max-prefill",16)):
        parser.add_argument("--"+name,type=int,default=default)
    a=parser.parse_args(argv)
    if a.execute_cuda and a.output is None:
        parser.error("--execute-cuda requires a new --output directory")
    lim=Limits(*(x << 20 for x in (a.gpu_mib,a.host_mib,a.pinned_mib,a.margin_mib,a.expert_cache_mib)),
               a.max_context,a.max_prefill)
    prep=prepare(a.checkpoint,a.tokens,a.forced,lim,a.prefill_backend,a.decode_backend,config_only=a.config_only)
    if a.execute_cuda:
        execute(a.checkpoint,a.tokens,a.forced,prep,a.output)
    else:
        print(json.dumps(prep[-1],indent=2))

if __name__=="__main__":
    main()
