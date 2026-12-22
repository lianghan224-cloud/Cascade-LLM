"""Validate the physical route of every (scheduler work item, layer). Never trust an expected label alone."""
from .release_d2_evidence import demand
from .native_varlen_evidence import NAME,PREFILL,TICK,VARLEN_OP
LEAVES={"aten::_scaled_dot_product_flash_attention","aten::_scaled_dot_product_efficient_attention",
        "aten::_scaled_dot_product_attention_math","aten::_scaled_dot_product_cudnn_attention"}
def validate_routes(calls,events,layers):
    demand(type(layers) is int and layers>0 and calls,"no layers/calls")
    pairs={(c["tick"],i):c for c in calls for i in range(layers)};fences=set()
    for e in events:
        k=(e.get("tick"),e.get("layer"));demand(k in pairs,"duplicate/unbound layer");c=pairs.pop(k)
        w=len(c["owners"]); dec=c["phase"]=="decode"; p=NAME if dec else PREFILL; b=e.get("binding");ops=e.get("ops")
        f=e.get("completion_fence_id")
        demand(e.get("cuda_event_observed") is True and e.get("event_class")=="torch.cuda.streams.Event" and type(f) is str and f and f!="unavailable" and f not in fences and e.get("status")=="completed" and
            e.get("fallback") is False and e.get("unresolved_error") is False and e.get("engine_invoked") is True and
            e.get("route_result")=="engine_returned" and e.get("execution_path")=="paged_dispatcher" and
            e.get("request_ids")==c["request_ids"] and e.get("engine")==e.get("dispatcher_backend")==e.get("dispatcher_selected")==p,
            "wrong route, owner, missing/uncertain fence or fallback");fences.add(f)
        demand(type(b) is list and len(b)==13 and b[:5]==[NAME,p,"native_decode" if dec else "configured_prefill",False,"cuda_event"]
               and b[5:9]==[p,p,"decode" if dec else "prefill",w] and type(b[8]) is int,"phase binding")
        demand(type(ops) is dict and all(type(v) is int and v>0 for v in ops.values()),"per-layer ATen witness")
        if dec:
            demand(e.get("workload")=="decode" and b[9:]==[TICK,VARLEN_OP,w,1] and ops=={VARLEN_OP:1},"non-varlen Decode")
        else:
            starts=[v[0] for v in c["positions"]]; qs=[len(v) for v in c["ids"]]
            want="full_prefill" if not any(starts) else ("short_suffix" if max(qs)<=4 else "chunked_prefill")
            demand(e.get("workload")==want and set(ops)<=LEAVES|{VARLEN_OP}
                and sum(v for k,v in ops.items() if k in LEAVES)==w and ops.get(VARLEN_OP,0)<=ops.get("aten::_scaled_dot_product_flash_attention",0),
                "missing/mixed actual per-request Gather SDPA")
    demand(not pairs,"missing physical layer")
