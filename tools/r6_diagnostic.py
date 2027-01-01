"""R6 bounded trials on the same D input trajectory as supervised G4.

The baseline always precedes the explicit variants. There is no production
default. These are paired changes on a teacher trajectory, never HF sign-off.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from layer_streaming.dense_fusion import NAMES,normalize
from .practical_device import require


def variants(spec):
    if spec is None:
        return {}
    require(type(spec) is str and spec,"missing fusion specification")
    if spec=="sweep":
        groups=[[k] for k in NAMES]+[list(NAMES)]
    else:
        groups=[list(NAMES) if spec=="all" else list(normalize(spec.split("+")))]
    return {"D":[], **{str(i):names for i,names in enumerate(groups,1)}}


def layout(spec):
    from .t05_factorial import ARMS,PAIRS,contract
    rows=variants(spec)
    if not rows:
        return ARMS,PAIRS,contract()
    return ({label:ARMS["D"] for label in rows},tuple("D"+label for label in rows if label!="D"),
            {label:dict(contract()["D"],fusions=names) for label,names in rows.items()})


def identities():
    from layer_streaming.fusion_math import identity
    from layer_streaming.kv.rope_kv_source import rope_kv_identity
    from layer_streaming.fused_head_kernel import identity as head
    return dict(math=identity(),rope_kv=rope_kv_identity(),final_head=head())


def compile_sm89():
    from layer_streaming import fusion_math as m, fused_head_kernel as head
    from layer_streaming.kv import rope_kv_source as r
    from layer_streaming.providers.generic_cuda.nvrtc import _load_nvrtc
    import ctypes
    lib=_load_nvrtc()
    a,b=ctypes.c_int(),ctypes.c_int()
    require(lib.nvrtcVersion(ctypes.byref(a),ctypes.byref(b))==0 and (a.value,b.value)==(12,1),
            "expected NVRTC 12.1")
    rows={}
    for key,ptx,symbols in (("math",m.compile_ptx(m.SOURCE),m.SYMBOLS),
                             ("rope_kv",m.compile_ptx(r.ROPE_KV_SOURCE),r.ROPE_KV_SYMBOLS),
                             ("final_head",head.compile_only(),head.HEAD_SYMBOLS)):
        require(b".target sm_89" in ptx and all(b".entry "+name.encode()+b"(" in ptx for name in symbols),
                "missing SM89 symbol")
        rows[key]=dict(ptx_bytes=len(ptx),ptx_sha256=hashlib.sha256(ptx).hexdigest())
    return dict(qualification=False,scope="OFFLINE_NVRTC_ONLY",nvrtc=[a.value,b.value],
                identity=identities(),outputs=rows)


def weight_layout(panel):
    """Rebuild the actual BF16 transfer slot descriptors without allocating tensor payloads."""
    from layer_streaming.adapter import ExecutionPolicy,PlacementMode
    from layer_streaming.model_config import load_local_model_config
    from layer_streaming.model_registry import resolve_model
    cfg=load_local_model_config(Path(panel["checkpoint"]))
    adapter=resolve_model(cfg).adapter()
    facts=adapter.declare_research_batch_model(cfg).dense_numerics
    policy=ExecutionPolicy(vocab_chunk_bytes=panel["controls"]["vocab_chunk_mib"]<<20,
        lm_head_mode=PlacementMode(panel["service"]["lm_head"]), slot_count=panel["controls"]["slots"],
        linear_backend=facts.linear_backend)
    plan=adapter.build_execution_plan(cfg,policy)
    slots={}
    for unit in plan.units:
        shards=[]
        cursor=0
        for item in unit.tensors:
            weight=plan.weights[item.weight_name]
            require(weight.quantization is None and item.device_offset==cursor
                    and item.device_offset%weight.alignment==0 and weight.storage_dtype=="bfloat16"
                    and item.storage_bytes==math.prod(weight.storage_shape)*2,"unsafe grouped weight layout")
            shards.append([item.weight_name,item.storage_region,item.host_offset,item.storage_bytes,item.device_offset])
            cursor+=item.storage_bytes
        require(unit.unit_id not in slots and cursor==unit.transfer_bytes<=plan.slot_bytes,"unexpected weight padding")
        slots[unit.unit_id]=shards
    require(len(slots)==4*cfg.num_hidden_layers and sum(map(len,slots.values()))==7*cfg.num_hidden_layers,
            "incomplete dense transfer groups")
    return dict(units=slots,slot_bytes=plan.slot_bytes,chunk_rows=plan.vocab.chunk_rows,
                embedding=plan.vocab.embedding_mode,head=plan.vocab.lm_head_mode,
                payload=sum(x[3] for unit in slots.values() for x in unit))


def check_transfers(doc,step,expected):
    info=step["transfers"]
    layout=expected["weight_layout"]
    units=dict(layout["units"])
    require(info["device"]==doc["device"]=="cuda:0" and info["phase"]==step["phase"]
            and info["request_ids"]==step["owners"] and info["starts"]==step["start_positions"]
            and info["store_mode"]=="pinned_staging" and info["checked_physical_pcie"] is False
            and not info["resident_units"] and info["scope"]=="streamed_transformer_units_only"
            and info["commands"]==info["expected_units"]==info["actual_units"]==len(info["entries"])==len(units)
            and info["payload_bytes"]==layout["payload"]>0,"wrong transformer weight transfers")
    for entry in info["entries"]:
        require(entry["commands"]==1 and entry["slot"] in range(doc["identity"]["configured_limits"]["slots"])
                and entry["shards"]==units.pop(entry["unit"],None)
                and entry["events"]==["copy_record","compute_wait","compute_record","coordinator_drained"]
                and entry["payload_bytes"]==sum(t[3] for t in entry["shards"])
                and entry["consumers"]=={t[0]:[[step["owners"],sum(step["q_lengths"])]] for t in entry["shards"]},
                "repeated, moved or unconsumed weight")
    require(not units,"missing transfer unit")
    if doc["storage"]=="streamed":
        require(step["vocab_chunk_rows"]==layout["chunk_rows"] and step["vocab_slot_bytes"]==layout["slot_bytes"],
                "changed vocabulary slot")
    # Staged units, embedding and vocab chunks share one dedicated DMA stream.
    # Metadata is transferred separately on the compute stream. Don't conflate
    # multiple physical chunk copies with a larger, contiguous LM projection.
    required=Counter(e["payload_bytes"] for e in info["entries"])
    if "head" in layout:
        require(doc["storage"]==layout["head"],"changed vocabulary placement")
    if layout.get("embedding")=="streamed":
        required[2*doc["hidden_size"]*sum(step["q_lengths"])]+=1
    if doc["storage"]=="streamed" and step["selected_rows"]:
        chunk=layout["chunk_rows"]
        for start in range(0,doc["vocab_size"],chunk):
            required[2*doc["hidden_size"]*min(doc["vocab_size"]-start,chunk)]+=1
    activity=step["device_activity"]["h2d"]
    require(all(type(e["nbytes"]) is int and e["nbytes"]>0 and type(e["stream"]) is int
                and e["stream"]>=0 for e in activity),"invalid H2D metadata")
    streams={e["stream"] for e in activity if e["nbytes"]==max(required)}
    require(len(streams)==1,"missing or ambiguous weight copy stream")
    observed=Counter(e["nbytes"] for e in activity if e["stream"] in streams)
    require(observed==required and all(e["nbytes"]<min(262144,min(required))
            for e in activity if e["stream"] not in streams),"wrong CUPTI weight copy payloads")
    return info["payload_bytes"]


def plan(spec,panels):
    from layer_streaming.kv.rope_kv_source import rope_kv_workspace
    rows=variants(spec)
    require(rows,"missing D control")
    models={}
    for family in ("llama","qwen"):
        panel=panels[family+"/p128"]
        cfg=json.loads((Path(panel["checkpoint"])/"config.json").read_bytes())
        h,kv,d=panel["provider"]["geometry"]
        hidden,inner,vocab=(cfg[k] for k in ("hidden_size","intermediate_size","vocab_size"))
        active=panel["controls"]["max_batch_size"]
        tokens=panel["native"]["prefill_batch_tokens"]
        eps=cfg["rms_norm_eps"]
        require(cfg.get("hidden_act","silu")=="silu" and math.isfinite(eps) and eps>0,
                "invalid fused model semantics")
        # Concurrent upper envelope, over and above the existing D reservation.
        # Reused slot views do not reserve any additional weight storage.
        bounds=dict(qkv=2*tokens*(h+2*kv)*d,gate_up=4*tokens*inner,
                    residual_rms=4*tokens*hidden,silu_mul=2*tokens*inner,
                    rope_kv=rope_kv_workspace(tokens,h,kv,d,mirror=True)["total_bytes"],
                    final_head=2*active*(hidden+vocab))
        reserve=max(sum(bounds[k] for k in choice) for choice in rows.values())
        models[family]=dict(weight_layout=weight_layout(panel),hidden=hidden, intermediate=inner, vocab=vocab, rms_norm_eps=eps,
                            max_live_tokens=tokens, max_output_rows=active, live_bytes=bounds,
                            extra_reserve_bytes=(reserve*5+3)//4,extra_weight_bytes=0)
    return dict(schema="cascade.r6.v1",sm="sm89",variants=rows,identity=identities(),
                models=models,qualification=False)


def matmul_policy(allow_reduced):
    # Torch exposes permission for reduced-precision partial reductions, not
    # the exact reduction tree used by a particular selected cuBLAS kernel.
    require(type(allow_reduced) is bool,"unrecorded BF16 reduction policy")
    return dict(operands="bf16",output="bf16",api="aten::linear/aten::mm",
                allow_bf16_reduced_precision_reduction=allow_reduced,
                exact_internal_reduction="not_observable_from_kineto",
                specialized_rms_head="fp32_tree_bf16_output",silu_mul="fp32_silu_bf16_product_operands",
                rope_kv="bf16_round_each_product_and_sum")


def validate(doc, expected, names):
    from .r6_proof import verify_step
    require(doc["fusion_names"]==names and doc["intermediate_size"]==expected["intermediate"]
            and doc["hidden_size"]==expected["hidden"] and doc["vocab_size"]==expected["vocab"],
            "changed fusion or model geometry")
    policy=doc["matmul_policy"]
    require(policy==matmul_policy(policy["allow_bf16_reduced_precision_reduction"]),"wrong BF16 policy")
    counts={n:0 for n in names}
    elapsed={n:0. for n in names}
    payload=0
    for s in doc["steps"]:
        payload+=check_transfers(doc,s,expected)
        require(s["rms_norm_eps"]==expected["rms_norm_eps"]
                and s["vocab_chunk_mib"]==doc["identity"]["configured_limits"]["vocab_chunk_mib"]
                and sum(s["q_lengths"])<=expected["max_live_tokens"]
                and len(s["selected_rows"])<=expected["max_output_rows"],"unbound live-row budget")
        if "rope_kv" in names:
            require(s["rotary_checks"]==[dict(layer=i,matches=[True,True]) for i in range(doc["layers"])]
                    and all(all(x is True for x in r["matches"]) for r in s["rotary_checks"]),
                    "missing independent rotary and position checks")
        else:
            require(not s["rotary_checks"],"unexpected fused rotary")
        actual=verify_step(s,names,layers=doc["layers"],geometry=doc["geometry"],
                           hidden=doc["hidden_size"],intermediate=doc["intermediate_size"],
                           vocab=doc["vocab_size"],storage=doc["storage"])
        require(set(actual)==set(counts),"missing selected fusion")
        for key,n in actual.items():
            counts[key]+=n
        for rec,trace in zip(s["fusions"],s["device_activity"]["fusion_kernels"],strict=True):
            name=rec["name"]
            require(name==trace["name"] and rec["operation"]==trace["operation"]
                    and rec["layer"]==trace["layer"] and trace["kernel_us"]>0,"wrong fusion kernel")
            elapsed[name]+=trace["kernel_us"]
            detail=rec["detail"]
            if "workspace_bytes" in detail or "workspace" in detail:
                value=(detail["workspace_bytes"] if "workspace_bytes" in detail else detail["workspace"]["total_bytes"])
                require(0<value<=expected["live_bytes"][name],"fusion exceeds admission")
    require(all(n>0 for n in counts.values()),"requested fusion never executed")
    return dict(calls=counts,matmul_policy=policy,transformer_h2d_bytes=payload,observed_kernel_us=elapsed,weight_copy_bytes_added_by_layout=0,
                status={k:"observed" if k in names else "not_selected" for k in NAMES})


def main():
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--compile-only",action="store_true",required=True)
    args=p.parse_args()
    if args.compile_only:
        print(json.dumps(compile_sm89(),sort_keys=True))


if __name__=="__main__":
    main()
