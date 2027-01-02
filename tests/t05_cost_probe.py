"""CPU diagnostic on seeded BF16 operands. No model loading or CUDA.

python -B -m tests.t05_cost_probe KIT/suite-sm89 >new-result.json
"""
from dataclasses import replace
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F
from layer_streaming.attention.paged.native_varlen_research import NativeVarlenResearchPlan, SDPA
from layer_streaming.attention.paged.reference import GatherSDPAPrefillBackend
from layer_streaming.attention_target import AttentionTarget
from layer_streaming.batch_schedule import pack_prefill_chunks
from tools.t05_factorial import check_workspace
from .test_t05_independent import _examples, _oracle, _scatter

GEOM = (32,8,128)


def sequence(cap, prompts, forced):
    # Replay the provider's phase selection and rotation, without executing a model.
    ids, done, streak = list(range(len(prompts))), [0]*len(prompts), 0
    while ids:
        needs = tuple(done[i] < prompts[i] for i in ids)
        winners, streak = cap.choose(needs,len(ids),streak)
        owners = [ids[i] for i in winners]
        pre = needs[winners[0]]
        q = pack_prefill_chunks(tuple(done[i] for i in owners), tuple(prompts[i]-done[i] for i in owners),
            chunk=cap.full_prefill_tokens, step_tokens=cap.aggregate_prefill_tokens,
            page_size=cap.page_size) if pre else (1,)*len(owners)
        for i,n in zip(owners,q,strict=True):
            ids.remove(i)
            done[i] += n
            if done[i] < prompts[i] + forced[i]:
                ids.append(i)
        yield "prefill" if pre else "decode", owners, q, tuple(done[i] for i in owners)


def one(phase, examples, executions):
    h,kv,d = GEOM
    request,_ = _scatter(examples)
    sizes = [len(e.k) for e in examples]
    queries = [len(e.q) for e in examples]
    row = dict(phase=phase, owners=[e.owner for e in examples], q=queries, kv=sizes,
               logical_scores=h*sum(q*s for q,s in zip(queries,sizes)),
               valid_scores=h*sum(q*s-q*(q-1)//2 for q,s in zip(queries,sizes)))
    oracle = torch.cat([_oracle(e,request.softmax_scale) for e in examples])
    base = None
    for label,execution in executions.items():
        calls = []
        actual = F.scaled_dot_product_attention
        def op(q,k,v,**kw):
            mask = kw["attn_mask"]
            calls.append(dict(q_shape=list(q.shape), k_shape=list(k.shape), v_shape=list(v.shape),
                              mask_bytes=0 if mask is None else mask.untyped_storage().nbytes()))
            return actual(q,k,v,**kw)
        budget = 1<<34 if execution is None else (execution.prefill_required_bytes
            if phase=="prefill" else execution.decode_reserved_bytes)
        with patch.object(F,"scaled_dot_product_attention",op):
            result = GatherSDPAPrefillBackend().prepare_budgeted_dense(
                request,budget,phase=phase,execution=execution)()
        y = result.output
        torch.testing.assert_close(y.double(),oracle,atol=.016,rtol=.02)
        if base is None:
            base = y
            check_workspace(dict(input_lengths=queries,sequence_lengths=sizes,
                requestwise_workspace=result.provider_metrics["workspace_bytes"]),GEOM)
        torch.testing.assert_close(y,base,atol=.016,rtol=.02)
        widths = [c["q_shape"][0] for c in calls]
        assert sum(widths)==len(sizes)
        tokens = sum(c["k_shape"][2]*b for c,b in zip(calls,widths))
        score = h*sum(c["q_shape"][2]*c["k_shape"][2]*b for c,b in zip(calls,widths))
        row[label] = dict(calls=calls, widths=widths, physical_scores=score,
            extra_scores=score-row["logical_scores"], kv_padding=tokens-sum(sizes),
            q_padding=sum(c["q_shape"][2]*b for c,b in zip(calls,widths))-sum(queries),
            kv_gather_bytes=4*kv*d*tokens, gqa_expansion_bytes=4*h*d*tokens,
            mask_bytes=sum(c["mask_bytes"] for c in calls),
            workspace=result.provider_metrics["workspace_breakdown"],
            max_abs_fp64=float((y.double()-oracle).abs().max()),
            max_abs_old=float((y.float()-base.float()).abs().max()))
    return row


@torch.inference_mode()
def probe(suite):
    torch.set_num_threads(1)
    root = suite/"llama"/"p128"
    case, entry = [json.loads((root/(name+".json")).read_bytes()) for name in ("case","entry")]
    prompts, forced = [[len(r[k]) for r in case["requests"]] for k in ("prompt_ids","forced_ids")]
    for k, expected in (("prompt_ids",prompts),("forced_ids",forced)):
        assert [len(r[k]) for r in json.loads((suite/"qwen/p128/case.json").read_bytes())["requests"]]==expected
    n,l = entry["native"], entry["limits"]
    plan = NativeVarlenResearchPlan(target=AttentionTarget(n["sm"]),provider=SDPA,device_index=0,
        geometry=GEOM, page_size=l["page_size"], max_batch_requests=l["max_batch_size"],
        max_visible_length=n["max_context"],max_prefill_tokens=l["prefill_chunk_tokens"],
        max_prefill_batch_tokens=n["prefill_batch_tokens"],workspace_bytes=n["workspace_mib"]<<20)
    grouped = replace(plan,attention_mode="bucketed_sdpa")
    def order(p):
        return list(sequence(p.resolve_service(p.registry()).capability,prompts,forced))
    assert order(plan)==order(grouped)
    source = _examples([p+f for p,f in zip(prompts,forced)],
                       [p+f for p,f in zip(prompts,forced)],GEOM,torch.bfloat16,7253)
    steps = []
    for phase, ids, q, s in order(plan):
        examples = [replace(e,q=e.q[j-i:j],k=e.k[:j],v=e.v[:j])
                    for e,i,j in zip([source[a] for a in ids],q,s,strict=True)]
        steps.append(one(phase,examples,dict(old=plan.execution,new=grouped.execution)))
    totals = {}
    for label in ("old","new"):
        parts = [s[label] for s in steps]
        totals[label] = dict(calls=sum(len(p["calls"]) for p in parts),
            widths=[p["widths"] for p in parts], max_abs_fp64=max(p["max_abs_fp64"] for p in parts),
            max_abs_old=max(p["max_abs_old"] for p in parts),
            peak_provider_bound=max(p["workspace"]["total_bytes"] for p in parts),
            **{k:sum(p[k] for p in parts) for k in ("physical_scores","extra_scores","q_padding",
               "kv_padding","kv_gather_bytes","gqa_expansion_bytes","mask_bytes")})
    outliers=[]
    for sizes,q in [([1025,17],[1025,17]),([512,1024,2048],[1,1,1]),([1025,17],[1,1])]:
        p = replace(grouped,max_batch_requests=len(q),max_visible_length=max(sizes),max_prefill_tokens=max(q),
                    max_prefill_batch_tokens=max(q)*len(sizes),workspace_bytes=1<<31)
        outliers.append(one("decode" if max(q)==1 else "prefill",
            _examples(sizes,q,GEOM,torch.bfloat16,173),dict(old=None,new=p.execution)))
    return dict(scope="CPU BF16 synthetic layer, real p128 lengths. No 8B model or GPU execution.",
                torch=torch.__version__,geometry=GEOM,totals=totals,steps=steps,outliers=outliers)


if __name__=="__main__":
    print(json.dumps(probe(Path(sys.argv[1])),allow_nan=False,indent=2))
