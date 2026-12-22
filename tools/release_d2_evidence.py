"""D2 case and evidence gates. Do not pool owners across machines, cases or phases."""
import math
LIMITS={"max_active","max_batch_requests","max_batch_tokens","prefill_chunk_tokens","page_size","page_count","max_context_tokens"}
FLAGS={"require_multi_prefill","require_chunked_prefill","require_q1_suffix","require_cross_page","require_live_join","require_post_cancel"}
def demand(ok,message):
    if not ok: raise ValueError(message)

def case_check(case,vocab=None):
    demand(case.get("schema")=="cascade.d2.case.v1" and isinstance(case.get("case_id"),str)
           and case["case_id"] and case.get("panel") in ("primary","boundary"),"case schema")
    lim=case["limits"]; rs=case["requests"]; seen=set()
    demand(set(lim)==LIMITS and all(type(x) is int and x>0 for x in lim.values()),"limits")
    demand(isinstance(rs,list) and rs,"missing requests")
    for r in rs:
        rid=r["id"];demand(type(rid) is str and rid and rid not in seen,"duplicate/empty owner");seen.add(rid)
        for f in ("prompt_ids","forced_ids"):
            demand(type(r[f]) is list and r[f] and all(type(x) is int and 0<=x and (vocab is None or x<vocab) for x in r[f]),"tokens")
        t=r.get("admit_tick",0); c=r.get("cancel_tick")
        demand(type(t) is int and t>=0 and (c is None or (type(c) is int and c>t)),"admit/cancel tick")
        demand(len(r["prompt_ids"])+len(r["forced_ids"])+1<=lim["max_context_tokens"],"context reservation")
    if case["panel"]=="primary":
        demand(len(rs)==8 and len({tuple(r["prompt_ids"]) for r in rs})==8 and all(len(r["prompt_ids"])==16 and len(r["forced_ids"])==32 and r.get("cancel_tick") is None for r in rs),"need full 8x16+32")
    a=case.get("assertions",{})
    demand(type(a) is dict and set(a)<=FLAGS|{"required_widths","max_consecutive_prefills"} and
        all(type(a[k]) is bool for k in FLAGS&set(a)) and all(type(x) is int and 0<x<=lim["max_batch_requests"] for x in a.get("required_widths",[])),"assertion")
    if "max_consecutive_prefills" in a:demand(type(a["max_consecutive_prefills"]) is int and a["max_consecutive_prefills"]>=0,"fairness")
    return rs

def validate_runs(case,cap,arm):
    import torch
    rs={r["id"]:r for r in case_check(case)}; raw=cap["raw"]; pos=dict.fromkeys(rs,0); lim=case["limits"]
    demand(cap.get("projection")=="diagnostic_all" and arm in ("teacher","free","serial") and set(raw)==set(rs)==set(cap["terminal"]),"owners/arm")
    gens={};gowners={};widths=set();flags=set();old=set();streak=mx=0;last=-1; emitted={k:[] for k in rs}
    for c in cap["calls"]:
        phase,t,owners=c["phase"],c["tick"],c["owners"]
        demand(type(t) is int and t>last and phase in ("prefill","decode"),"replayed tick");last=t
        demand(0<len(owners)<=(1 if arm=="serial" else lim["max_batch_requests"]) and len(set(owners))==len(owners)
            and set(owners)<=set(rs) and all(len(c[k])==len(owners) for k in ("ids","positions","gens","selected"))
            and sum(map(len,c["ids"]))<=lim["max_batch_tokens"],"actual work budget/owners")
        if phase=="decode":
            widths.add(len(owners))
            if any(rs[k].get("admit_tick",0)>0 for k in owners) and old.intersection(owners) and len(owners)>1:
                flags.add("require_live_join")
            old.update(owners)
            if any(r.get("cancel_tick") is not None and t>=r["cancel_tick"] for r in rs.values()):flags.add("require_post_cancel")
        elif len(owners)>1:flags.add("require_multi_prefill")
        due=c["decode_ready"];demand(type(due) is list and set(due)<=set(rs),"decode-ready")
        streak=streak+1 if phase=="prefill" and due else 0;mx=max(mx,streak)
        for k,ids,pp,g,sel in zip(owners,c["ids"],c["positions"],c["gens"],c["selected"]):
            r=rs[k];p=pos[k];l=len(r["prompt_ids"]);n=len(ids)
            demand(n>0 and pp==list(range(p,p+n)) and len(g)==2 and all(type(x) is int for x in g),"positions/generation")
            demand(gowners.setdefault(g[0],k)==k and (k not in gens or (gens[k][0]==g[0] and gens[k][1]<=g[1])),"stale/aliased owner")
            gens[k]=g
            if arm!="serial":demand(t>=r.get("admit_tick",0) and (r.get("cancel_tick") is None or t<r["cancel_tick"]),"late/cancelled work")
            tok=cap["terminal"][k]["tokens"];seq=r["prompt_ids"]+(tok if arm=="free" else r["forced_ids"])
            demand(ids==seq[p:p+n] and phase==("prefill" if p<l else "decode") and (p+n<=l if p<l else n==1),"wrong prefix or phase")
            if p<l:
                demand(n<=lim["prefill_chunk_tokens"],"chunk bound")
                if p>0:flags.add("require_chunked_prefill")
                if p>0 and n==1 and p+n==l:flags.add("require_q1_suffix")
            if p+n>lim["page_size"]:flags.add("require_cross_page")
            row=raw[k][p+n-1]
            demand(sel==int(row.argmax()),"wrong last-row selection")
            if p>=l or p+n==l:emitted[k].append(sel)
            pos[k]+=n
    for k,r in rs.items():
        z=cap["terminal"][k];m=raw[k];cancel=arm!="serial" and r.get("cancel_tick") is not None
        demand(z["status"]==("cancelled" if cancel else "finished") and z["tokens"]==emitted[k],"terminal/delivery")
        n=len(r["prompt_ids"])+len(r["forced_ids"])
        demand((0<pos[k]<n if cancel else pos[k]==n),"partial or overlong run")
        demand(m.ndim==2 and m.shape[0]==pos[k] and m.shape[1]>=10 and m.dtype==torch.float32
            and m.device.type=="cpu" and torch.isfinite(m).all().item(),"invalid raw rows")
    if arm!="serial":
        a=case.get("assertions",{});demand(set(a.get("required_widths",[]))<=widths,"missing width")
        missing=[k for k in FLAGS if a.get(k) and k not in flags]
        demand(not missing,"missing actual observation: "+str(missing))
        demand("max_consecutive_prefills" not in a or mx<=a["max_consecutive_prefills"],"fairness exceeded")
    return dict(widths=sorted(widths),flags=sorted(flags),rows=pos,max_prefill_streak_while_decode_ready=mx)

def score(rows):
    """Compare raw full vocab; float64 stable signed-log KL; ties ordered by vocabulary ID."""
    import torch
    from tools.qualify_generic_decode import row_gates
    n=top=overlap=badn=errs=ordered=stable=0;kls=[];mc=1.;ma=0.
    for x,y in rows:
        demand(x.shape==y.shape and x.ndim==1 and x.numel()>=10 and x.dtype==y.dtype==torch.float32
               and x.device.type==y.device.type=="cpu" and torch.isfinite(x).all().item() and torch.isfinite(y).all().item(),"raw pair")
        a=x.argsort(descending=True,stable=True)[:10];b=y.argsort(descending=True,stable=True)[:10]
        top+=int(a[0]==b[0]); overlap+=len(set(a[:5].tolist())&set(b[:5].tolist()))
        legacy=row_gates(x[None],y[None],{})[0]
        ordered+=int(not legacy["ordered_top10"]);stable+=int(not legacy["stable_ordered_top10"])
        xx=x.double();yy=y.double();d=(xx-yy).abs();e=legacy["outside"];errs+=e;badn+=int(e>0)
        ma=max(ma,float(d.max()));nx=float(xx.norm());ny=float(yy.norm());demand(nx>0 and ny>0,"undefined cosine")
        mc=min(mc,float((xx/nx)@(yy/ny)));lq=xx.log_softmax(0);lp=yy.log_softmax(0)
        kls.append(float((lp.exp()*(lp-lq)).sum()));n+=1
    demand(n>0,"empty phase");kl=math.fsum(kls)/n
    return dict(rows=n,top1_hits=top,top1_rate=top/n,top5_hits=overlap,top5_overlap=overlap/(5*n),
        mean_kl_hf_to_cascade_nats=kl,min_raw_cosine=mc,max_abs=ma,element_fails=errs,element_failed_rows=badn,
        ordered_top10_fails=ordered,stable_top10_fails=stable,practical_pass=(100*top>=99*n and 100*overlap>=98*5*n
        and kl<=.001 and mc>=.995),strict_pass=(not badn and not ordered and not stable and top==n))

def grade_numbers(case,teacher,hf,serial1,serial2,free):
    import torch
    from tools.qualify_generic_decode import bitwise_equal
    observations={k:validate_runs(case,c,k) for k,c in (("teacher",teacher),("serial",serial1),("free",free))}
    validate_runs(case,serial2,"serial")
    demand(hf["producer"]=="transformers.independent.cache" and set(hf["teacher"])==set(teacher["raw"])
           and set(hf["free"])==set(teacher["raw"]),"invalid independent reference")
    phases={"prefill":[],"decode":[]};nat={};rep={};xserial={}; strict_locations=[]; by_owner={}
    for r in case["requests"]:
        k=r["id"];p=len(r["prompt_ids"]);y=hf["teacher"][k];x=teacher["raw"][k];z=hf["free"][k]
        a=serial1["raw"][k];b=serial2["raw"][k]
        demand(y["inputs"]==r["prompt_ids"]+r["forced_ids"] and y["positions"]==list(range(len(y["inputs"])))
            and y["logits"].shape==a.shape==b.shape and x.shape[1]==a.shape[1] and z["inputs"]==r["prompt_ids"]+z["tokens"][:-1]
            and z["positions"]==list(range(len(z["inputs"]))) and z["logits"].shape==a.shape
            and z["tokens"]==z["logits"][p-1:].argmax(-1).tolist(),"HF prefix/position/vocabulary")
        for witness in (y,z):
            mat=witness["logits"]
            demand(mat.device.type=="cpu" and mat.dtype==torch.float32 and bool(torch.isfinite(mat).all()),
                   "incomplete or nonfinite independent reference")
        demand(y["stop"]=="fixed_trajectory" and z["stop"]=="max_new_tokens_eos_disabled","HF stop identity")
        rep[k]=bitwise_equal(a,b);xserial[k]=bitwise_equal(x,a[:len(x)])
        by_owner[k]={}
        for ph,lo,hi in (("prefill",0,min(p,len(x))),("decode",p,len(x))):
            if hi<=lo:continue
            rr=[(x[i],y["logits"][i]) for i in range(lo,hi)]
            summary=score(rr);by_owner[k][ph]=summary;phases[ph].extend(rr)
            if not summary["strict_pass"]:
                from tools.qualify_generic_decode import row_gates
                for i,gate in enumerate(row_gates(x[lo:hi],y["logits"][lo:hi],{}),lo):
                    if not gate["ok"]:
                        strict_locations.append(dict(owner=k,position=i,phase=ph,gate=gate))

        ca=free["terminal"][k]["tokens"];ref=z["tokens"];common=min(len(ca),len(ref))
        branch=next((j for j in range(common) if ca[j]!=ref[j]),None)
        lim=min(len(free["raw"][k]), p+branch if branch is not None else len(free["raw"][k]))
        nat[k]={"hf_stop":z["stop"],"first_divergent_generated_index":branch,"same_prefix_rows":lim,"after_divergence_scored":False,
                "stop":free["terminal"][k]["status"],"candidate_tokens":ca,"hf_tokens":ref,
                "same_prefix_score":score(zip(free["raw"][k][:lim],z["logits"][:lim])) if lim else None}
    scores={k:score(v) for k,v in phases.items()}
    return dict(phases=scores,by_owner=by_owner,strict_failure_rows=strict_locations,observations=observations,serial_independent_bitwise=rep,batch_vs_serial_bitwise=xserial,
        natural_greedy=nat,strict=all(v["strict_pass"] for v in scores.values()) and all(
        v["first_divergent_generated_index"] is None for v in nat.values()) and all(rep.values()) and all(xserial.values()) and all(
            v["same_prefix_score"] is None or v["same_prefix_score"]["strict_pass"] for v in nat.values()),
        practical=all(v["practical_pass"] for v in scores.values()) and all(rep.values()))

def check_ordinary_projection(full,ordinary):
    """Fail if widening the LM head changed even one original selected row or service-issued token."""
    from tools.qualify_generic_decode import bitwise_equal
    demand(full.get("projection")=="diagnostic_all" and ordinary.get("projection")=="ordinary_selected"
           and full["terminal"]==ordinary["terminal"] and len(full["calls"])==len(ordinary["calls"])
           and set(full["raw"])==set(ordinary["raw"]),"ordinary execution mismatch")
    cursor=dict.fromkeys(full["raw"],0); checked=0
    for a,b in zip(full["calls"],ordinary["calls"]):
        demand(a==b,"ordinary work-item/selected tokens diverged")
        for k,pp in zip(a["owners"],a["positions"]):
            x=full["raw"][k][pp[-1]];y=ordinary["raw"][k][cursor[k]]
            demand(bitwise_equal(x,y),"widened LM-head changed ordinary selected logits")
            cursor[k]+=1;checked+=1
    demand(all(ordinary["raw"][k].shape[0]==v for k,v in cursor.items()),"extra ordinary head rows")
    return checked
