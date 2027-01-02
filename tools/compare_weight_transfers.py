"""B4: independently freeze the loaded plan before observed serial and packed Decode."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from layer_streaming.transfer_compare import check_dense_sharing,require,expected
from layer_streaming.benchmarking import comparison_fingerprint as fingerprint

def compare(panel,plan):
    require(panel["schema"]=="cascade.b4.panel.v2" and panel["plan_sha256"]==fingerprint(plan),"missing or substituted frozen plan")
    expected(plan)
    serial=[];packed=panel["packed"];ids=list(packed["request_ids"])
    require(len(ids)==len(packed["starts"])==len(panel["serial"])==len(panel["packed_prefixes"]),"missing packed owners or starts")
    originals=[arm["receipt"]["request_ids"] for arm in panel["serial"]]
    require(all(len(rr)==1 for rr in originals) and len({rr[0] for rr in originals})==len(ids) and
            not set(ids).intersection(rr[0] for rr in originals),"not independent serial executions")
    for i,arm in enumerate(panel["serial"]):
        r=arm["receipt"];prefix=arm["prefix"]
        require(len(r["request_ids"])==1 and list(r["starts"])==[packed["starts"][i]] and prefix and len(prefix)==r["starts"][0]+1
                and prefix==panel["packed_prefixes"][i] and all(type(t) is int and t>=0 for t in prefix),"unmatched actual decode prefix")
        c=deepcopy(r);old=c["request_ids"][0];c["request_ids"]=[ids[i]]
        for e in c["entries"]:
            for launches in e["consumers"].values():
                for j,(rr,m) in enumerate(launches):
                    require(list(rr)==[old],"wrong serial consumer");launches[j]=([ids[i]],m)
        serial.append(c)
    return check_dense_sharing(serial,packed,plan=plan)

def capture(svc,identity,requests,out):
    from .b4_capture import freeze,watched
    from layer_streaming.entry_manifest import execute_requests
    from .d3_benchmark import save
    plan=freeze(svc,identity);save(out/"frozen-plan.json",plan)
    b=[dict(prompt_tokens=x["input_ids"],eos_token_ids=[],sampling={"top_k":1,"max_new_tokens":x["max_new_tokens"]}) for x in requests]
    with watched(svc) as (log,seen):
        def run(items):
            prev=len(log);rr=execute_requests(svc,identity,items)["results"]
            require(len(rr)==len(items) and not svc.cleanup_errors,"failed release or missing response")
            for row,body in zip(rr,items):
                require(row["status"]=="finished" and len(row["token_ids"])==body["sampling"]["max_new_tokens"] and
                        seen.get(row["request_id"])==body["prompt_tokens"]+row["token_ids"][:-1],"executed prefix and served tokens disagree")
            return rr,log[prev:]
        single=[run([body]) for body in b];batch,calls=run(b)
        require([v[0][0]["token_ids"] for v in single]==[r["token_ids"] for r in batch],"serial vs packed output drift")
        lookup={r["request_id"]:i for i,r in enumerate(batch)}
        require(len(lookup)==len(batch),"duplicate served owners")
        target=next((r for r,_ in calls if len(r["request_ids"])==len(batch) and set(r["request_ids"])==set(lookup)),None)
        require(target is not None,"no actual Decode work item contained all offered requests")
        prefixes=[];arms=[]
        for rid,pos in zip(target["request_ids"],target["starts"]):
            i=lookup[rid];srows,records=single[i];sid=srows[0]["request_id"]
            matches=[r for r,_ in records if list(r["request_ids"])==[sid] and list(r["starts"])==[pos]]
            require(len(matches)==1,"no unique independently executed matching position")
            prefixes.append(list(seen[rid][:pos+1]));arms.append({"prefix":list(seen[sid][:pos+1]),"receipt":matches[0]})
        panel=dict(schema="cascade.b4.panel.v2",plan_sha256=fingerprint(plan),packed=target,packed_prefixes=prefixes,serial=arms,
                   output_ids=[r["token_ids"] for r in batch],workload=requests)
        save(out/"panel.json",panel)
    result=compare(panel,plan)
    result.update(live_capture="real CUDA completed streamed transformer copies only; not PCIe or numerical qualification")
    save(out/"comparison.json",result)
    return result

def main(argv=None):
    from .d3_benchmark import read,save
    p=argparse.ArgumentParser(description=__doc__);subs=p.add_subparsers(dest="action",required=True)
    g=subs.add_parser("grade");g.add_argument("--plan",required=True,type=Path);g.add_argument("--panel",required=True,type=Path)
    g.add_argument("--output",required=True,type=Path)
    c=subs.add_parser("capture");c.add_argument("--manifest",required=True,type=Path);c.add_argument("--workload",required=True,type=Path)
    c.add_argument("--output",required=True,type=Path);c.add_argument("--allow-cuda",action="store_true")
    a=p.parse_args(argv)
    if a.action=="grade":save(a.output,compare(read(a.panel),read(a.plan)));return 0
    if not a.allow_cuda:p.error("explicit --allow-cuda required; no device queried")
    from .d3_capture import workload
    from layer_streaming.entry_manifest import load_manifest,serve_manifest,NATIVE
    req=workload(read(a.workload));m=load_manifest(a.manifest)
    require(m.profile==NATIVE and len(req)>=2 and all(x["max_new_tokens"]>=2 for x in req),"need Native manifest and multiple Decode requests")
    a.output.mkdir(exist_ok=False,parents=True)
    serve_manifest(m,on_ready=lambda svc,ident:capture(svc,ident,req,a.output))
    return 0

if __name__=="__main__":raise SystemExit(main())
