"""Offline Qwen4 B1 expert-cache replay. Bytes are planned transfers, not PCIe."""
import argparse
import csv
import hashlib
import json
from collections import Counter, OrderedDict
from pathlib import Path


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def checked(x,minimum=0):
    if type(x) is not int or x<minimum: raise ValueError("invalid integer")
    return x


def save(path,obj):
    with Path(path).open("x",encoding="utf-8") as f:json.dump(obj,f,separators=(",",":"),allow_nan=False)


def validate(t):
    if t["schema"]!="qwen4.raw_router.v1" or t["sha256"]!=digest({k:v for k,v in t.items() if k!="sha256"}):
        raise ValueError("trace schema/digest mismatch")
    g=t["geometry"]
    for k in ("layers","experts","topk","expert_bytes","vocab","head_bytes","tile_bytes"):checked(g[k],1)
    if len(g["common"])!=g["layers"]+1:raise ValueError("common group coverage")
    for v in g["common"]:checked(v,1)
    chunks=t["chunks"];prompt=t["prompt"];forced=t["forced"];generated=t["generated"]
    if not chunks or not prompt:raise ValueError("empty prompt or steps")
    for c in chunks:checked(c,1)
    for token in prompt+forced+generated:
        if checked(token)>=g["vocab"]:raise ValueError("token outside vocab")
    if t["trajectory"]=="teacher_forced" and not generated:tokens=prompt+forced
    elif t["trajectory"]=="natural_greedy" and generated and not forced:tokens=prompt+generated[:-1]
    else:raise ValueError("invalid trajectory")
    if (sum(chunks)!=len(tokens) or t["positions"]!=list(range(len(tokens))) or
            any(type(v) is not int for v in t["positions"]) or len(t["steps"])!=len(chunks) or t["prompt_sha256"]!=digest(prompt)):
        raise ValueError("invalid positions/chunks/prompt")
    pos=0
    for i,(step,c) in enumerate(zip(t["steps"],chunks)):
        phase="prefill" if pos<len(prompt) else "decode"
        if (checked(step["step"])!=i or step["phase"]!=phase or checked(step["start"])!=pos or
                len(step["layers"])!=g["layers"] or (phase=="decode" and c!=1 and t["trajectory"]!="teacher_forced") or
                (phase=="prefill" and pos+c>len(prompt))):raise ValueError("invalid step/layers/phase")
        for j,layer in enumerate(step["layers"]):
            rows=layer["ids"]
            if j!=checked(layer["layer"]) or len(rows)!=c:raise ValueError("invalid layer/rows")
            for row in rows:
                if (len(row)!=g["topk"] or len(set(row))!=g["topk"] or
                        any(checked(e)>=g["experts"] for e in row)):raise ValueError("invalid raw top-k")
        pos+=c
    return t


def geometry(config,head_rows=4096):
    from layer_streaming.qwen4_text_weights import qwen4_text_weight_specs
    from math import prod
    c=config["text_config"];layers=len(c["layer_types"]);groups=[0]*(layers+1)
    spec=qwen4_text_weight_specs(config);width={"float32":4,"bfloat16":2}
    for key,(shape,dtype) in spec.items():
        if ("mlp.experts." in key or ".ple_embedding." in key or
                key in ("lm_head.weight","model.language_model.embed_tokens.weight")):continue
        j=int(key.split(".layers.")[1].split(".")[0]) if ".layers." in key else layers
        groups[j]+=prod(shape)*width[dtype]
    shape,dt=spec["lm_head.weight"];b=width[dt]
    return dict(layers=layers,topk=c["num_experts_per_tok"],experts=c["num_experts"],
        vocab=c["vocab_size"],common=groups,head_bytes=prod(shape)*b,tile_bytes=min(checked(head_rows,1),shape[0])*shape[1]*b,
        expert_bytes=3*b*c["hidden_size"]*c["moe_intermediate_size"])

def make_trace(d,tables,g,provenance):
    import torch
    chunks=d["chunks"];steps=[];pos=0
    if len(tables)!=len(chunks):raise ValueError("incomplete trace")
    for i,(pairs,n) in enumerate(zip(tables,chunks)):
        items=list(pairs.items()) if isinstance(pairs,dict) else list(pairs);table=dict(items)
        if len(items)!=len(table):raise ValueError("duplicate trace keys")
        expected={f"layer.{j}.router_ids" for j in range(g["layers"])}
        if {k for k in table if k.endswith(".router_ids")}!=expected:raise ValueError("missing/unexpected router layers")
        ordered=[k for k,_ in items if k.endswith(".router_ids")]
        if ordered!=[f"layer.{j}.router_ids" for j in range(g["layers"])]:raise ValueError("router layer capture order")
        layers=[]
        for j in range(g["layers"]):
            ids=table[f"layer.{j}.router_ids"];w=table[f"layer.{j}.router_weights"]
            if (ids.dtype!=torch.int64 or list(ids.shape)!=[n,g["topk"]] or
                    ids.device.type!="cpu" or w.device.type!="cpu" or w.shape!=ids.shape or
                    not w.is_floating_point() or not torch.isfinite(w).all()):raise ValueError("invalid route tensors")
            h=hashlib.sha256(bytes(w.contiguous().view(torch.uint8).flatten().tolist())).hexdigest()
            layers.append(dict(layer=j,ids=ids.tolist(),weights_dtype=str(w.dtype),weights_sha256=h))
        steps.append(dict(step=i,start=pos,phase="prefill" if pos<len(d["input_ids"]) else "decode",layers=layers))
        pos+=n
    gen=d.get("generated_ids",[])
    t=dict(schema="qwen4.raw_router.v1",geometry=g,identity=d["identity"],provenance=provenance,
        prompt=d["input_ids"],prompt_sha256=digest(d["input_ids"]),forced=d["forced_continuation"],generated=gen,
        trajectory="natural_greedy" if gen else "teacher_forced",chunks=chunks,positions=d["positions"],steps=steps)
    return validate(dict(t,sha256=digest(t)))


def load_snapshot(raw,checkpoint,expected_sha,producer,*,source_root=None,exporter_file=None,historical_run=None,report_sha=None):
    import torch
    from tools.qwen4_artifact_identity import sha256,checkpoint_identity,qwen4_source_fingerprint
    raw=Path(raw);ckpt=Path(checkpoint)
    if sha256(raw)!=expected_sha:raise ValueError("snapshot digest mismatch")
    d=torch.load(raw,weights_only=True,map_location="cpu")
    if d["identity"]!=checkpoint_identity(ckpt):raise ValueError("checkpoint receipt mismatch")
    prov=d.get("provenance",{});files={raw.name:expected_sha}
    head_rows=4096;tile_evidence="canonical modeled Cascade head_rows=4096, not observed HF pack submissions"
    if prov.get("producer")=="cascade.qwen4":
        report=raw.parent/"report.json"
        if report_sha is None or sha256(report)!=report_sha:raise ValueError("supply matching simulator report hash")
        rr=json.loads(report.read_text())
        if rr.get("raw_sha256")!=expected_sha or rr.get("provenance")!=prov or rr.get("identity")!=d["identity"]:
            raise ValueError("raw/report linkage mismatch")
        head_rows=checked(rr["budget"]["transfer"]["head_rows"],1)
        files[report.name]=report_sha;tile_evidence="recorded simulator transfer plan"
        if source_root is None:
            actual_source=qwen4_source_fingerprint(prov["runner"])
        else:
            from tools.qwen4_artifact_identity import source_fingerprint
            runners=("tools/qwen4_streaming_research.py","tools/replay_qwen4_stream_cpu.py")
            if prov["runner"] not in runners:raise ValueError("unrecognized Cascade runner")
            modules=("qwen4_streaming","qwen4_transfer","qwen4_text_weights","qwen4_text_cpu","qwen4_paged_state",
                     "state_resources","qwen4_streaming_binding","entry_binding","backend_plan","batch_scheduler",
                     "chat","batch_schedule","batch_generation","model_registry")
            source_files=[prov["runner"],"tools/qwen4_artifact_identity.py"]+["layer_streaming/"+m.lower()+".py" for m in modules]
            # Newer producer trees may also bind transfer-ledger code. Select
            # among explicit versioned identities, never infer the claimed hash.
            variants=[source_files]
            ledger="layer_streaming/qwen4_transfer_ledger.py"
            if (Path(source_root)/ledger).is_file():variants.append(source_files+[ledger])
            dispatch="layer_streaming/qwen4_dispatch.py"
            if (Path(source_root)/ledger).is_file() and (Path(source_root)/dispatch).is_file():
                variants=[source_files+[ledger,dispatch]]
            computed={source_fingerprint(Path(source_root),v) for v in variants}
            if producer not in computed:raise ValueError("source files differ from actual receipt")
            actual_source=producer
        if (prov.get("mode")!="cpu_simulation" or prov.get("device")!="sim" or
                prov.get("source_sha256")!=producer or actual_source!=producer):
            raise ValueError("sim source/runtime provenance differs")
        expected=[f"trace_step_{i:04d}.pt" for i in range(len(d["chunks"]))]
        if set(d["trace_digests"])!=set(expected):raise ValueError("missing trace receipt")
        tables=[]
        for name in expected:
            h=sha256(raw.parent/name)
            if h!=d["trace_digests"][name]:raise ValueError("step file changed")
            files[name]=h;tables.append(torch.load(raw.parent/name,weights_only=True,map_location="cpu"))
    elif (prov.get("oracle")=="HF eager CPU" and prov.get("transformers")=="5.27.0" and
            prov.get("torch")=="2.8.0+cpu" and prov.get("dtype")=="bfloat16"):
        if exporter_file is None or sha256(exporter_file)!=producer:raise ValueError("HF exporter file/hash mismatch")
        if not prov.get("exporter_sha256"):
            if historical_run is None or source_root is None:raise ValueError("historical raw needs external run receipt")
            import subprocess,re
            run=Path(historical_run);checks={}
            for line in (run/"SHA256SUMS").read_text().splitlines():
                h,name=line.split(maxsplit=1);name=name.strip()
                if name in checks:raise ValueError("duplicate historical artifact key")
                checks[name]=h
            if (checks.get(str(raw.resolve().relative_to(run.resolve())))!=expected_sha or
                    sha256(run/"oracle-head.txt")!=checks.get("oracle-head.txt")):
                raise ValueError("historical run checksum mismatch")
            commit=(run/"oracle-head.txt").read_text().strip()
            if not re.fullmatch(r"[0-9a-f]{40}",commit):raise ValueError("invalid historical oracle HEAD")
            pinned=subprocess.check_output(["git","-C",str(source_root),"show",commit+":tools/export_qwen4_hf_cpu.py"])
            if hashlib.sha256(pinned).hexdigest()!=producer:raise ValueError("pinned historical exporter mismatch")
            files.update(historical_run_sha256=sha256(run/"SHA256SUMS"),historical_oracle_commit=commit)
        if prov.get("exporter_sha256",producer)!=producer:raise ValueError("HF exporter receipt mismatch")
        tables=d["trace"]
        # Historical HF did not embed exporter hashes. Verify actual source file
        # against its pinned Git object via a separate run receipt before export.
        if len(producer)!=64 or any(c not in "0123456789abcdef" for c in producer):raise ValueError("producer digest")
    else:raise ValueError("unsupported producer")
    config=json.loads((ckpt/"config.json").read_text())
    from tools.compare_qwen4_artifacts import canonical_qwen4_types
    if canonical_qwen4_types(d.get("trace_layer_types"))!=canonical_qwen4_types(config["text_config"]["layer_types"]) or d.get("trace_scope") not in ("routes","full"):
        raise ValueError("model layer types or trace scope differs")
    generated=d.get("generated_ids",[])
    if prov.get("producer")=="cascade.qwen4":
        expected="greedy_scheduler_B1" if generated else None
        if (expected and d.get("sampling")!=expected) or (not expected and d.get("sampling") not in
                ("teacher_forced_direct_same_binding","teacher_forced_direct_cpu_replay")):
            raise ValueError("trajectory label mismatch")
    elif generated and d.get("sampling")!="independent_HF_greedy":
        raise ValueError("unrecognized HF trajectory")
    return make_trace(d,tables,geometry(config,head_rows=head_rows),
                      dict(kind="cpu_snapshot",runtime=prov,files=files,producer_sha256=producer,head_rows=head_rows,tiling=tile_evidence))

POLICIES=("off","global_lru","per_layer_lru","fixed_common","fixed_head","fixed_head_tiles")
SLOTS=(0,128,256,319,320,512)


def allocation(g,slots,policy):
    b=slots*g["expert_bytes"]
    if policy in ("off","global_lru","per_layer_lru"):return (0 if policy=="off" else slots,0)
    if policy=="fixed_head":fixed=g["head_bytes"] if b>=g["head_bytes"] else 0
    elif policy=="fixed_head_tiles":
        fixed=g["head_bytes"] if b>=g["head_bytes"] else b//g["tile_bytes"]*g["tile_bytes"]
    elif policy=="fixed_common":
        fixed=0
        for size in g["common"]:  # fixed layer order; never fit on holdout
            if fixed+size<=b:fixed+=size
    else:raise ValueError("unknown policy")
    return 0,fixed


def replay(t,slots,policy,*,warm=False,group_sink=None,shared_state=None):
    """Warm = one priming execution of this same request, not service traffic."""
    t=validate(t);checked(slots);g=t["geometry"];size=g["expert_bytes"];n=g["layers"]
    cap,fixed=allocation(g,slots,policy)
    buckets=[OrderedDict() for _ in range(n if policy=="per_layer_lru" else 1)];seen=set()
    state_key=digest([t["identity"],g,policy,slots])
    continuing=False
    if shared_state is not None:
        if warm:raise ValueError("choose warm-repeat or chronological shared instance, not both")
        if shared_state:
            if shared_state["key"]!=state_key:raise ValueError("instance/checkpoint/geometry/policy changed")
            buckets,seen=shared_state["buckets"],shared_state["seen"];continuing=True
        else:shared_state.update(key=state_key,buckets=buckets,seen=seen)
    def one(collect):
        total=Counter();ph={};step_stats=[];by_layer=[Counter() for _ in range(n)]
        for step in t["steps"]:
            step_stats.append(Counter())
            for layer in step["layers"]:
                j=layer["layer"];rows=layer["ids"];uniq=sorted({eid for row in rows for eid in row})
                bucket=buckets[j] if policy=="per_layer_lru" else buckets[0]
                limit=cap//n+(j<cap%n) if policy=="per_layer_lru" else cap
                hit=[];miss=[];s=Counter(logical=sum(map(len,rows)),demands=len(uniq))
                for eid in uniq:
                    key=(j,eid)
                    if key in bucket:bucket.move_to_end(key);hit.append(eid)
                    else:
                        miss.append(eid);s["reloads"]+=int(key in seen)
                        if limit:
                            if len(bucket)>=limit:bucket.popitem(last=False);s["evictions"]+=1
                            bucket[key]=True;s["fills"]+=1
                    seen.add(key)
                s.update(hits=len(hit),misses=len(miss));total.update(s);by_layer[j].update(s);step_stats[-1].update(s)
                ph.setdefault(step["phase"],Counter()).update(s)
                if collect and group_sink is not None:
                    group_sink.append(dict(step=step["step"],layer=j,phase=step["phase"],ordered_unique_expert_ids=uniq,
                                           hit_expert_ids=hit,miss_expert_ids=miss))
        return total,ph,by_layer,step_stats
    if warm:one(False)
    s,ph,layers,step_stats=one(True);steps=len(t["steps"]);init=0 if warm or continuing else fixed
    # Fixed candidates retain existing packing granularity (one pack/block).
    fixed_groups=[]
    if policy.startswith("fixed_head") and fixed:
        fixed_groups=[min(g["tile_bytes"],fixed-i) for i in range(0,fixed,g["tile_bytes"])]
    elif policy=="fixed_common":
        for group in g["common"]:
            if sum(fixed_groups)+group<=slots*size:fixed_groups.append(group)
    head_tiles=(g["head_bytes"]+g["tile_bytes"]-1)//g["tile_bytes"]
    fixed_full_submits=len(g["common"])+head_tiles
    for i,row in enumerate(step_stats):
        fixed_step=sum(g["common"])+g["head_bytes"]-(0 if i==0 and init else fixed)
        row["tracked_h2d_bytes"]=row["misses"]*size+fixed_step
        row["planned_pack_submissions"]=row["misses"]+fixed_full_submits-(0 if i==0 and init else len(fixed_groups))
    fixed_bytes=(sum(g["common"])+g["head_bytes"]-fixed)*steps+init
    saved=s["hits"]*size+fixed*steps-init
    return dict(policy=policy,slots=slots,cache_state="same_request_repeated_warm" if warm else ("hypothetical_cross_request_warm" if continuing else "empty_cold"),
        scope="expert+common+head; excludes embeddings/PLE/control; logical, not PCIe",
        budget_bytes=slots*size,allocated_policy_bytes=cap*size+fixed,unused_bytes=slots*size-cap*size-fixed,init_fixed_bytes=init,
        fixed_groups_selected=len(fixed_groups),tracked_h2d_unit="logical_bytes",
        peak_tracked_step_bytes=max(row["tracked_h2d_bytes"] for row in step_stats),
        planned_pack_submissions=sum(row["planned_pack_submissions"] for row in step_stats),
        fixed_positive_saving_step=(2 if init else 1) if fixed and (steps>1 or not init) else None,
        demand_count=s["demands"],logical_expert_bytes=s["logical"]*size,unique_expert_bytes=s["demands"]*size,
        hit_bytes=s["hits"]*size,miss_bytes=s["misses"]*size,hits=s["hits"],misses=s["misses"],
        reloads=s["reloads"],evictions=s["evictions"],d2d_cache_fill_bytes=s["fills"]*size,d2d_fill_submissions=3*s["fills"],
        fixed_transfer_bytes=fixed_bytes,tracked_h2d_bytes=s["misses"]*size+fixed_bytes,saved_h2d_bytes=saved,
        saved_per_budget_gib=saved/(slots*size/(2**30)) if slots else None,
        net_h2d_saved_per_generated_token=saved/len(t["generated"]) if t["generated"] else None,
        by_phase=ph,by_layer=layers,by_step=step_stats)


def main():
    p=argparse.ArgumentParser(description=__doc__);sp=p.add_subparsers(dest="command",required=True)
    q=sp.add_parser("export")
    for k in ("raw","checkpoint","expected-sha","producer-sha","out"):q.add_argument("--"+k,required=True)
    q.add_argument("--source-root");q.add_argument("--exporter-file");q.add_argument("--historical-run");q.add_argument("--report-sha")
    s=sp.add_parser("sweep");s.add_argument("--traces",nargs="+",required=True);s.add_argument("--out",required=True)
    a=p.parse_args()
    if a.command=="export":
        save(a.out,load_snapshot(a.raw,a.checkpoint,a.expected_sha,a.producer_sha,source_root=a.source_root,exporter_file=a.exporter_file,historical_run=a.historical_run,report_sha=a.report_sha));return
    with open(a.out,"x",newline="") as f:
        writer=None
        for path in a.traces:
            t=validate(json.loads(Path(path).read_text()))
            for slots in SLOTS:
                for policy in POLICIES:
                    for warm in (False,True):
                        row=dict(trace=t["sha256"],prompt=t["prompt_sha256"],trajectory=t["trajectory"],
                                 **replay(t,slots,policy,warm=warm))
                        for k in ("by_phase","by_layer","by_step"):row[k]=json.dumps(row[k])
                        if writer is None:writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
                        writer.writerow(row)


if __name__=="__main__":main()
