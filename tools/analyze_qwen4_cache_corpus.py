"""Select policies only on six train requests; evaluate the frozen choices on holdout.

Cross-request warmth assumes a persistent model instance (NOT today's B1 CLI).
No TTFT/TPS or GPU implication. Save one row per request/policy/budget/lifecycle.
"""
import argparse,csv,hashlib,json
from pathlib import Path
from tools.qwen4_artifact_identity import sha256
from tools.qwen4_cache_replay import POLICIES,SLOTS,digest,load_snapshot,replay,save


def corpus_analysis(entries,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    paths=[e["name"] for e in entries];prompts=[tuple(e["trace"]["prompt"]) for e in entries]
    if len(paths)!=len(set(paths)) or len(prompts)!=len(set(prompts)):raise ValueError("request or prompt leak")
    if any(e["split"] not in ("train","holdout") or e["trace"]["trajectory"]!="natural_greedy" for e in entries):
        raise ValueError("disjoint greedy trajectories required")
    if len({digest(e["trace"]["identity"]) for e in entries})!=1:raise ValueError("checkpoint mismatch")
    # Stable tie break: declared policy order -> off rather than spend unused capacity.
    summary={};records=[]
    for slots in SLOTS:
        by_split={}
        for split in ("train","holdout"):
            sample=[e for e in entries if e["split"]==split];scores={}
            for pol in POLICIES:
                shared={}
                for k,e in enumerate(sample):
                    for lifetime,state in (("fresh_instance",None),("shared_instance_hypothesis",shared)):
                        r=replay(e["trace"],slots,pol,shared_state=state)
                        row=dict(request=e["name"],split=split,domain=e["domain"],order=k,lifetime=lifetime,**r)
                        records.append(row)
                        if lifetime=="fresh_instance":scores.setdefault(pol,[]).append(r["saved_h2d_bytes"])
            by_split[split]=scores
        train=by_split["train"];hold=by_split["holdout"]
        if train:
            selected=max(POLICIES,key=lambda pol:sum(train[pol]))
            summary[str(slots)]=dict(selected=selected,rule="max total cold saved bytes/train only; declared policy tie order",
                train_total_saved=sum(train[selected]),holdout_per_request_saved=hold.get(selected,[]),
                holdout_worst_saved=min(hold[selected]) if hold else None,
                holdout_best_alternative_total=max((sum(v) for k,v in hold.items() if k!=selected),default=None),
                holdout_win_counts={p:sum(a>b for a,b in zip(hold.get(selected,[]),hold.get(p,[]))) for p in POLICIES})
    with (out/"cache_sweep.csv").open("x",newline="") as f:
        writer=None
        for r in records:
            row=dict(r)
            for k in ("by_phase","by_layer","by_step"):row[k]=json.dumps(row[k],separators=(",",":"))
            if writer is None:writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
            writer.writerow(row)
    save(out/"holdout_summary.json",dict(status="exploratory_CPU_routing_only",train=sum(e["split"]=="train" for e in entries),
        holdout=sum(e["split"]=="holdout" for e in entries),checkpoint=entries[0]["trace"]["identity"],
        sample_lengths={e["name"]:len(e["trace"]["generated"]) for e in entries},policies=summary))
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("oracle-dir","checkpoint","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();frozen=json.loads((a.oracle_dir/"frozen.json").read_text());entries=[];manifest=[]
    exporter=Path(__file__).with_name("capture_qwen4_cache_oracle.py")
    prod=sha256(exporter)
    if prod!=frozen["source_sha256"]:raise ValueError("exporter mismatch")
    if frozen["tokenizer_sha256"]!=sha256(a.checkpoint/"tokenizer-compat/tokenizer.json"):raise ValueError("tokenizer mismatch")
    for i,c in enumerate(frozen["prompts"]):
        filename=f"{i:02}-{c['split']}-{c['domain']}.pt";raw=a.oracle_dir/filename
        if not raw.exists():continue
        # Must match the producer's separately recorded artifact hash, not just
        # a freshly computed hash asserted by the analysis itself.
        h=(a.oracle_dir/(filename+".sha256")).read_text().strip()
        t=load_snapshot(raw,a.checkpoint,h,prod,exporter_file=exporter);r=t["provenance"]["runtime"]
        if (t["prompt"]!=c["prompt_ids"] or t["identity"]!=frozen["checkpoint"] or
            r.get("frozen_manifest_sha256")!=digest(frozen) or not 1<=len(t["generated"])<=16 or
            (len(t["generated"])<16 and t["generated"][-1] not in frozen["eos_ids"]) or
            any(v in frozen["eos_ids"] for v in t["generated"][:-1])):raise ValueError("prompt or trajectory mismatch")
        entries.append(dict(split=c["split"],domain=c["domain"],name=filename,trace=t))
        manifest.append(dict(raw=filename,sha256=h,trace=t["sha256"],prompt_sha256=t["prompt_sha256"],
                             positions=t["positions"],chunks=t["chunks"],generated=t["generated"]))
    if not entries:raise ValueError("no completed requests")
    corpus_analysis(entries,a.out)
    trace_dir=a.out/"traces";trace_dir.mkdir()
    for e in entries:save(trace_dir/(e["name"]+".json"),e["trace"])
    save(a.out/"trace_manifest.json",dict(raw=manifest,frozen_sha256=sha256(a.oracle_dir/"frozen.json"),
                                          exporter_sha256=prod,source="independent_HF_only"))


if __name__=="__main__":main()

