"""Protected, same-work 70B load probes. Never certify throughput with this entry."""
import argparse
from pathlib import Path

from .l40s_large import INPUT, OUTPUT, MODEL
from .practical_device import require
from .practical_launch import load,save
from .t07_selection import POLICY, digest
from .t08_plan import large_controls, check_host
from .t08_protocol import PERFORMANCE
from .t08_deployment import attest, receipt
from .t08_topology import normalize
from .t08_lease import SHAPES


def natural_requests(checkpoint, width, length):
    """Fixed natural 128-token prompts shared by load probes and separate timing studies."""
    from transformers import AutoTokenizer
    from .t08_model import validate_members
    config=load(Path(checkpoint)/"config.json")
    require(type(width) is int and width>0 and type(length) is int and length>0
            and INPUT+length<=config["max_position_embeddings"], "invalid natural workload shape")
    codec=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True,trust_remote_code=False,use_fast=True)
    requests=[]
    topics=("water","sand","snow","wind")
    for i in range(1,width+1):
        topic=topics[i-1] if i<=len(topics) else f"sample number {i} of sea spray"
        text=f" Explain how {topic} travels from the ocean to a mountain lake."*32
        prompt=codec.encode(text,add_special_tokens=True)[:INPUT]
        require(len(prompt)==INPUT,"short prompt")
        validate_members(codec, config, prompt, check_bos=True)
        requests.append(dict(id=i,prompt=prompt,max_new_tokens=length,eos_token_ids=[],seed=0,at=0))
    require(len(requests)==width and len({tuple(r["prompt"]) for r in requests})==len(requests),
            "missing simultaneous work")
    return requests


def build(checkpoint, control, prefix, depth, layers, seconds, *, long_output=False,
          width=None, split=None, lanes=None, resident_layer_ids=None, topology=None):
    require(control in PERFORMANCE["order"] and type(long_output) is bool and
            type(seconds) is int and seconds>600,"invalid load probe")
    count=load(checkpoint/"config.json")["num_hidden_layers"]
    if topology is not None:
        topology=normalize(topology,count)
        require(layers is None or list(layers)==topology["layer_counts"],"conflicting logical cuts")
        layers=topology["layer_counts"]
        if control!="single-natural":
            require(not topology["local"] and len(topology["ranks"])>1,
                    "distributed load controls require distinct workers")
    if split is None:
        split=2 if lanes is None else lanes
    if control=="single-natural" and layers is not None and len(layers)==1:
        require(list(layers)==[count],"missing layers in single-device control")
        layers=None
    length=PERFORMANCE["output_tokens"] if long_output else OUTPUT
    controls=large_controls(checkpoint,prefix,split,depth=depth,cuts=layers,output_tokens=length,
                            width=width,lanes=lanes,resident_layer_ids=resident_layer_ids)
    group,=[c for c in controls["controls"] if c["control"]==control]
    work=group["work"]
    requests=natural_requests(checkpoint,work["max_active"],length)
    work.update(checkpoint=str(checkpoint),device="cuda",requests=requests,actions=[],observe=True,
                timeout_seconds=300,startup_seconds=600,diagnostic=False,capture_activations=True,capture_logits=True)
    plan=dict(schema="t08.job.v1",scene="load-control",model="large",control=control,role="free-ordinary",
                mode="dual-single" if control=="single-natural" else "dual-pp",arm="D",precision=POLICY,
                ranks=group["ranks"],work=work,resources=group["resources"],seconds=seconds,
                matrix_bytes_per_round=group["matrix_bytes_per_round"],microbatches=group["microbatches"],
                per_pass=group["per_pass"],inputs=digest(requests),qualification=False)
    if topology is not None:
        if control=="single-natural":
            topology=normalize(dict(topology,ranks=topology["ranks"][:1],
                                    layer_counts=work["layer_counts"],local=False),count)
        plan.update(mode="pipeline",topology=topology)
    elif len(group["ranks"])!=SHAPES[plan["mode"]][1]:
        # Shape-only studies cannot create a new lease by changing the cut list.
        plan.update(mode="pipeline",requires_topology=True)
    return plan


def replay(root,plan):
    from .t08_physical import verify
    from .t08_score import tensor
    session=root/"session"
    folder=session/"run"
    spec=load(session/"job.json")
    report=verify(folder,spec)
    total=spec["requests"][0]["max_new_tokens"]
    blocks=plan["microbatches"]
    sizes=spec["cohort_sizes"]
    vocab=load(Path(spec["checkpoint"])/"config.json")["vocab_size"]
    outputs={r["id"]:[] for r in spec["requests"]}
    require(sizes==plan["work"]["cohort_sizes"] and len(sizes)==blocks and sum(sizes)==len(outputs)
            and digest(spec["requests"])==plan["inputs"] and len(report["work"])==total*blocks
            and report["delivered"]==total*len(outputs),"different performance workload")
    for i,row in enumerate(report["work"]):
        width=sizes[i%blocks]
        offset=sum(sizes[:i%blocks])
        require(row["ids"]==list(outputs)[offset:offset+width] and
                row["phase"]==("prefill" if i<blocks else "decode") and
                row["starts"]==[0 if i<blocks else INPUT+i//blocks-1]*width and
                row["lengths"]==[INPUT if i<blocks else 1]*width and
                row["step"]==i//spec["max_inflight"] and row["h2d"]==plan["per_pass"] and
                sum(row["h2d"])*blocks==plan["matrix_bytes_per_round"],"changed schedule or payload")
        logits=tensor(folder/f"logits-{i}.pt")
        require(tuple(logits.shape)==(width,vocab),"missing selected rows")
        for k,token in zip(row["ids"],logits.argmax(-1).tolist(),strict=True):
            outputs[k].append(token)
    for row in load(folder/"result.json")["requests"]:
        require(row["tokens"]==outputs[row["id"]],"changed 70B deliveries")
    matrix=sum(sum(row["h2d"]) for row in report["work"])
    vocab_bytes=sum(sum(row["vocab_h2d"]) for row in report["work"])
    initial=sum(r["budget"]["gpu_resident_bytes"] for r in plan["ranks"])
    communication=report["activation_bytes"]+report["candidate_bytes"]
    return dict(report,scope="LOAD_ONLY",physical_pcie_bytes=None,delivered_tokens=outputs,
                initial_resident_arena_bytes=initial,
                transformer_bytes_per_token=matrix/report["delivered"],
                vocabulary_bytes_per_token=vocab_bytes/report["delivered"],
                streamed_weight_bytes_per_token=(matrix+vocab_bytes)/report["delivered"],
                activation_and_candidate_bytes_per_token=communication/report["delivered"])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=("plan","run"))
    ap.add_argument("--root",required=True,type=Path)
    ap.add_argument("--kit",type=Path)
    ap.add_argument("--control",choices=PERFORMANCE["order"],required=True)
    ap.add_argument("--prefix",type=int)
    ap.add_argument("--resident-layer-ids",type=int,nargs="+")
    ap.add_argument("--topology",type=Path)
    ap.add_argument("--width",type=int,help="simultaneous requests")
    ap.add_argument("--split",type=int,help="microbatches per round")
    ap.add_argument("--lanes",type=int,help="maximum in-flight depth of the pipelined control")
    ap.add_argument("--depth",type=int,default=2,choices=(0,2))
    ap.add_argument("--layers",type=int,nargs="+")
    ap.add_argument("--long-output",action="store_true")
    ap.add_argument("--seconds",type=int,default=5400)
    ap.add_argument("--permit",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    live=a.action=="run"
    require(not a.out.exists() and a.seconds>600 and (not live or (a.kit and a.permit)),
            "fresh output and frozen lease required")
    proof=attest(a.root,a.kit,"large",live=live) if a.kit else None
    path=a.root.resolve()/"models"/MODEL
    prefix=a.prefix if a.prefix is not None else (0 if a.resident_layer_ids is not None else 16)
    plan=build(path,a.control,prefix,a.depth,a.layers,a.seconds,long_output=a.long_output,
               width=a.width,split=a.split,lanes=a.lanes,resident_layer_ids=a.resident_layer_ids,
               topology=load(a.topology) if a.topology else None)
    require(not live or not plan.get("requires_topology"),"supply the exact authorized process topology")
    if proof:
        require(proof["checkpoint"]==str(path),"wrong 70B root")
        plan["installation"]=proof
    a.out.mkdir(parents=True,mode=0o700)
    save(a.out/"plan.json",plan)
    print("plan_sha256",digest(plan))
    if live:
        from .t08_lease import supervise
        from .t08_replay import inspect
        session=a.out/"session"
        try:
            supervise(a.permit,plan,session,lambda lease:check_host(plan,lease,a.out))
            from .practical_launch import digest as file_digest
            save(a.out/"replay.json",inspect(a.out,plan,permit_sha256=file_digest(a.permit)))
        finally:
            if session.is_dir():
                save(a.out/"evidence-index.json",receipt(session))


if __name__=="__main__":
    main()
