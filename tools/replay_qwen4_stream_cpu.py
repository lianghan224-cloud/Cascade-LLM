"""Replay true streaming compute with simulated transfer and real CPU tensor pages.

No CUDA path in this test driver. Pass an HF oracle from a SEPARATE environment.
"""
import argparse
import json
from pathlib import Path
import os


if __package__:
    from .qwen4_artifact_identity import checkpoint_identity, qwen4_run_provenance
else:
    from qwen4_artifact_identity import checkpoint_identity, qwen4_run_provenance


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--ref",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--test-poison-history",action="store_true")
    p.add_argument("--test-swap-expert-slices",action="store_true")
    a=p.parse_args()
    if a.out.exists() or os.environ.get("CUDA_VISIBLE_DEVICES")!="-1":
        raise ValueError("new output and hidden devices required")
    import torch
    from layer_streaming.qwen4_text_weights import Qwen4TextTensorStore
    from layer_streaming.qwen4_transfer import plan_transfer,make_transport
    from layer_streaming.qwen4_streaming import Qwen4StreamingExecutor
    from layer_streaming.qwen4_paged_state import QSAPagePool
    from layer_streaming.state_resources import StateCoordinator,StateSpec
    r=torch.load(a.ref,map_location="cpu",weights_only=True)
    ids=r["input_ids"]+r["forced_continuation"]; chunks=r["chunks"]
    c=json.loads((a.checkpoint/"config.json").read_text())
    identity=checkpoint_identity(a.checkpoint)
    if r.get("identity")!=identity:raise ValueError("HF ref and simulated checkpoint differ")
    tc=c["text_config"]; dtype=torch.bfloat16; page_size=4
    trace=[]; capture={}; out=[]; pos=0
    def observe(k,t):
        if r.get("trace_scope")=="routes" and not k.endswith((".router_ids",".router_weights")):return
        if k in capture:raise ValueError("duplicate stream observation: "+k)
        capture[k]=t.detach().cpu().contiguous().clone()
    transport=make_transport(plan_transfer(c,slots=2,head_rows=128,max_prefill_tokens=max(chunks)),
                             device="sim")
    pool=QSAPagePool(tc["layer_types"],pages=(len(ids)+page_size-1)//page_size,
                     page_size=page_size,kv_heads=tc["num_key_value_heads"],head_dim=tc["head_dim"],
                     dtype=dtype,device="cpu")
    coord=StateCoordinator([StateSpec("request",fixed=1)],{"request":1})
    lease=coord.reserve(1,len(ids))
    with Qwen4TextTensorStore(a.checkpoint,c) as store,torch.inference_mode():
        exe=Qwen4StreamingExecutor(store,c,transport=transport,dtype=dtype,max_context=len(ids),
                                   head_rows=128,trace=observe if r["trace"] else None)
        if a.test_swap_expert_slices:
            read_expert=exe.index.expert
            def swapped(layer,eid):
                values=dict(read_expert(layer,eid))
                return [("gate",values["up"]),("up",values["gate"]),("down",values["down"])]
            exe.index.expert=swapped
        for count in chunks:
            step,old=coord.begin(lease,pos,count); tx=pool.begin(step)
            tx.mark_submitted();coord.mark_submitted(step)
            capture.clear()
            if a.test_poison_history and pos==chunks[0]:
                # Deliberately wrong history in this private CPU diagnostic only.
                old=dict(old); hist,carry=old[0,"attention"]
                old[0,"attention"]=(hist,torch.full_like(carry,100.0))
            try:
                logits,states,done=exe.step(torch.tensor([ids[pos:pos+count]]),position=pos,
                                             previous_state=old or {},pages=tx)
                coord.publish(step,states,wait=lambda:tx.commit(wait=done.wait))
            except BaseException as err:
                if not pool.snapshot()["quarantined"]:tx.quarantine(err,exe,old)
                if not coord.snapshot()["quarantined"]:coord.quarantine(step,err,tx,exe,old)
                raise
            pos+=count
            out.append(logits.detach().cpu().clone())
            if r["trace"]:trace.append(dict(capture))
        pool.validate_release(lease);coord.validate_release(lease)
        pool.release(lease);coord.release(lease);exe.close();pool.close()
    if identity!=checkpoint_identity(a.checkpoint):raise ValueError("checkpoint changed during CPU replay")
    data={"identity":identity,"trace_scope":r.get("trace_scope","full" if trace else "none"),
          "trace_layer_types":tc["layer_types"],"logits":torch.cat(out,1),"trace":trace,"chunks":chunks,"positions":list(range(pos)),
          "input_ids":r["input_ids"],"forced_continuation":r["forced_continuation"],
          "resources":{"pages":pool.snapshot(),"state":coord.snapshot()},
          "source":"Cascade streaming simulator; NO GPU"}
    data.update(sampling="teacher_forced_direct_cpu_replay",generated_ids=[])
    data["provenance"]=qwen4_run_provenance(torch,"cpu_simulation","sim","direct_cpu_replay",
        "qwen4_hybrid_qsa_paged","qwen4_hybrid_qsa_paged","tools/replay_qwen4_stream_cpu.py")
    with a.out.open("xb") as f:torch.save(data,f)
    print(json.dumps({"shape":list(data["logits"].shape),"resources":data["resources"]}))


if __name__=="__main__":
    main()
