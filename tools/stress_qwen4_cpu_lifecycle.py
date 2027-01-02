"""Run real tiny-layer math and simulated transfers; interleave B1, not batched GPU."""
import argparse
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True,type=Path)
    p.add_argument("--requests",type=int,default=1000)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="-1" or a.out.exists() or a.requests<2 or a.requests%2:
        raise ValueError("requires hidden GPUs, new output and even positive request count")
    import torch
    from layer_streaming.qwen4_text_weights import Qwen4TextTensorStore
    from layer_streaming.qwen4_transfer import plan_transfer,make_transport
    from layer_streaming.qwen4_streaming import Qwen4StreamingExecutor
    from layer_streaming.qwen4_paged_state import QSAPagePool
    from layer_streaming.state_resources import StateCoordinator,StateSpec
    cfg=json.loads((a.checkpoint/"config.json").read_text()); tc=cfg["text_config"]
    if tc["hidden_size"]!=8 or tc["vocab_size"]!=512 or tc["num_hidden_layers"]!=4:
        raise ValueError("stress is intentionally limited to four-layer 512-vocabulary fixture")
    psize=2
    pool=QSAPagePool(tc["layer_types"],pages=6,page_size=psize,kv_heads=tc["num_key_value_heads"],
                     head_dim=tc["head_dim"],dtype=torch.bfloat16,device="cpu")
    q=StateCoordinator([StateSpec("live",fixed=1)],{"live":2})
    tr=make_transport(plan_transfer(cfg,slots=2,head_rows=128,max_prefill_tokens=3),device="sim")
    def record(ex,lease,ids):
        pos=q.position(lease);st,old=q.begin(lease,pos,len(ids));tx=pool.begin(st)
        tx.mark_submitted();q.mark_submitted(st)
        out,new,proof=ex.step(torch.tensor([ids]),position=pos,previous_state=old or {},pages=tx)
        q.publish(st,new,wait=lambda:tx.commit(wait=proof.wait))
        return out.clone()
    def drop(lease):
        pool.validate_release(lease);q.validate_release(lease);pool.release(lease);q.release(lease)
    # B's second chunk begins after an explicit EOS token (state/history isolation).
    seq=(([11,23,41],[59]),([5,511],[29]))
    counts={"requested":a.requests,"prefill":0,"decode":0,"cancel_after_prefill":0,"batch_width":1}
    with Qwen4TextTensorStore(a.checkpoint,cfg) as store,torch.inference_mode():
        ex=Qwen4StreamingExecutor(store,cfg,transport=tr,head_rows=128,max_context=4)
        expected=[]
        for j,(pref,dec) in enumerate(seq):
            l=q.reserve(j,4);expected.append((record(ex,l,pref),record(ex,l,dec)));drop(l)
        for pair in range(a.requests//2):
            ls=[q.reserve(2*pair+j+2,4) for j in (0,1)]
            for j in (1,0) if pair%2 else (0,1):
                out=record(ex,ls[j],seq[j][0]);counts["prefill"]+=1
                if not torch.equal(out,expected[j][0]):raise ValueError("interleaved prefill mismatch")
            for j in (0,1):
                if j==1 and pair%5==0:counts["cancel_after_prefill"]+=1
                else:
                    out=record(ex,ls[j],seq[j][1]);counts["decode"]+=1
                    if not torch.equal(out,expected[j][1]):raise ValueError("interleaved decode mismatch")
                drop(ls[j])
            if pool.snapshot()["allocated_pages"] or q.snapshot()["owners"]:
                raise ValueError("resources not returned to baseline")
        ex.close();pool.close()
    counts.update(pool=pool.snapshot(),state=q.snapshot(),gpu="NOT_RUN")
    with a.out.open("x") as f:json.dump(counts,f,indent=2)
    print(json.dumps(counts))


if __name__=="__main__":
    main()
