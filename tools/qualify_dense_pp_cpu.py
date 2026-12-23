"""Exercise the real N-rank CPU/loopback PP path; never qualifies GPUs."""
import argparse
import json
import hashlib
import os
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace

import torch
import torch.distributed as dist

from layer_streaming import ExecutionPolicy, Llama31DecodeExecutor, LlamaModelAdapter
from layer_streaming.cross_node import GlooActivationTransport
from layer_streaming.kv import PagedKVRuntime, RaggedBatchKVCache
from layer_streaming.parallel_topology import plan_pipeline_ranks, run_rank_cpu_stage
from layer_streaming.pipeline_n_runtime import PipelineBatchRuntime, pipeline_edges, serve_pipeline_batch_rank


class Resident(dict):
    device = torch.device("cpu")


def checked_fixture(path, family, n):
    from safetensors.torch import load_file
    from layer_streaming.model_config import load_local_model_config
    receipt=json.loads((path/"receipt.json").read_text())
    if receipt["model"]!=family or receipt["layers"]!=n:
        raise ValueError("fixture family/topology mismatch")
    for name in ("config.json","reference.safetensors","weights.safetensors"):
        if hashlib.sha256((path/name).read_bytes()).hexdigest()!=receipt["sha256"][name]:
            raise ValueError("fixture digest mismatch: "+name)
    config=load_local_model_config(path)
    if family=="llama":
        adapter,exe=LlamaModelAdapter(),Llama31DecodeExecutor
    else:
        from layer_streaming.qwen3 import Qwen3ModelAdapter,Qwen3DecodeExecutor
        adapter,exe=Qwen3ModelAdapter(),Qwen3DecodeExecutor
    ref=load_file(str(path/"reference.safetensors"))["rows"].float()
    rows={tuple(tokens):x for tokens,x in zip(receipt["tokens"],ref)}
    return receipt,rows,config,adapter.build_execution_plan(config, ExecutionPolicy(vocab_chunk_bytes=4096)),exe


def run(args, facts, n, rid):
    receipt,reference,config,plan,exe=checked_fixture(args.fixture,args.model,n)
    facts["reference"]=receipt
    topology = plan_pipeline_ranks(plan, tuple(f"cpu:{i}" for i in range(n)))
    rank = topology[rid]
    from safetensors import safe_open
    with safe_open(str(args.fixture/"weights.safetensors"),framework="pt",device="cpu") as payload:
        resident=Resident({k:payload.get_tensor(k) for k in rank.weight_names if k in payload.keys()})
    facts.update(layers=[rank.layer_start, rank.layer_stop], frames=[], rows=[])
    dist.init_process_group("gloo", init_method="file://"+str(args.out.resolve()/"gloo.init"), rank=rid,world_size=n, timeout=timedelta(seconds=args.timeout))
    ctrl, acks, fwd, result = edges = pipeline_edges(n)
    tr = GlooActivationTransport((*ctrl,*acks,*fwd,result))
    def log(d,e,m):
        facts["frames"].append(dict(direction=d, edge=e.kind, source=e.source_rank, target=e.target_rank,
                                    step=m.step, seq=m.sequence, ids=m.request_ids, shape=list(m.payload.shape),
                                    dtype=str(m.payload.dtype), bytes=m.payload.numel()*m.payload.element_size(),
                                    ints=m.payload.tolist() if m.payload.dtype==torch.long else None))
    send, recv = tr.send,tr.receive
    altered = False
    def tx(e,m):
        nonlocal altered
        if not altered and args.fault=="order" and e==fwd[0]:
            m=replace(m,step=m.step+1); altered=True
        if (not altered and args.fault=="boundary" and e==ctrl[0] and tuple(m.payload.shape)==(1,7)):
            header=m.payload.clone(); header[0,-1]+=1
            m=replace(m,payload=header); altered=True
        send(e,m); log("tx",e,m)
    def rx(e,**kw):
        m=recv(e,**kw); log("rx",e,m); return m
    tr.send,tr.receive=tx,rx
    with PagedKVRuntime(layer_count=1,num_query_heads=3,num_kv_heads=1,head_dim=8,
                        page_count=8,page_size=16,dtype=torch.bfloat16,device="cpu",allow_reference=True) as kv:
        ex=exe(config,resident,kv_cache=SimpleNamespace(sequence_length=lambda:0),top_k=config.vocab_size,
               requestwise_linear=True)
        if rid:
            if rid==1 and args.fault=="stage":
                del resident[f"model.layers.{rank.layer_start}.self_attn.q_proj.weight"]
            if rid==1 and args.fault=="timeout":
                sleep(args.timeout+2)
            try:
                failures=serve_pipeline_batch_rank(tr,*edges,rank,plan,ex,resident,kv)
                facts["worker_failures"]=failures
                if bool(failures) != (args.fault in ("stage","order","boundary")):
                    raise AssertionError(f"unexpected worker outcome: {failures}")
            except (RuntimeError,ValueError) as e:
                if args.fault not in ("order","timeout"):
                    raise
                facts["isolated"]=repr(e)
        else:
            rt=PipelineBatchRuntime(tr,*edges,rank,plan,ex,resident,kv,topology=topology)
            with safe_open(str(args.fixture/"weights.safetensors"),framework="pt",device="cpu") as source:
                full=Resident({k:source.get_tensor(k) for k in source.keys()})
            serial=PagedKVRuntime(layer_count=n,num_query_heads=3,num_kv_heads=1,head_dim=8,
                    page_count=8,page_size=16,dtype=torch.bfloat16,device="cpu",allow_reference=True)
            sole=plan_pipeline_ranks(plan,("cpu:0",))[0]
            serial_ex=exe(config,full,kv_cache=SimpleNamespace(sequence_length=lambda:0),
                    top_k=config.vocab_size,requestwise_linear=True)
            owners={}; shadow={}; hist={}; remote_lease={}
            def admit(i):
                remote_lease[i]=rt.admit_request(i,48); owners[i]=kv.create_request(48,request_id=i); hist[i]=[]; shadow[i]=serial.create_request(48,request_id=i)
            def release(i):
                rt.release_request(i,receipt=remote_lease[i]); del remote_lease[i]; kv.quiesce(); kv.release(owners.pop(i)); serial.release(shadow.pop(i))
            facts["work_item_widths"] = []
            from layer_streaming.batch_schedule import WorkItemMeta
            def submit(phase,payload):
                # Same frozen owner histories, independent PP process groups. The
                # one-owner arm is a control, never counted as a ragged batch.
                groups = ({i: x} for i, x in payload.items()) if args.one_owner_steps else (payload,)
                for group in groups:
                    submit_group(phase,group)
            def submit_group(phase,payload):
                ids=tuple(payload)
                facts["work_item_widths"].append(len(ids))
                ex.kv_cache=RaggedBatchKVCache(kv,[owners[i] for i in ids])
                pos=[list(range(len(hist[i]),len(hist[i])+len(payload[i]))) for i in ids]
                lengths=tuple(len(payload[i]) for i in ids)
                ex.kv_cache.work_item_meta=WorkItemMeta.capture(phase,ex.kv_cache.states,lengths,pos)
                scores=rt.run_batch_work_item(ex,ids,list(payload.values()),pos)
                serial_ex.kv_cache=RaggedBatchKVCache(serial,[shadow[i] for i in ids])
                serial_ex.kv_cache.work_item_meta=WorkItemMeta.capture(phase,serial_ex.kv_cache.states,lengths,pos)
                serial_ex.kv_cache.set_work_item(lengths)
                packed=torch.tensor([[t for i in ids for t in payload[i]]],dtype=torch.long)
                offsets=torch.tensor([sum(lengths[:j+1])-1 for j in range(len(ids))],dtype=torch.long)
                local=run_rank_cpu_stage(sole,plan,serial_ex,full,input_ids=packed,
                    position_ids=serial_ex.kv_cache.create_work_positions(torch.device("cpu")),output_positions=offsets)
                for j,i in enumerate(ids):
                    if not torch.equal(local.topk_values[0,j],scores[i][0]) or not torch.equal(local.topk_indices[0,j],scores[i][1]):
                        raise AssertionError("PP changed complete ordered logits vs same-runtime single rank")
                    hist[i]+=payload[i]
                    ref=reference[tuple(hist[i])]
                    val,idx=scores[i]; actual=torch.empty_like(ref).scatter_(0,idx,val.float())
                    if not torch.isfinite(actual).all() or not torch.allclose(actual,ref,atol=.05,rtol=.05):
                        raise AssertionError("full-vocabulary mismatch")
                    facts["rows"].append(dict(owner=i,tokens=hist[i].copy(),vocab=actual.numel(),
                        logits_sha256=hashlib.sha256(actual.detach().cpu().contiguous().numpy().tobytes()).hexdigest(),
                        serial_bitwise=True,max_abs=(actual-ref).abs().max().item(), greedy=actual.argmax().item()==ref.argmax().item(),
                        ordered_top10=torch.topk(actual,10).indices.tolist()==torch.topk(ref,10).indices.tolist()))
            try:
                admit(17); admit(29); submit("prefill",{17:list(range(1,19)),29:[4,5]})
                if args.fault!="none":
                    raise AssertionError("fault reported success")
                submit("decode",{29:[8],17:[6]}); release(29); admit(41)
                submit("prefill",{41:[1,7,9]}); submit("decode",{17:[10]}); release(41); release(17)
            except (ValueError,RuntimeError) as e:
                if args.fault=="none":
                    raise
                facts["isolated"]=repr(e)
            finally:
                try:
                    rt.close()
                except (ValueError,RuntimeError) as e:
                    if args.fault not in ("order","timeout"):
                        raise
                    facts["close_error"]=repr(e)
                kv.quiesce()
                for state in owners.values():
                    kv.release(state)
        facts["pages_after_drain"]=kv.page_pool.allocated_pages
        if facts["pages_after_drain"]:
            raise AssertionError("rank-local KV leak")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--fixture",required=True,type=Path)
    p.add_argument("--model",choices=["llama","qwen3"],required=True)
    p.add_argument("--one-owner-steps", action="store_true",
                   help="control: run identical owner histories in physical PP work items of width one")
    p.add_argument("--fault",choices=["none","stage","order","timeout","boundary"],default="none")
    p.add_argument("--timeout",type=int,default=8)
    a=p.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="-1" or a.timeout<2:
        p.error("requires CUDA_VISIBLE_DEVICES=-1 and a bounded timeout >=2")
    def denied(*_,**__): raise AssertionError("GPU API forbidden in CPU PP qualification")
    for name in ("_lazy_init","init","current_device","set_device","get_device_properties",
                 "get_device_capability","current_stream","synchronize"):
        setattr(torch.cuda,name,denied)
    torch.cuda.is_available=lambda: False
    torch.cuda.device_count=lambda: 0
    for name in ("_cuda_init","_cuda_getDeviceCount","_cuda_getDeviceProperties","_cuda_setDevice"):
        if hasattr(torch._C,name): setattr(torch._C,name,denied)
    n,rank=int(os.environ["WORLD_SIZE"]),int(os.environ["RANK"])
    if n not in (2,3):
        p.error("witness only covers 2/3 ranks")
    a.out.mkdir(exist_ok=True,parents=True)
    target=a.out/f"rank-{rank}.json"
    if target.exists(): raise FileExistsError(target)
    facts=dict(model=a.model,rank=rank,ranks=n,device="cpu",torch=str(torch.__version__),fault=a.fault,
               timeout_s=a.timeout,seed=224,status="ERROR")
    start=monotonic()
    torch.set_num_threads(1)
    try:
        with torch.inference_mode(False),torch.no_grad():
            run(a,facts,n,rank)
        facts["status"]="observed"
    finally:
        facts["wall_s"]=round(monotonic()-start,3)
        target.write_text(json.dumps(facts,indent=2))
        if dist.is_initialized(): dist.destroy_process_group()


if __name__=="__main__":
    main()
