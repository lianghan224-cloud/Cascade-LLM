"""Replay G4 through uninstrumented model work and public pull delivery.

No profiler, logits hook, transfer ledger capture or forced forward on the timed
service path. Scheduler metadata and the existing per-thread policy stay active.
"""
from contextlib import closing
import math
import time

from layer_streaming.execution_precision import validate_policy,verify_observations
from .practical_device import require
from .practical_bench import binding_digest


def _idle(service):
    s=service.scheduler
    kv=s.kv_runtime
    stats=kv.quiesce()
    require(not any(stats[k] for k in ("active_requests","kv_pool_allocated_pages","total_pin_count",
             "pending_append_fences","pending_attention_fences","provider_fallback_count"))
            and not service.streams and not service.cleanup_errors and not s.requests
            and not s.model_runtime._capture_transfers and s.executor.logits_observer is None
            and kv._metrics._route_event_sink is None, "observer, leaked state or fallback in ordinary arm")
    state=s.model_runtime.transfer_stats()
    require(not state["failed_or_quarantined"] and not state["capture_errors"]
            and state["owned_transfer_slots_live"]==0, "undrained ordinary transfer")
    return state["completed_work_items"]


def measure(service,requests,doc,outputs,lease):
    import torch
    from layer_streaming.chat import SamplingConfig
    from layer_streaming.dense_fusion import ordinary_scope
    s=service.scheduler
    policy=s.precision_policy
    before=_idle(service)
    limit=len(requests)
    timed=[]
    with torch.inference_mode(),ordinary_scope(),policy.window() as workers:
        for owner,r in enumerate(requests,1):
            s.submit(limit+owner,r["prompt_ids"],SamplingConfig(temperature=0,top_k=1,
                      max_new_tokens=len(r["forced_ids"])+1),eos_token_ids=())
        for step in doc["steps"]:
            lease()
            start=time.perf_counter_ns()
            sample=s.step()
            elapsed=time.perf_counter_ns()-start
            emitted=[[k-limit,v] for k,v in sample.items()]
            require(emitted==[list(p) for p in step["emitted"]],"ordinary greedy divergence at same prefix")
            timed.append(dict(emitted=emitted,elapsed_ns=elapsed))
            for rid,t in sample.items():
                request=s.requests[rid]
                if t is not None and request.status=="active":
                    require(request.pending_token==t,"pending token drift")
                    request.pending_token=requests[rid-limit-1]["forced_ids"][len(request.generated)-1]
        for rid in range(limit+1,2*limit+1):
            require(s.retire(rid)=="finished","incomplete ordinary trajectory")
    require(_idle(service)==before+len(workers),"extra or lost ordinary work")
    records=[]
    for offset in range(2):
        lease()
        owner=1
        req=requests[owner-1]
        rid=2*limit+1+offset
        body=dict(request_id=rid,prompt_tokens=req["prompt_ids"],eos_token_ids=[],
                  sampling=dict(max_new_tokens=len(req["forced_ids"])+1,top_k=1,temperature=0))
        tokens,elapsed=[],[]
        done=None
        previous=_idle(service)
        with policy.window() as run:
            t0=time.perf_counter_ns()
            service.submit_body(body,t0*1.e-9,_timing_scope="in_process_to_service_queue")
            with closing(service.events(rid)) as deliveries:
                for event,row in deliveries:
                    now=time.perf_counter_ns()
                    if event=="done":
                        done=row
                        continue
                    require(event=="token" and row["request_id"]==rid and done is None,"delivery failed")
                    tokens.append(row["token_id"])
                    elapsed.append(now-t0)
        require(_idle(service)==previous+len(run),"unexpected timed dispatch count")
        records.append(dict(request=body,tokens=tokens,elapsed_ns=elapsed,workers=run,done=done,
                            ttft_ns=elapsed[0],tpot_ns=(elapsed[-1]-elapsed[0])/(len(elapsed)-1)))
    data=dict(schema="cascade.t06.ordinary.v1",qualification=False,
              scope="same_schedule_teacher_then_two_single_request_free_deliveries",
              binding=doc["binding"],capture=doc["logits_sha256"],workers=workers,teacher=timed,
              service=records)
    verify(data,requests,doc,outputs)
    return data


def verify(data,requests,doc,outputs):
    expected=doc.get("fusion_names",[])
    pid=doc["binding"]["pid"]
    card=doc["card"]
    reference=verify_observations(doc["steps"],card,pid=pid)
    def check(workers):
        require(verify_observations(workers,card,pid=pid)==reference and
                all(w["fusions"]==expected and validate_policy(w["precision"])==reference for w in workers),
                "ordinary worker settings changed")
    require(data["schema"]=="cascade.t06.ordinary.v1" and data["binding"]==doc["binding"]
            and data["scope"]=="same_schedule_teacher_then_two_single_request_free_deliveries"
            and data["qualification"] is False and data["capture"]==doc["logits_sha256"]
            and len(data["service"])==2,"foreign or incomplete ordinary run")
    check(data["workers"])
    for w,t,s in zip(data["workers"],data["teacher"],doc["steps"],strict=True):
        require(w["thread"]==s["thread"] and w["phase"]==s["phase"] and w["owners"]==[i+len(requests) for i in s["owners"]]
                and w["lengths"]==s["q_lengths"] and w["starts"]==s["start_positions"]
                and binding_digest(t["emitted"])==binding_digest(s["emitted"])
                and type(t["elapsed_ns"]) is int and t["elapsed_ns"]>0,"different ordinary step or output")
    req=requests[0]
    count=len(req["forced_ids"])+1
    chunk=doc["identity"]["configured_limits"]["prefill_chunk_tokens"]
    for offset,r in enumerate(data["service"]):
        rid=2*len(requests)+1+offset
        check(r["workers"])
        require(len({w["thread"] for w in r["workers"]})==1
                and (not expected or r["workers"][0]["thread"]==data["service"][0]["workers"][0]["thread"]),
                "worker changed within a service request or a fused module lifetime")
        p=len(req["prompt_ids"])
        elapsed=r["elapsed_ns"]
        want=dict(request_id=rid,prompt_tokens=req["prompt_ids"],eos_token_ids=[],
                  sampling=dict(top_k=1,temperature=0,max_new_tokens=count))
        require(binding_digest(r["request"])==binding_digest(want)
                and binding_digest(r["done"])==binding_digest(dict(status="finished",finish_reason="length",output_tokens=count))
                and len(elapsed)==len(r["tokens"])==count and r["tokens"]==data["service"][0]["tokens"]
                and all(type(t) is int and 0<=t<doc["vocab_size"] for t in r["tokens"])
                and all(type(t) is int and t>u for u,t in zip([0]+elapsed,elapsed))
                and r["ttft_ns"]==elapsed[0] and math.isfinite(r["tpot_ns"])
                and r["tpot_ns"]==(elapsed[-1]-elapsed[0])/(count-1),
                "changed unobserved delivery, timing or response count")
        end=0
        for w in r["workers"]:
            n=min(p-end,chunk) if end<p else 1
            require(w["owners"]==[rid] and w["starts"]==[end] and w["lengths"]==[n]
                    and w["phase"]==("prefill" if end<p else "decode")
                    and w["thread"]!=doc["steps"][0]["thread"],"changed service shape or thread")
            end+=n
        require(end==p+count-1,"missing service work")
        for index,t in enumerate(r["tokens"]):
            require(t==int(outputs[1,index].argmax()),"ordinary service changed greedy token at equal prefix")
            if index<count-1 and t!=req["forced_ids"][index]:
                break
    return True
