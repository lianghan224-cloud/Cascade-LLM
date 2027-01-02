"""Real manifest CLI, HTTP and SSE on the frozen G5 p128 entry. No model substitutions."""
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
import socket
import struct
import threading
import time
from unittest.mock import patch

from . import t07_ordinary as gate
from .practical_device import require
from .practical_bench import read, save, sha
from .t07_selection import digest

MESSAGE=[dict(role="user",content="请仅回答一个汉字，不要解释。中国的首都是哪座城市？ /no_think")]


def fixed(r):
    return dict(prompt_tokens=r["prompt"],eos_token_ids=[],
                sampling=dict(top_k=1,temperature=0,max_new_tokens=len(r["tokens"])))


def conversation():
    # Absence of eos_token_ids is deliberate. The checkpoint owns this stop.
    return dict(messages=MESSAGE,sampling=dict(top_k=1,temperature=0,max_new_tokens=64))


def request(address,body,*,sse=False,drop=False,barrier=None):
    c=HTTPConnection(*address,timeout=240)
    if barrier is not None:barrier.wait(30)
    start=time.monotonic_ns()
    try:
        c.request("POST","/v1/generate",json.dumps(body).encode(),
                  {"Content-Type":"application/json","Accept":"text/event-stream" if sse else "application/json"})
        sock=c.sock
        with c.getresponse() as r:
            require(r.status==200,"G5 HTTP status "+str(r.status))
            if sse:
                data=[]
                while True:
                    tag=r.readline()
                    if not tag:break
                    label=tag.decode().strip()
                    line=r.readline()
                    require(label in ("event: token","event: done") and line.startswith(b"data: ")
                            and r.readline()==b"\n","invalid SSE event framing")
                    data.append([label[7:],json.loads(line[6:])])
                    if drop:
                        require(data[0][0]=="token","missing pre-disconnect token")
                        sock.setsockopt(socket.SOL_SOCKET,socket.SO_LINGER,struct.pack("ii",1,0))
                        break
            else:
                data=json.loads(r.read())
    finally:
        c.close()
    return dict(start_ns=start,end_ns=time.monotonic_ns(),body=body,response=data)


def run_http(svc,identity,spec):
    from layer_streaming.service import make_http_server
    from .t06_control import _idle
    schedule=svc.scheduler
    policy=schedule.precision_policy
    initial=_idle(svc)
    original=schedule.cancel
    cancellations=[]
    def watch(rid,*a,**kw):
        result=original(rid,*a,**kw)
        cancellations.append([rid,schedule.requests[rid].status])
        return result
    with policy.window() as workers,make_http_server(svc) as server:
        thread=threading.Thread(target=server.serve_forever,kwargs=dict(poll_interval=.02),daemon=True)
        thread.start()
        try:
            address=server.server_address
            barrier=threading.Barrier(3)
            with ThreadPoolExecutor(max_workers=3) as pool:
                jobs=[pool.submit(request,address,fixed(r),sse=i!=0,barrier=barrier)
                      for i,r in enumerate(spec["requests"])]
                group=[j.result() for j in jobs]
            natural=request(address,conversation(),sse=True)
            body=dict(prompt="请从一开始依次列出自然数。",eos_token_ids=[],
                      sampling=dict(top_k=1,temperature=0,max_new_tokens=64))
            with patch.object(schedule,"cancel",watch):
                cut=request(address,body,sse=True,drop=True)
                deadline=time.monotonic()+30
                while time.monotonic()<deadline:
                    with svc.lock:
                        if cancellations and not svc.streams and not schedule.requests:break
                    time.sleep(.02)
                else:raise ValueError("disconnect did not cancel and retire the active owner")
            recovery=request(address,fixed(spec["requests"][0]))
        finally:
            server.shutdown()
            thread.join(5)
    require(not thread.is_alive() and _idle(svc)-initial==len(workers),"undrained ordinary HTTP service")
    return dict(identity=identity,workers=workers,cancellations=cancellations,group=group,
                natural=natural,cut=cut,recovery=recovery)


def _tokens(row,sse,tokenizer,*,reason="length"):
    require(type(row["start_ns"]) is int and type(row["end_ns"]) is int
            and 0<row["start_ns"]<row["end_ns"],"invalid HTTP interval")
    data=row["response"]
    if sse:
        rid=data[0][1]["request_id"]
        tokens=[]
        for kind,evt in data[:-1]:
            tokens.append(evt["token_id"])
            require(kind=="token" and evt["request_id"]==rid and
                    evt["text"]==tokenizer.decode(tokens,skip_special_tokens=True),"SSE order or text drift")
        require(data[-1]==["done",dict(status="finished",finish_reason=reason,output_tokens=len(tokens))],
                "missing SSE stop")
    else:
        rid,tokens=data["request_id"],data["token_ids"]
        require(data["status"]=="finished" and data["finish_reason"]==reason and
                data["text"]==tokenizer.decode(tokens,skip_special_tokens=True),"HTTP/CLI output mismatch")
    require(type(rid) is int and tokens and all(type(t) is int and 0<=t<len(tokenizer) for t in tokens),
            "bad service ID or token")
    return rid,tokens


def verify_http(row,requests,tok,eos):
    group=row["group"]
    require(len(group)==3 and max(x["start_ns"] for x in group)<min(x["end_ns"] for x in group),
            "no concurrent HTTP requests")
    ids=[]
    for i,(x,r) in enumerate(zip(group,requests,strict=True)):
        rid,tokens=_tokens(x,i!=0,tok)
        require(x["body"]==fixed(r) and tokens==r["tokens"],"changed p128 HTTP owner, input or output")
        ids.append(rid)
    natural=row["natural"]
    rid,tokens=_tokens(natural,True,tok,reason="eos")
    require(natural["body"]==conversation() and tokens[-1] in eos and not set(tokens[:-1]).intersection(eos)
            and len(tokens)<=64,"natural EOS did not come from checkpoint")
    cut=row["cut"]
    k,event=cut["response"][0]
    cancel=event["request_id"]
    require(type(cancel) is int and type(event["token_id"]) is int and 0<=event["token_id"]<len(tok)
            and type(cut["start_ns"]) is type(cut["end_ns"]) is int
            and len(cut["response"])==1 and k=="token" and cut["body"]==dict(
                prompt="请从一开始依次列出自然数。",eos_token_ids=[],
                sampling=dict(top_k=1,temperature=0,max_new_tokens=64))
            and event["text"]==tok.decode([event["token_id"]],skip_special_tokens=True)
            and row["cancellations"]==[[cancel,"cancelled"]],"missing disconnect cancellation")
    recovery=row["recovery"]
    after,actual=_tokens(recovery,False,tok)
    require(recovery["body"]==fixed(requests[0]) and actual==requests[0]["tokens"] and
            sorted(ids)==[1,2,3] and [rid,cancel,after]==[4,5,6]
            and max(g["end_ns"] for g in group)<=natural["start_ns"]<natural["end_ns"]<=cut["start_ns"]
            <cut["end_ns"]<=recovery["start_ns"],"request reuse or failed recovery")
    return ids,tokens


def verify_workers(http,requests,ids,natural,tok,entry):
    """Replay per-request cursors. Socket delivery can lag cancellation by several steps."""
    from layer_streaming.entry_manifest import text_policy
    prompts={rid:len(r["prompt"]) for rid,r in zip(ids,requests,strict=True)}
    prompts[4]=len(tok.apply_chat_template(MESSAGE,tokenize=True,add_generation_prompt=True,
                   truncation=False,date_string=text_policy()["date_string"]))
    prompts[5]=len(tok.encode(http["cut"]["body"]["prompt"],add_special_tokens=True))
    prompts[6]=len(requests[0]["prompt"])
    targets={rid:p+len(requests[0]["tokens"])-1 for rid,p in prompts.items()}
    targets[4]=prompts[4]+len(natural)-1
    targets[5]=prompts[5]+http["cut"]["body"]["sampling"]["max_new_tokens"]-1
    pos={rid:0 for rid in prompts}
    limits=entry["limits"]
    group=0
    for step in http["workers"]:
        owners=step["owners"]
        require(0<len(owners)<=limits["max_batch_size"] and len(owners)==len(set(owners))
                and sum(step["lengths"])<=entry["native"]["prefill_batch_tokens"],
                "invalid HTTP work width")
        stages={max(3,rid) for rid in owners}
        require(len(stages)==1 and min(stages)>=group,"cohort changed or overlapped")
        group=min(stages)
        for rid,start,n in zip(owners,step["starts"],step["lengths"],strict=True):
            require(type(rid) is type(start) is type(n) is int and rid in pos and start==pos[rid]
                    and 0<n<=limits["prefill_chunk_tokens"] and start+n<=targets[rid],
                    "invalid service position or owner")
            pre=start<prompts[rid]
            require((pre and step["phase"]=="prefill" and start+n<=prompts[rid]) or
                    (not pre and step["phase"]=="decode" and n==1),"wrong phase or crossed prompt")
            pos[rid]+=n
    require(all(pos[rid]==end if rid!=5 else prompts[5]<=pos[5]<=end for rid,end in targets.items()),
            "missing work before delivery")


def verify_saved(panel,out,formal,binding):
    from transformers import AutoTokenizer
    from pathlib import Path
    spec=gate.source(panel,formal,binding)
    row=read(out/"record.json")
    gate.verify_record(row,spec,"service")
    checkpoint=Path(spec["entry"]["checkpoint"])
    tok=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True,trust_remote_code=False)
    eos=read(checkpoint/"generation_config.json")["eos_token_id"]
    http=row["http"]
    gate.verify_identity(http["identity"],spec["entry"],spec["service"])
    gate.workers(http["workers"],row["pid"],spec)
    ids,natural=verify_http(http,spec["requests"],tok,eos)
    verify_workers(http,spec["requests"],ids,natural,tok,spec["entry"])
    cli=read(out/"cli.json")
    obs=cli["observation"]
    elapsed=cli["wall_seconds"]
    duration=http["recovery"]["end_ns"]-min(g["start_ns"] for g in http["group"])
    require(cli["schema"]=="cascade.entry.result.v1" and obs["ready"] is True
            and type(obs["peak_emitted_rows"]) is int and type(obs["peak_batch_width"]) is int
            and 0<obs["peak_batch_width"]==obs["peak_emitted_rows"]<=len(ids)
            and type(elapsed) in (float,int) and elapsed>0
            and duration+elapsed*1e9<=row["ended_ns"]-row["started_ns"],
            "CLI observation, queue width or elapsed time mismatch")
    require(sha(out/"cli.json")==row["cli_sha256"] and cli["identity"]==http["identity"]
            and read(out/"requests.json")==[fixed(r) for r in spec["requests"]],"CLI deployment mismatch")
    for i,(v,r) in enumerate(zip(cli["results"],spec["requests"],strict=True),1):
        require(_tokens(dict(start_ns=row["started_ns"],end_ns=row["ended_ns"],response=v),False,tok)
                ==(i,r["tokens"]),"changed CLI delivery")
    return gate.summary(out,row,http_owners=ids,natural_stop=natural[-1],
                        cancelled=http["cancellations"][0][0],recovery_owner=6)


def main():
    args,binding,spec=gate.parse("service")
    from layer_streaming import cli
    from layer_streaming.entry_manifest import load_manifest,serve_manifest
    from .practical_device import active
    entry=args.panel/"entry.json"
    row=gate.record(spec,"service")
    save(args.out/"requests.json",[fixed(r) for r in spec["requests"]])
    require(cli.main(["run","--execution-manifest",str(entry),"--requests",str(args.out/"requests.json"),
                      "--output",str(args.out/"cli.json")])==0,"real CLI failed")
    row["cli_sha256"]=sha(args.out/"cli.json")
    require(active(__import__("os").environ)==binding,"changed service lease")
    row["http"]=serve_manifest(load_manifest(entry),on_ready=lambda svc,i:run_http(svc,i,spec))
    gate.finish(args,binding,row,verify_saved)


if __name__=="__main__":
    main()
