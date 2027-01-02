"""External independent Accelerate/HF reference over real HTTP SSE, serial model admission and concurrent clients."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import copy
import json
import threading
import time
from .d3_capture import HandlerTrace, post

def run_http(model,device,req,warmups,repeats,timeout):
    import torch
    cfg=copy.deepcopy(model.generation_config);cfg.eos_token_id=None;cfg.do_sample=False;cfg.num_beams=1
    cfg.pad_token_id=0 if cfg.pad_token_id is None else cfg.pad_token_id
    gate=threading.Lock();seq=[0];queue={};counts=Counter()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            start = trace.enter()
            self.rid = None
            try:self.serve_model()
            finally:
                trace.exit(self, start, self.rid)
        def serve_model(self):
            t=time.perf_counter()
            if self.path!="/v1/generate":self.send_error(404);return
            b=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            ids=b["prompt_tokens"];n=b["sampling"]["max_new_tokens"]
            with gate:
                seq[0]+=1;rid=seq[0];self.rid=rid;queue[rid]=time.perf_counter()-t
                self.send_response(200);self.send_header("Content-Type","text/event-stream");self.end_headers()
                def send(event,data):
                    self.wfile.write(("event: "+event+"\ndata: "+json.dumps(data)+"\n\n").encode());self.wfile.flush()
                class Emit:
                    prompt=True
                    def put(self,value):
                        if self.prompt:
                            self.prompt=False;return
                        v=value.reshape(-1).tolist()
                        if len(v)!=1:raise ValueError("HF reference must emit one token at a time")
                        counts[rid]+=1;send("token",{"request_id":rid,"token_id":int(v[0])})
                    def end(self):pass
                try:
                    x=torch.tensor([ids],device=device,dtype=torch.long)
                    with torch.inference_mode():
                        model.generate(input_ids=x,attention_mask=torch.ones_like(x),generation_config=cfg,
                                       max_new_tokens=n,streamer=Emit())
                    if counts[rid]!=n:raise ValueError("short output from HF")
                    send("done",{"status":"finished","request_id":rid})
                except Exception as e:
                    send("error",{"error":type(e).__name__+": "+str(e)})
    server=ThreadingHTTPServer(("127.0.0.1",0),Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    runs=[]
    try:
        for _ in range(warmups+repeats):
            trace=HandlerTrace();barrier=threading.Barrier(len(req));url=f"http://127.0.0.1:{server.server_port}/v1/generate"
            with ThreadPoolExecutor(max_workers=len(req)) as pool:
                fs=[pool.submit(post,url,r,barrier,timeout) for r in req];rr=[f.result() for f in fs]
            trace.attach(rr,timeout)
            for row in rr:row["queue_seconds"]=queue.get(row["request_id"])
            runs.append({"offered_concurrency":len(req),"observed_http_concurrency":trace.peak,"requests":rr,"wall_seconds":max(r["end"] for r in rr)-min(r["start"] for r in rr)})
            if any(r["status"]!="finished" for r in rr):break
    finally:
        server.shutdown();server.server_close();thread.join()
    return runs[:warmups],runs[warmups:]
