"""Real loopback integration, deliberately separate from CPU network-denial profiles."""
from http.client import HTTPConnection
import json,threading,tempfile,unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request,build_opener,ProxyHandler
from urllib.error import HTTPError
from tests.entry_manifest_fixture import body,fixture,hf_ids
from layer_streaming.entry_manifest import load_manifest,serve_manifest,execute_requests
from contextlib import closing
from time import monotonic,sleep

class ManifestHTTP(unittest.TestCase):
 def test_wire_concurrence_refusal_disconnect_and_recovery(self):
    with tempfile.TemporaryDirectory() as tmp:
        model,path=fixture(tmp);m=load_manifest(path)
        inputs=[body([3,1,5]),body([8,9]),body([2,4,6,8])]
        offline=serve_manifest(m,on_ready=lambda s,i:execute_requests(s,i,inputs))
        ready=threading.Event();state={}
        def started(http,svc):state.update(http=http,svc=svc);ready.set()
        def host():
            try:serve_manifest(m,port=0,on_listening=started)
            except BaseException as e:state["error"]=e;ready.set()
        thread=threading.Thread(target=host,daemon=True);thread.start()
        self.assertTrue(ready.wait(20))
        if "error" in state:raise state["error"]
        http,svc=state["http"],state["svc"];base=f"http://127.0.0.1:{http.server_port}"
        opener=build_opener(ProxyHandler({}))  # local traffic must never follow environment proxies
        def read(url,req=None,accept="*/*"):
            with opener.open(Request(base+url,data=None if req is None else json.dumps(req).encode(),
                                 headers={"Content-Type":"application/json","Accept":accept}),timeout=15) as response:return response.read().decode()
        def stream(b):
            raw=read("/v1/generate",b);events=[]
            for chunk in raw.strip().split("\n\n"):
                lines=chunk.splitlines()
                if lines:events.append((lines[0].split(":")[-1].strip(),json.loads(lines[1].split(":",1)[1])))
            return events
        try:
            before=json.loads(read("/healthz"));self.assertEqual(offline["identity"],before["identity"])
            with ThreadPoolExecutor(max_workers=3) as pool:rows=list(pool.map(stream,inputs))
            ids=[]
            for ev,b in zip(rows,inputs):
                vals=[d for event,d in ev if event=="token"];ids.append([d["token_id"] for d in vals])
                self.assertEqual(ev[-1][0],"done");self.assertEqual(ev[-1][1]["status"],"finished")
                self.assertEqual(vals[-1]["text"],svc.tokenizer.decode(ids[-1],skip_special_tokens=True))
            self.assertEqual(ids,[r["token_ids"] for r in offline["results"]])
            collected = [json.loads(read("/v1/generate", b, "application/json")) for b in inputs]
            self.assertEqual([r["token_ids"] for r in collected], ids)
            self.assertEqual([r["status"] for r in collected], ["finished"] * len(inputs))
            after=json.loads(read("/healthz"))
            self.assertGreater(after["observation"]["dispatch"]["total_calls"],0)
            def leaves(observation):
                obs=observation["actual_attention"]
                self.assertGreater(obs["total_calls"],0)
                self.assertEqual(obs["failed_calls"],0)
                return {tuple((k, json.dumps(r.get(k),sort_keys=True)) for k in
                       ("workload","engine","execution_path","status","actual_attention_provider","native_op","completion_source","fallback_reason"))
                       for r in obs["executions"]}
            self.assertEqual(leaves(offline["observation"]),leaves(after["observation"]))
            self.assertGreaterEqual(after["observation"]["peak_batch_width"],2)
            with self.assertRaises(HTTPError) as reject:read("/v1/generate",body([1]*130))
            self.assertEqual(reject.exception.code,400)
            self.assertEqual(json.loads(reject.exception.read())["code"],"invalid_input")
            from unittest.mock import patch
            cancelled=threading.Event(); real_cancel=svc.scheduler.cancel
            def observe_cancel(rid,*args,**kw):
                result=real_cancel(rid,*args,**kw)
                if rid==100:cancelled.set()
                return result
            watch=patch.object(svc.scheduler,"cancel",side_effect=observe_cancel);watch.start();self.addCleanup(watch.stop)
            with closing(HTTPConnection("127.0.0.1",http.server_port,timeout=10)) as client:
                client.request("POST","/v1/generate",json.dumps(dict(body([5,7],100),request_id=100)),{"Content-Type":"application/json"})
                resp=client.getresponse();self.assertEqual(resp.status,200);resp.readline();resp.close()
            self.assertEqual(stream(body([5,6],3))[-1][1]["status"],"finished")
            until=monotonic()+5
            while svc.scheduler.kv_runtime.page_pool.allocated_pages and monotonic()<until:sleep(.02)
            self.assertTrue(cancelled.wait(3),"disconnected owner was not cancelled");self.assertTrue(svc.is_ready());self.assertEqual(svc.scheduler.kv_runtime.page_pool.allocated_pages,0)
        finally:
            http.shutdown();thread.join(15)
        self.assertFalse(thread.is_alive())
        if "error" in state:raise state["error"]
