"""Real public run/benchmark/serve + real loopback on a newly-declared Dense family.

No alternative executor or numerical operator is substituted. The dispatcher
wrapper installs an ATen observer in the actual executing (including worker)
thread. Compare single identical workloads; separate tests stress concurrency.
"""
from collections import Counter
import json,threading,unittest
from unittest.mock import patch
from urllib.request import build_opener, ProxyHandler, Request
from torch.utils._python_dispatch import TorchDispatchMode
from layer_streaming.attention.paged.dispatcher import PagedAttentionDispatcher
from layer_streaming.cli import main
from layer_streaming.kv.ragged_api import RaggedBatchKVCache
from layer_streaming.batch_schedule import WorkItemMeta
from tools import serve_gloo_pp_cpu as entry
from tests.entry_manifest_fixture import body,hf_ids
from tests import test_manifest_model_mapping as fixtures

class PublicEntryLoopback(unittest.TestCase):
    def test_new_dense_through_three_real_commands_exact_aten_and_hf(self):
        fixture=fixtures.UnlistedDense("test_missing_weight_rejected_before_loading")
        fixture.setUp();self.addCleanup(fixture.doCleanups);fixture.remap()
        root,mp=fixture.root,fixture.mpath
        inputs=[body([13,19,4],3)];requests=root/"requests.json";requests.write_text(json.dumps(inputs))
        class Record(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                result=func(*args, **(kwargs or {}));calls[str(func)]+=1;return result
        real=PagedAttentionDispatcher.execute
        def watch(self,*args,**kwargs):
            with Record():return real(self,*args,**kwargs)
        original_attend=RaggedBatchKVCache.attend
        def watch_kv(cache,layer_index,*args,**kwargs):
            meta=cache.work_item_meta
            self.assertIs(type(meta),WorkItemMeta,"public service used metadata-free legacy KV")
            self.assertFalse(cache._legacy_shape_phase)
            self.assertIs(meta,cache._bound_item)
            self.assertEqual(meta.phase,cache._phase)
            self.assertEqual(meta.request_ids,tuple(st.request_id for st in cache.states))
            output=original_attend(cache,layer_index,*args,**kwargs)
            phases.append((int(layer_index),meta.phase,meta.request_ids,meta.starts,meta.query_lengths))
            return output
        records={}
        with patch.object(PagedAttentionDispatcher,"execute",watch), patch.object(RaggedBatchKVCache,"attend",watch_kv):
            for name in ("run","benchmark"):
                calls=Counter();phases=[];out=root/(name+".json")
                self.assertEqual(main([name,"--execution-manifest",str(mp),"--requests",str(requests),"--output",str(out)]),0)
                result=json.loads(out.read_text());records[name]=(result["identity"],result["results"][0]["token_ids"],dict(calls),list(phases))
            calls=Counter();phases=[];running=threading.Event();state={};make=entry.make_http_server
            def watch_server(*a,**kw):
                http=make(*a,**kw);state["server"]=http;running.set();return http
            def serve():
                try:state["exit"]=main(["serve","--execution-manifest",str(mp),"--port","0"])
                except BaseException as exc:state["error"]=repr(exc);running.set()
            with patch.object(entry,"make_http_server",side_effect=watch_server):
                thread=threading.Thread(target=serve,daemon=True);thread.start()
                self.assertTrue(running.wait(20));self.assertNotIn("error",state)
                http=state["server"];url="http://127.0.0.1:%d"%http.server_port
                try:
                    opener=build_opener(ProxyHandler({}))
                    req=Request(url+"/v1/generate",data=json.dumps(inputs[0]).encode(),headers={"Content-Type":"application/json","Accept":"application/json"})
                    with opener.open(req,timeout=20) as resp:result=json.load(resp)
                    with opener.open(url+"/healthz",timeout=5) as resp:health=json.load(resp)
                    records["serve"]=(health["identity"],result["token_ids"],dict(calls),list(phases))
                finally:http.shutdown();thread.join(15)
                self.assertFalse(thread.is_alive());self.assertIn(state.get("exit"),(0,None))
        self.assertEqual(records["run"],records["benchmark"])
        self.assertEqual(records["run"],records["serve"])
        ident,ids,ops,metadata=records["run"]
        step=[(phase,starts,lens) for layer,phase,requests,starts,lens in metadata if layer==0]
        self.assertEqual(step,[("prefill",(0,),(3,)),("decode",(3,),(1,)),("decode",(4,),(1,))])
        self.assertEqual(len(metadata),2*len(step))
        # ReferencePagedExact uses mv for QK and PV with online softmax; the
        # observer must see compute, not just allocations or a provider label.
        self.assertTrue({"aten.mv.default","aten.exp.default","aten.sum.default"} <= set(ops),sorted(ops))
        self.assertEqual(ids,hf_ids(fixture.model,inputs[0]["prompt_tokens"],3))
        print("HC_ENTRY_RECEIPT "+json.dumps(records,sort_keys=True))
