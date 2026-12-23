"""D2: CPU-only integration and rejection tests. No CUDA discovery or synthetic GPU PASS."""
import copy
import unittest
from contextlib import ExitStack
from unittest.mock import patch
import torch
from .test_tiered_dense_ragged_research import make
from layer_streaming.attention.paged.tiered_ragged_research import TieredDenseRaggedPlan
from tools.release_d2_capture import hf_capture,run_scheduler
from tools.release_d2_evidence import case_check,grade_numbers,score,validate_runs,check_ordinary_projection
from tools.release_d2_routes import validate_routes

def case(n=3,p=6,f=3,primary=False):
    return {"schema":"cascade.d2.case.v1","case_id":"tiny-cpu","panel":"primary" if primary else "boundary",
        "limits":{"max_active":6,"max_batch_requests":4,"max_batch_tokens":24,"prefill_chunk_tokens":15,
                  "max_context_tokens":96,"page_size":16,"page_count":64},
        "requests":[{"id":str(i),"prompt_ids":[(i+3*j+1)%63 for j in range(p)],
            "forced_ids":[(2*i+7*j+5)%63 for j in range(f)],"admit_tick":0} for i in range(n)],
        "assertions":{}}

class ReleaseD2(unittest.TestCase):
    def model(self):
        from .test_ragged_prefill_schedule import RaggedPrefillSchedule
        ctx=ExitStack();self.addCleanup(ctx.close)
        kv=ctx.enter_context(make(dtype=torch.bfloat16,layers=1,d=4,hot=8,logical=64))
        plan=TieredDenseRaggedPlan("cpu",4,96,15,24,4<<20,allow_ragged_prefill=True)
        with torch.random.fork_rng(devices=[]):
            f=RaggedPrefillSchedule();hf,_,rt,s,_=f.model(kv,plan,active=6,n=4,chunk=15,max_tokens=24,max_reqs=4,ctx=96)
        ctx.callback(f.doCleanups)
        return hf,rt,s

    def test_real_cpu_all_rows_hf_forced_and_separate_free(self):
        c=case();c["requests"][1]["prompt_ids"]=[1,4,8]
        hf,_,_=self.model();ref=hf_capture(hf,c,"cpu");caps=[]
        for mode in ("teacher","serial","serial","free"):
            _,rt,s=self.model()
            out=run_scheduler(s,c,mode)
            self.assertEqual(rt.calls,len(out["calls"]));self.assertFalse(out["events"])
            caps.append(out)
        t,s1,s2,fr=caps
        _,_,ss=self.model();control=run_scheduler(ss,c,"teacher",selected_only=True)
        self.assertGreater(check_ordinary_projection(t,control),0)
        control["raw"]["0"]=control["raw"]["0"].clone();control["raw"]["0"][0,0]+=1
        with self.assertRaisesRegex(ValueError,"changed ordinary"):check_ordinary_projection(t,control)
        report=grade_numbers(c,t,ref,s1,s2,fr)
        self.assertEqual(report["phases"]["prefill"]["rows"],15);self.assertEqual(report["phases"]["decode"]["rows"],9)
        self.assertTrue(all(report["serial_independent_bitwise"].values()))
        self.assertTrue(report["phases"]["prefill"]["element_fails"]==report["phases"]["decode"]["element_fails"]==0)
        self.assertNotEqual(c["requests"][0]["forced_ids"],ref["free"]["0"]["tokens"][:-1])
        with self.assertRaises(ValueError):validate_routes(t["calls"],t["events"],1)
        altered=copy.deepcopy(t);altered["calls"][0]["ids"][0][0]+=1
        with self.assertRaisesRegex(ValueError,"prefix"):validate_runs(c,altered,"teacher")
        altered=copy.deepcopy(t);altered["calls"][0]["gens"][1][0]=altered["calls"][0]["gens"][0][0]
        with self.assertRaisesRegex(ValueError,"aliased"):validate_runs(c,altered,"teacher")

    def test_scores_and_panel_guard(self):
        c=case(8,16,32,True);case_check(c)
        c["requests"][0]["forced_ids"].pop()
        with self.assertRaises(ValueError):case_check(c)
        a=torch.arange(10,dtype=torch.float32);b=a.clone();b[-2:]=b[-2:].flip(0)
        self.assertFalse(score([(a,b)])["practical_pass"])
        self.assertFalse(score([(a,b)])["strict_pass"])
        self.assertTrue(score([(a,a)])["strict_pass"])
        with self.assertRaisesRegex(ValueError,"cosine"):score([(a,torch.zeros_like(a))])
        with self.assertRaises(ValueError):score([(a,torch.full_like(a,float("nan")))])
        v=score([(a,b)]+[(a,a)]*99)
        self.assertEqual(v["top1_rate"],.99);self.assertFalse(v["strict_pass"])
        c=case();c["limits"]["max_context_tokens"]=8
        with self.assertRaisesRegex(ValueError,"reservation"):case_check(c)

    def test_cancel_and_late_join_check_committed_prefix_only(self):
        c=case(3,4,8);c["requests"][-1]["admit_tick"]=2;c["requests"][0]["cancel_tick"]=6
        c["assertions"]={"require_live_join":True,"require_post_cancel":True}
        _,_,s=self.model();out=run_scheduler(s,c,"teacher")
        verified=validate_runs(c,out,"teacher")
        self.assertLess(verified["rows"]["0"],12);self.assertEqual(verified["rows"]["2"],12)
        c["requests"][0]["cancel_tick"]=2
        with self.assertRaises(ValueError):validate_runs(c,out,"teacher")

    def test_primary_128_prefill_256_forced_decode_full_vocab(self):
        # Full-size qualification PANEL on a tiny model. Never assert CUDA or full-checkpoint pass.
        from pathlib import Path
        import json,os
        c=case(8,16,32,True)
        c["assertions"]={"required_widths":[4],"require_q1_suffix":True,"require_multi_prefill":True,"require_cross_page":True}
        hf,_,_=self.model();ref=hf_capture(hf,c,"cpu");caps=[]
        for arm in ("teacher","serial","serial","free"):
            _,_,s=self.model();caps.append(run_scheduler(s,c,arm))
        r=grade_numbers(c,caps[0],ref,caps[1],caps[2],caps[3])
        self.assertEqual([r["phases"][p]["rows"] for p in ("prefill","decode")],[128,256])
        self.assertTrue(all(r["serial_independent_bitwise"].values()))
        # Preserve results, including strict failures, when invoked as an explicit qualification witness.
        path=os.environ.get("CASCADE_TINY_D2_WITNESS")
        if path:
            report=dict(scope="TINY_CPU_ONLY",real_gpu="NOT_RUN",http="NOT_RUN_IN_THIS_METHOD",
                        actual_hf_class=ref["class"],hf_source=ref["hf_source"],torch=str(torch.__version__),
                        vocab=len(ref["teacher"]["0"]["logits"][0]),case=c,scores=r)
            with Path(path).open("x") as f:json.dump(report,f,indent=2,allow_nan=False)

    def test_layer_bound_route_record_wrong_suffix_operator_or_fence_rejected(self):
        from tools.native_varlen_evidence import NAME,PREFILL,TICK,VARLEN_OP
        c={"tick":3,"phase":"prefill","owners":["s0","s1"],"request_ids":[1,2],"ids":[[7],[5]],"positions":[[16],[7]]}
        b=[NAME,PREFILL,"configured_prefill",False,"cuda_event",PREFILL,PREFILL,"prefill",2,None,None,None,None]
        e=dict(tick=3,layer=0,cuda_event_observed=True,event_class="torch.cuda.streams.Event",completion_fence_id="synthetic-oracle",status="completed",fallback=False,unresolved_error=False,
            engine_invoked=True,route_result="engine_returned",execution_path="paged_dispatcher",request_ids=[1,2],engine=PREFILL,
            dispatcher_backend=PREFILL,dispatcher_selected=PREFILL,binding=b,ops={"aten::_scaled_dot_product_attention_math":2},
            workload="short_suffix")
        # This is parser-only data. No GPU producer receipt nor CUDA status issued by validate_routes.
        validate_routes([c],[e],1)
        for q in [dict(e,workload="decode"),dict(e,workload="full_prefill"),dict(e,ops={VARLEN_OP:1}),
                  dict(e,status="submitted"),dict(e,cuda_event_observed=False),dict(e,request_ids=[2,1])]:
            with self.assertRaises(ValueError):validate_routes([c],[q],1)
        with self.assertRaises(ValueError):validate_routes([c],[e,e],1)

    def test_free_divergence_does_not_compare_different_prefixes(self):
        # A changed independent HF trajectory is checked internally, then no logits after first differing generated ID are scored.
        c=case(1,3,3);hf,_,_=self.model();ref=hf_capture(hf,c,"cpu");caps=[]
        for arm in ("teacher","serial","serial","free"):
            _,_,s=self.model();caps.append(run_scheduler(s,c,arm))
        z=ref["free"]["0"];j=(caps[3]["terminal"]["0"]["tokens"][0]+1)%hf.config.vocab_size
        z["logits"]=z["logits"].clone();z["logits"][2,j]=float(z["logits"][2].max()+3.);z["tokens"][0]=j;z["inputs"][3]=j
        report=grade_numbers(c,caps[0],ref,caps[1],caps[2],caps[3])
        self.assertEqual(report["natural_greedy"]["0"]["first_divergent_generated_index"],0)
        self.assertEqual(report["natural_greedy"]["0"]["same_prefix_rows"],3)
        self.assertFalse(report["strict"])


    def test_offline_grade_rejects_cpu_or_fictitious_hardware(self):
        # Real scope is minted only by live producer + clean pinned checkout. Here isolate its next guard.
        from tools.qualify_release_d2 import validate_identity
        with patch("tools.qualify_release_d2.source_id",return_value={}),patch("tools.qualify_release_d2.checked_sources",return_value=True):
            for hd in ({},{"torch":"2.4.1+cu121","device_name":"CPU"}, {"gpu_uuid":"0"*32,"driver_version":12010}):
                with self.assertRaisesRegex(ValueError,"physical card"):validate_identity({"source":{},"device":hd},[])

    def test_frozen_full_vocabulary_and_all_layers_even_if_outputs_agree(self):
        import hashlib,json
        from tools.qualify_release_d2 import actual_geometry,bind_geometry
        cfg=json.dumps({"vocab_size":64,"num_hidden_layers":2})
        ident={"checkpoint_config_utf8":cfg,"checkpoint":{"config.json":hashlib.sha256(cfg.encode()).hexdigest()},"layers":2}
        self.assertEqual(actual_geometry(ident),(2,64))
        bad=dict(ident,layers=1)
        with self.assertRaisesRegex(ValueError,"geometry"):actual_geometry(bad)
        with self.assertRaisesRegex(ValueError,"config bytes"):actual_geometry(dict(ident,checkpoint_config_utf8="{}"))
        for arm in ("teacher","serial","free","ordinary"):
            good={"layers":2,"raw":{"r":torch.ones(8,64)}}
            bind_geometry(arm,good,2,64)
            with self.assertRaisesRegex(ValueError,"layer count"):bind_geometry(arm,dict(good,layers=1),2,64)
            with self.assertRaisesRegex(ValueError,"vocabulary"):bind_geometry(arm,dict(good,raw={"r":torch.ones(8,63)}),2,64)
        for which in ("teacher","free"):
            b={key:{"r":{"logits":torch.ones(48,64)}} for key in ("teacher","free")}
            b[which]["r"]["logits"]=b[which]["r"]["logits"][:,:63]
            with self.assertRaisesRegex(ValueError,"vocabulary"):bind_geometry("hf",b,2,64)

    def test_frozen_config_cannot_be_replaced_with_shorter_checkpoint_inventory(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from tools.qualify_release_d2 import frozen_inventory
        with TemporaryDirectory() as td:
            f=Path(td)/"weights.sha256"
            f.write_text("a target/config.json\nb target/shard.safetensors\nc sibling/config.json\n")
            row={"checkpoint_name":"target","checkpoint":{"config.json":"a","shard.safetensors":"b"}}
            frozen_inventory(row,f)
            with self.assertRaisesRegex(ValueError,"inventory"):frozen_inventory(dict(row,checkpoint={"config.json":"a"}),f)
            with self.assertRaisesRegex(ValueError,"inventory"):frozen_inventory(dict(row,checkpoint_name="sibling"),f)
