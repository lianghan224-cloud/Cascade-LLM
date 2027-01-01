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
        c={"tick":3,"phase":"prefill","owners":["s0","s1"],"request_ids":[1,2],"active":[["s0",1,1,1],["s1",2,2,1]],"gens":[[1,1],[2,1]],"ids":[[7],[5]],"positions":[[16],[7]]}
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


class ReleaseCoverage(unittest.TestCase):
    """Small call sequences only. Full D2 still requires real physical and numerical evidence."""

    def setUp(self):
        from tools.d2_coverage import SCHEMA
        self.panel = case(2, 3, 1)
        self.panel["limits"].update(max_batch_requests=2, prefill_chunk_tokens=3)
        self.policy = dict(schema=SCHEMA, mode="fixed_chunks", case_sha256="a"*64,
                           entry_sha256="b"*64, prefill_peak=2, decode_peak=2)
        self.batch = self.calls([3])
        self.single = self.calls([3], True)
        def arm(steps):
            return dict(projection="diagnostic_all", calls=copy.deepcopy(steps),
                        ordinary_control=dict(projection="ordinary_selected", calls=copy.deepcopy(steps)))
        self.caps = dict(teacher=arm(self.batch), free=arm(self.batch),
                         s1=arm(self.single), s2=arm(self.single))

    def calls(self, chunks, single=False, split_decode=False, split_prompt=False):
        rows = []
        batch = self.panel["requests"]
        for group in ([[r] for r in batch] if single else [batch]):
            start = 0
            for index, n in enumerate(chunks + [1]):
                decode = index == len(chunks)
                split = split_decode if decode else split_prompt
                for owners in ([[r] for r in group] if split else [group]):
                    rows.append(dict(owners=[r["id"] for r in owners], active=[[r["id"]] for r in group],
                                     phase="decode" if decode else "prefill", tick=len(rows),
                                     positions=[list(range(start, start+n)) for r in owners],
                                     ids=[(r["prompt_ids"]+r["forced_ids"])[start:start+n] for r in owners]))
                start += n
        return rows

    def verdict(self):
        from tools.d2_coverage import evaluate
        return evaluate(self.panel, self.caps, self.policy, "a"*64, "b"*64)["passed"]

    def test_good_serial_and_batch(self):
        self.assertTrue(self.verdict())

    def test_missing_contract_or_wrong_case_or_weaker_width(self):
        original = self.policy
        for p in (None, {}, dict(original, case_sha256="c"*64), dict(original, entry_sha256="d"*64),
                  dict(original, prefill_peak=1), dict(original, decode_peak=1), dict(original, mode="dynamic")):
            self.policy = p
            self.assertFalse(self.verdict())

    def test_separate_prefill_and_decode_width(self):
        for kwargs in (dict(split_decode=True), dict(split_prompt=True), dict(single=True)):
            cap = self.caps["teacher"]
            cap["calls"] = cap["ordinary_control"]["calls"] = self.calls([3], **kwargs)
            self.assertFalse(self.verdict())

    def test_split_whole_and_wrong_partition(self):
        cap = self.caps["free"]
        cap["calls"] = cap["ordinary_control"]["calls"] = self.calls([1,2])
        self.assertFalse(self.verdict())
        self.panel["limits"]["prefill_chunk_tokens"] = 2
        for role, obj in self.caps.items():
            obj["calls"] = obj["ordinary_control"]["calls"] = self.calls([2,1], role.startswith("s"))
        self.assertTrue(self.verdict())
        self.caps["s2"]["calls"] = self.calls([1,2], True)
        self.assertFalse(self.verdict())

    def test_ordinary_serial_and_stale_positions(self):
        original = copy.deepcopy(self.caps)
        self.caps["teacher"]["ordinary_control"]["calls"] = self.single
        self.assertFalse(self.verdict())
        self.caps = copy.deepcopy(original)
        self.caps["s1"]["calls"] = self.batch
        self.assertFalse(self.verdict())
        self.caps = copy.deepcopy(original)
        self.caps["s2"]["calls"][0]["positions"][0][0] = 1
        self.assertFalse(self.verdict())
        del self.caps["s2"]
        self.assertFalse(self.verdict())


class GatherSDPACompatibility(unittest.TestCase):
    def test_norm_projection_geometry_tracks_each_prompt(self):
        from types import SimpleNamespace as NS
        from layer_streaming.llama31 import Llama31DecodeExecutor, _rms_norm
        # Original live split contained 7, 1 and 8 rows for a 16-token prompt.
        # CPU results alone cannot witness the SM89 reduction algorithm.
        # Check the actual input shape presented to the FP32 reduction.
        for tail in [(64,), (4,16)]:
            x = torch.arange(16*64, dtype=torch.bfloat16).view(1,16,*tail)/64
            w = torch.linspace(.5, 1.5, tail[-1]).bfloat16()
            chunks=x.split((7,1,8), dim=1)
            meta=NS(phase="prefill",starts=(0,7,8),width=3)
            state=NS(block_table=NS(max_length=32))
            cache=NS(prefill_projection_rows=(16,16,16),work_item_meta=meta,states=(state,)*3)
            ex = object.__new__(Llama31DecodeExecutor)
            ex.kv_cache = cache
            ex.requestwise_linear = True
            ex._request_chunks = lambda val, **kw: chunks
            seen=[]
            mean=torch.Tensor.mean
            def trace(t,*args,**kwargs):
                seen.append(tuple(t.shape))
                return mean(t,*args,**kwargs)
            run=Llama31DecodeExecutor._requestwise_rms_norm
            with patch.object(torch.Tensor,"mean",trace):
                y=run(ex,x,w,1e-5)
            self.assertEqual(seen,[tuple(t.shape) for t in chunks])
            self.assertTrue(torch.equal(y,_rms_norm(x,w,1e-5)))
            self.assertEqual(y.untyped_storage().nbytes(),y.numel()*y.element_size())
            cache.prefill_projection_rows=(1024,1024,1024)
            seen.clear()
            with patch.object(torch.Tensor,"mean",trace):
                run(ex,x,w,1e-5)
            self.assertEqual(seen,[tuple(t.shape) for t in chunks])

    def test_streamed_projection_tile_tail_and_launch_identity(self):
        from layer_streaming.mixed_vocab import project_by_request, head_tile_rows
        from tools.native_d2_identity import validate_head, validate_sdpa_head
        self.assertEqual(head_tile_rows(8, 2, 112, 3), 6)
        self.assertEqual(head_tile_rows(4096,2,128<<20,512,phase="decode"),4096)
        self.assertEqual(head_tile_rows(4096,2,128<<20,512,phase="prefill"),8192)
        with self.assertRaises(ValueError):
            head_tile_rows(8, 2, 47, 3)
        x = torch.arange(40, dtype=torch.bfloat16).view(1,5,8)
        weight = torch.arange(80, dtype=torch.bfloat16).view(10,8) / 64
        records = []
        parts = []
        for start, end in ((0,6),(6,10)):
            w = weight[start:end]
            parts.append(project_by_request(x,w,((2,2),(3,3)),"streamed",start,end-start,records.append))
        self.assertTrue(torch.equal(torch.cat(parts, -1), torch.nn.functional.linear(x, weight).float()))
        validate_head(records,5,10)
        row = dict(head=records,head_launches=[["aten.linear.default",r["m"],r["n"],8,"torch.bfloat16"] for r in records])
        validate_sdpa_head(row,"streamed",[2,3],[2,3],10,hidden_size=8,tile_rows=6)
        for k, n in ((7,6),(8,5)):
            with self.assertRaisesRegex(ValueError,"projection"):
                validate_sdpa_head(row,"streamed",[2,3],[2,3],10,hidden_size=k,tile_rows=n)
        row["head_launches"][1][1] = 2
        with self.assertRaisesRegex(ValueError,"projection"):
            validate_sdpa_head(row,"streamed",[2,3],[2,3],10,hidden_size=8,tile_rows=6)
        with self.assertRaises(ValueError):
            project_by_request(x,weight,((5,4),),"resident",0,10,None)

    def test_failed_projection_must_drain_both_streams_before_reuse(self):
        import threading
        from unittest.mock import Mock
        from layer_streaming.mixed_runtime import MixedDtypeRuntime
        runtime = MixedDtypeRuntime.__new__(MixedDtypeRuntime)
        runtime._closed = runtime._closing = False
        runtime._transfer_failure = None
        runtime._step_lock = threading.Lock()
        runtime.copy_stream = Mock()
        runtime.compute_stream = Mock()
        with self.assertRaisesRegex(ValueError,"projection"):
            with runtime.vocab_transfer(()):
                raise ValueError("projection")
        runtime.copy_stream.synchronize.assert_called_once()
        runtime.compute_stream.synchronize.assert_called_once()
        held = (object(),)
        runtime.copy_stream.synchronize.side_effect = RuntimeError("undrained")
        with self.assertRaisesRegex(RuntimeError,"quarantined"):
            with runtime.vocab_transfer(held):
                raise ValueError("projection")
        self.assertEqual(runtime.compute_stream.synchronize.call_count,2)
        self.assertIs(runtime._retained_vocab_buffers,held)
        with self.assertRaisesRegex(RuntimeError,"unavailable"):
            with runtime.vocab_transfer(()):
                self.fail("reused undrained slot")

    def test_physical_guard_tracks_prompt_rows_independently_of_kv(self):
        from types import SimpleNamespace
        from layer_streaming.backend_capability import BackendPhasePlan
        from layer_streaming.batch_schedule import WorkItemMeta
        plan = SimpleNamespace(prefill_m_values=(64,127,128,129),prefill_m_limit=129,
                               requestwise_linear=True)
        meta = WorkItemMeta("prefill", ("a","b","c"), (0,64,64), (64,64,64), (1,1,1))
        validate = BackendPhasePlan.check_item
        self.assertEqual(validate(plan,meta,True), (64,64,64))
        with self.assertRaises(TypeError):
            validate(plan,meta,True,projection_rows=(127,128,129))

    def test_padded_projection_crops_storage_and_preserves_real_rows(self):
        from layer_streaming.llama31 import Llama31DecodeExecutor
        x=torch.arange(12,dtype=torch.float32).view(1,3,4)
        ex=object.__new__(Llama31DecodeExecutor)
        ex._request_chunks=lambda a: a.split((2,1),dim=1)
        ex.kv_cache=None
        ex.linear_profile_callback=ex.linear_trace_callback=None
        ex._matrix_key=lambda *a:"linear"
        with patch.object(torch.nn.functional,"linear",wraps=torch.nn.functional.linear) as launches:
            y=ex._linear(0,"q_proj",x,torch.eye(4))
        self.assertTrue(torch.equal(y,x))
        self.assertEqual([a.args[0].shape[1] for a in launches.call_args_list],[2,1])

    def test_suffix_square_causal_preserves_offsets_and_private_pages(self):
        from tests.test_gather_sdpa_absolute_positions import fixture
        from layer_streaming.attention.paged.reference import GatherSDPAPrefillBackend
        from layer_streaming.kv.errors import KVUnsupportedError
        from unittest.mock import patch
        from torch.nn import functional as F
        op=GatherSDPAPrefillBackend()
        lens=[17,65,127,128,129,130,131,132]
        for size in lens:
            for count in (1, 3):
                req=fixture((size,range(size-count,size),range((size+15)//16)))
                with patch.object(F,"scaled_dot_product_attention",wraps=F.scaled_dot_product_attention) as calls:
                    y=op.prepare_budgeted_ragged_prefill(req,2**24)().output
                self.assertEqual(calls.call_args.args[0].shape[2],count)
                self.assertFalse(calls.call_args.kwargs["is_causal"])
                mask=calls.call_args.kwargs["attn_mask"]
                if count==1:
                    self.assertIsNone(mask)
                else:
                    self.assertEqual(tuple(mask.shape),(1,1,count,size))
                    self.assertEqual(mask.sum(-1).flatten().tolist(),list(range(size-count+1,size+1)))
                self.assertEqual(y.shape,(count,2,4))
                for j in range(count):
                    self.assertTrue(torch.all(y[j]==size-count+j+1))
                with self.assertRaises(KVUnsupportedError):
                    op.prepare_budgeted_ragged_prefill(req,1)
        with self.assertRaises(KVUnsupportedError):
            op.prepare_budgeted_ragged_prefill(fixture((17,[12],[0,1])),2**24)

    def test_compatibility_decode_has_independent_route(self):
        from layer_streaming.attention.paged.native_varlen_research import (
            NativeVarlenResearchPlan, SDPA, SDPA_TICK, SDPA_OP, NAME)
        from layer_streaming.attention_target import AttentionTarget
        plan=NativeVarlenResearchPlan(target=AttentionTarget("sm89"),device_index=0,
            geometry=(32,8,128),page_size=16,max_batch_requests=3,max_visible_length=133,
            workspace_bytes=128*2**20,max_prefill_tokens=64,max_prefill_batch_tokens=192,provider=SDPA)
        reg=plan.registry()
        self.assertEqual(plan.resolve_service(reg).decode,SDPA)
        with self.assertRaises(ValueError):
            plan.verify_registry(reg,NAME,"gather_sdpa_prefill")
        c=dict(tick=3,phase="decode",owners=["a","b"],request_ids=[1,2],
               active=[["a",1,1,1],["b",2,2,1]],gens=[[1,1],[2,1]],ids=[[7],[5]],positions=[[16],[7]])
        b=[SDPA,SDPA,"native_decode",False,"cuda_event",SDPA,SDPA,"decode",2,SDPA_TICK,SDPA_OP,1,2]
        e=dict(tick=3,layer=0,cuda_event_observed=True,event_class="torch.cuda.streams.Event",
               completion_fence_id="parser-test",status="completed",fallback=False,unresolved_error=False,
               engine_invoked=True,route_result="engine_returned",execution_path="paged_dispatcher",
               request_ids=[1,2],engine=SDPA,dispatcher_backend=SDPA,dispatcher_selected=SDPA,binding=b,
               ops={"aten::_scaled_dot_product_flash_attention":2,"aten::_flash_attention_forward":2},
               workload="decode")
        validate_routes([c],[e],1,provider=SDPA)
        with self.assertRaises(ValueError):
            validate_routes([c],[e],1)
        for bad in (dict(e,ops={"aten::_flash_attention_forward":1}),dict(e,binding=b[:-2]+[2,1]),
                    dict(e,ops={"aten::_scaled_dot_product_flash_attention":1})):
            with self.assertRaises(ValueError):
                validate_routes([c],[bad],1,provider=SDPA)
