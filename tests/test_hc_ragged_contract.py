"""New scopes use explicit legacy boundaries. No CUDA/runtime qualification here."""
from dataclasses import replace
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
import torch

from layer_streaming.attention.paged import native_varlen_pack as core
from layer_streaming.batch_schedule import WorkItemMeta
from layer_streaming.kv.ragged_api import RaggedBatchKVCache
from tests.test_dynamic_varlen_independent import budget, make_case
from layer_streaming.attention.paged.abi import PagedAttentionInput


class HardcodeRaggedTest(unittest.TestCase):
    def test_n1_to_16_three_geometries_two_pages_against_logical_weights(self):
        for n in range(1, 17):
            for h, k, d in ((4,4,16),(4,2,16),(4,1,16)):
                for p in (4,16):
                    with self.subTest(n=n,g=(h,k,d),page=p):
                        lens=tuple((p-1,p,p+1,2*p+1)[i%4] for i in range(n))
                        req,gold=make_case(n,(h,k,d),p,lengths=lens)
                        kw=dict(expected_device="cpu",host_abi_type=PagedAttentionInput,
                                rows=n,geometry=(h,k,d),page_size=p,max_visible=max(lens),workspace_bytes=budget(req))
                        lookup=core.prepare_lookup_torch(req,**kw)
                        operands,metrics=core.pack_torch_operands(req,lookup)
                        self.assertEqual(operands[3].tolist(),list(range(n+1)))
                        for column,actual in enumerate(operands[1:3]):
                            want=torch.cat([row[column].repeat_interleave(h//k,1) for row in gold])
                            self.assertTrue(torch.equal(actual,want))
                        for change in (dict(workspace_bytes=None),dict(workspace_bytes=budget(req)-1),dict(max_visible=max(lens)-1)):
                            with self.assertRaises(ValueError): core.prepare_lookup_torch(req,**(kw|change))
                        self.assertTrue(metrics["gathers_full_visible_kv"])
        with self.assertRaises(TypeError):
            core.prepare_lookup_torch(req,expected_device="cpu",host_abi_type=PagedAttentionInput)

    def test_missing_or_replaced_metadata_cannot_submit_or_attend(self):
        rt=Mock(num_kv_heads=1,num_query_heads=1,head_dim=1)
        st=NS(request_id=3,sequence_length=15,pending_append=None,version=1)
        a=RaggedBatchKVCache(rt,(st,))
        x=torch.ones(1,1,1,1)
        a.set_work_item((1,))
        with self.assertRaisesRegex(ValueError,"scheduled work item"):
            a.append_only(0,x,x)
        rt.append.assert_not_called()
        m=WorkItemMeta.capture("prefill",(st,),(1,),((15,),))
        a.work_item_meta=m
        a.set_work_item((1,))
        a.work_item_meta=replace(m, phase="decode")
        with self.assertRaisesRegex(ValueError,"replaced"):
            a.append_only(0,x,x)
        a.work_item_meta=m
        with self.assertRaisesRegex(ValueError,"scheduled work item"):
            a.attend(0,x,position_ids=torch.tensor([[15]]))
        a.append_only(0,x,x)
        rt.attend.return_value=NS(output=torch.ones(1,1,1))
        a.attend(0,x,position_ids=torch.tensor([[15]]))
        self.assertEqual(rt.attend.call_args.kwargs["phase"],"prefill")
        a.work_item_meta=None
        with self.assertRaisesRegex(ValueError,"scheduled work item"):
            a.attend(0,x,position_ids=torch.tensor([[15]]))
        rt.attend.assert_called_once()
        from layer_streaming.batch_generation import run_batch_work_item
        early=RaggedBatchKVCache(rt,(st,))
        ex=Mock(kv_cache=early)
        early.work_item_meta=Mock()
        with self.assertRaisesRegex(ValueError,"requires scheduler WorkItemMeta"):
            run_batch_work_item(ex,NS(),(st.request_id,),([13],),([15],))
        ex.begin.assert_not_called()
        legacy=RaggedBatchKVCache.legacy(rt,(st,)).set_work_item((1,))
        legacy.append_only(0,x,x)
        legacy.attend(0,x,position_ids=torch.tensor([[15]]))
        self.assertEqual(rt.attend.call_args.kwargs["phase"],"decode")

    def test_wrong_absolute_position_is_refused_without_forging_completion(self):
        from layer_streaming.kv import PagedKVRuntime
        for mutation in ("correct", "stale", "modified", "replaced"):
            with self.subTest(mutation=mutation), PagedKVRuntime(
                    layer_count=1,num_query_heads=1,num_kv_heads=1,head_dim=4,
                    page_count=4,page_size=16,dtype=torch.bfloat16,device="cpu",
                    allow_reference=True) as kv:
                st=kv.create_request(12,99)
                a=RaggedBatchKVCache(kv,[st])
                for start,n,phase in ((0,3,"prefill"),(3,1,"decode")):
                    a.work_item_meta=WorkItemMeta.capture(phase,(st,),(n,))
                    a.set_work_item((n,))
                    with torch.inference_mode():
                        pos=(a.create_work_positions("cpu") if mutation!="stale"
                             else torch.arange(start,start+n).view(1,-1))
                    q=k=torch.zeros((1,1,n,4),dtype=torch.bfloat16)
                    v=torch.tensor([1.,2.,4.,8.][start:start+n],
                                   dtype=torch.bfloat16).view(1,1,n,1).expand_as(q).contiguous()
                    if mutation=="modified" and start:
                        pos.fill_(1)
                        with self.assertRaisesRegex(ValueError,"modified before KV append"):
                            a.append_only(0,k,v)
                        self.assertEqual(st.sequence_length,3)
                        break
                    a.append_only(0,k,v)
                    if start and mutation in ("stale","replaced"):
                        old=kv.profile_stats()["actual_attention_execution_summary"]["total_calls"]
                        if mutation=="stale":
                            with torch.inference_mode(): pos.fill_(1)
                        else:
                            pos=pos.clone()
                        with self.assertRaisesRegex(ValueError,"absolute positions|packed positions"):
                            a.attend(0,q,position_ids=pos)
                        self.assertEqual(kv.profile_stats()["actual_attention_execution_summary"]["total_calls"],old)
                    else:
                        out=a.attend(0,q,position_ids=pos)
                        if start: self.assertEqual(out.flatten().tolist(),[3.75]*4)

    def test_cpu_manifest_public_service_never_uses_shape_phase(self):
        import tempfile
        from pathlib import Path
        from layer_streaming.entry_manifest import load_manifest,serve_manifest,execute_requests
        from tools.make_manifest_tiny_checkpoint import fixture,body,hf_ids
        events=[]
        original=RaggedBatchKVCache.set_work_item
        def trace(c,lengths):
            result=original(c,lengths)
            self.assertFalse(c._legacy_shape_phase)
            self.assertIs(type(c.work_item_meta),WorkItemMeta)
            events.append((c.work_item_meta.phase,tuple(lengths)))
            return result
        with tempfile.TemporaryDirectory() as tmp:
            hf,path=fixture(Path(tmp))
            prompts=[[1,6],[3,8,7],[9]]
            gold=[hf_ids(hf,x,3) for x in prompts]
            def ready(svc,ident):
                reply=execute_requests(svc,ident,[body(x,3) for x in prompts])
                self.assertEqual([r["token_ids"] for r in reply["results"]],gold)
                self.assertEqual(reply["observation"]["peak_batch_width"],3)
            with patch.object(RaggedBatchKVCache,"set_work_item",trace):
                serve_manifest(load_manifest(path),on_ready=ready)
        self.assertEqual(events,[("prefill",(2,3,1)),("decode",(1,1,1)),("decode",(1,1,1))])

    def test_legacy_constructor_replays_old_mixed_step_without_weakening_scheduled(self):
        from layer_streaming.batch_scheduler import ContinuousBatchScheduler as S
        from layer_streaming import SamplingConfig
        from tests.test_batch_scheduler import BatchSchedulerTest, FakeKVRuntime
        def run(factory):
            s=factory(FakeKVRuntime(24),NS(kv_cache=None,top_k=2),NS(device="cpu"),
                      max_active=2,max_batch_size=2,prefill_chunk_tokens=2)
            log=[]
            def execute(ex,rt,ids,ts,ps):
                log.append((ids,tuple(map(len,ts)),getattr(ex.kv_cache.work_item_meta,"phase",None)))
                return BatchSchedulerTest.fake_work(ex,rt,ids,ts,ps)
            with patch("layer_streaming.batch_scheduler.run_batch_work_item",side_effect=execute):
                c=SamplingConfig(top_k=1,max_new_tokens=3)
                s.submit(10,[1],c);s.step();s.submit(11,[2,3,4],c)
                while s.active or s.queued:s.step()
            s.close()
            return log
        self.assertEqual(run(S),run(S.legacy))
        legacy=run(S.legacy)
        self.assertIn(((10,11),(1,2),None),[(tuple(i),n,p) for i,n,p in legacy])
        strict=run(S.scheduled)
        self.assertTrue(all(p in ("prefill","decode") for _,_,p in strict))
        self.assertTrue(all(all(q==1 for q in n) for _,n,p in strict if p=="decode"))
        with self.assertRaisesRegex(ValueError,"override"):
            S.scheduled(None,None,None,require_explicit_phase=False)

    def test_new_declarations_do_not_consult_legacy_recipes(self):
        from layer_streaming.attention.paged.native_flash_sdpa_b2_pack import Lookup
        replay = Lookup((0,), (0,1), (0,1), 1)
        self.assertEqual((replay.geometry,replay.page_size), ((32,8,128),16))
        from tests.test_dynamic_varlen_route_independent import plan
        from layer_streaming.batch_schedule_compat import _project_batch_capability
        for n in (6,11,13):
            item=plan(max_batch_requests=n)
            provider=item.registry().get(item.provider).attention_backend
            with patch("layer_streaming.legacy_schedule_capability.project_fixed_recipe",
                       side_effect=AssertionError("legacy recipe consulted")):
                cap=_project_batch_capability(provider,item.provider)
            self.assertEqual(cap.decode_widths,range(1,n+1))
            self.assertNotIn(n+1,cap.decode_widths)

    def test_direct_page_rows_report_singleton_width_not_outer_batch(self):
        from tests.test_flash2_physical_domain import make,PLAN
        from layer_streaming.attention.paged.flash2_bf16 import Flash2PagedBF16Research
        req,_=make(PLAN)
        req.validate=lambda: None
        op=Flash2PagedBF16Research(PLAN)
        dims=[]
        def leaf(**kw):
            self.assertEqual(kw["k"].data_ptr(),req.key_pool_view.data_ptr())
            self.assertEqual(kw["v"].data_ptr(),req.value_pool_view.data_ptr())
            dims.append(kw["block_table"].shape[0])
            kw["out"].zero_()
        with patch.object(op,"_check_device"),patch("layer_streaming.attention.paged.flash2_bf16.flash2_kernel",return_value=leaf):
            met=op.prefill(req).provider_metrics
        self.assertEqual(dims,[1,1,1])
        self.assertEqual((met["scheduled_request_count"],met["attention_operator_calls"],met["attention_batch_size"]),(3,3,1))
        self.assertFalse(met["gathers_full_visible_kv"])

    def test_real_cpu_scheduler_six_active_four_rows_and_15_plus_one(self):
        import json
        from layer_streaming import SamplingConfig,batch_scheduler
        from layer_streaming.attention.paged.tiered_ragged_research import TieredDenseRaggedPlan
        from tests.test_ragged_prefill_schedule import RaggedPrefillSchedule
        from tests.test_tiered_dense_ragged_research import make
        with make(dtype=torch.bfloat16,layers=2,d=4,hot=12,logical=48) as kv, torch.inference_mode():
            p=TieredDenseRaggedPlan("cpu",6,96,24,15,4<<20,allow_ragged_prefill=True)
            _,_,rt,s,_=RaggedPrefillSchedule.model(self,kv,p,active=6,n=4,chunk=15,max_tokens=24,max_reqs=4)
            events=[]; peaks=[]
            real=batch_scheduler.run_batch_work_item
            def work(ex,rt,ids,rows,positions):
                m=ex.kv_cache.work_item_meta
                m.check_live(ex.kv_cache.states);m.check_positions(positions)
                self.assertEqual(m.request_ids,tuple(ids))
                self.assertLessEqual(len(ids),4);self.assertLessEqual(sum(m.query_lengths),24)
                self.assertLessEqual(max(m.query_lengths),15)
                peaks.append(len(s.active))
                events.append((m.phase,m.request_ids,m.starts,m.query_lengths))
                return real(ex,rt,ids,rows,positions)
            def submit(i,n,g):
                s.submit(i,tuple(1+j%53 for j in range(n)),SamplingConfig(top_k=3,max_new_tokens=g))
            with patch.object(batch_scheduler,"run_batch_work_item",work):
                submit(10,16,8);s.step();s.step()
                self.assertEqual(events[:2],[("prefill",(10,),(0,),(15,)),("prefill",(10,),(15,),(1,))])
                for i,n,g in [(11,1,6),(12,4,5),(13,19,4),(14,1,1),(15,32,7)]: submit(i,n,g)
                s.step();s.cancel(15);submit(16,8,4)
                for _ in range(80):
                    if not s.active and not s.queued:break
                    s.step()
            self.assertEqual(max(peaks),6)
            self.assertEqual(s.requests[15].status,"cancelled")
            self.assertTrue(all(s.requests[i].status=="finished" for i in (10,11,12,13,14,16)))
            self.assertTrue(any(ph=="decode" and len(ids)==4 for ph,ids,*_ in events))
            self.assertEqual(rt.calls,len(events));self.assertEqual(kv.page_pool.allocated_pages,0)
            print("HC08_WORK_ITEMS="+json.dumps(events,separators=(",",":")))
            s.close()

    def test_same_scheduler_cpu_decode_width_transition(self):
        from layer_streaming import SamplingConfig,batch_scheduler
        from layer_streaming.attention.paged.tiered_ragged_research import TieredDenseRaggedPlan
        from tests.test_ragged_prefill_schedule import RaggedPrefillSchedule
        from tests.test_tiered_dense_ragged_research import make
        with make(dtype=torch.bfloat16,layers=2,d=4,hot=16,logical=48) as kv, torch.inference_mode():
            p=TieredDenseRaggedPlan("cpu",9,96,32,15,4<<20,allow_ragged_prefill=True)
            _,_,_,s,_=RaggedPrefillSchedule.model(self,kv,p,active=9,n=9,chunk=15,max_tokens=32,max_reqs=9)
            sids=tuple(range(100,109)); widths=[]; real=batch_scheduler.run_batch_work_item
            def record(ex,rt,ids,rows,positions):
                m=ex.kv_cache.work_item_meta
                m.check_live(ex.kv_cache.states);m.check_positions(positions)
                self.assertEqual(m.phase,"decode");widths.append(m.width)
                return real(ex,rt,ids,rows,positions)
            previous=0
            try:
                for n in (1,3,5,9,4,1):
                    if n>previous:
                        new=sids[previous:n]
                        for i in new:s.submit(i,(i%32,),SamplingConfig(top_k=3,max_new_tokens=24))
                        # Let the public scheduler admit the new rows, without changing a control limit.
                        for _ in range(10):
                            s.step()
                            if all(s.requests[i].generated for i in new):break
                        self.assertTrue(all(s.requests[i].generated for i in new))
                    elif n<previous:
                        for i in sids[n:previous]:s.cancel(i)
                    with patch.object(batch_scheduler,"run_batch_work_item",record):
                        self.assertEqual(set(s.step()), set(sids[:n]))
                    previous=n
                self.assertEqual(widths,[1,3,5,9,4,1])
            finally:
                s.close()
            self.assertEqual(kv.page_pool.allocated_pages,0)

    def test_pack_cpu_observed_tensor_peak_not_cuda_allocator_peak(self):
        # Count simultaneously live CPU tensor storages created by pack only.
        # Exclude the existing Q and page pools; include actual index and K/V operands.
        # This is not the allocator's reserved memory or the opaque CUDA op workspace.
        import weakref
        from torch.utils._python_dispatch import TorchDispatchMode
        from torch.utils._pytree import tree_leaves
        req,_=make_case(11,(4,2,16),4,lengths=tuple(2+i for i in range(11)))
        kw=dict(expected_device="cpu",host_abi_type=PagedAttentionInput,rows=11,geometry=(4,2,16),
                page_size=4,max_visible=12,workspace_bytes=budget(req))
        lookup=core.prepare_lookup_torch(req,**kw)
        existing={t.untyped_storage().data_ptr() for t in (req.query,req.key_pool_view,req.value_pool_view)}
        live=[];peak=[0]
        class Seen(TorchDispatchMode):
            def __torch_dispatch__(self,func,types,args=(),kwargs=None):
                out=func(*args,**(kwargs or {}))
                live.extend(weakref.ref(t) for t in tree_leaves(out) if isinstance(t,torch.Tensor))
                storage={}
                for ref in live:
                    t=ref()
                    if t is not None:
                        self_device=t.device.type
                        if self_device!="cpu": raise AssertionError("non-CPU storage in CPU witness")
                        st=t.untyped_storage();ptr=st.data_ptr()
                        if ptr not in existing: storage[ptr]=st.nbytes()
                peak[0]=max(peak[0],sum(storage.values()))
                return out
        with Seen():
            operands,metrics=core.pack_torch_operands(req,lookup)
        self.assertEqual(operands[0].shape[0],11)
        self.assertGreaterEqual(peak[0],metrics["repeated_kv_payload_bytes"])
        self.assertLessEqual(peak[0],kw["workspace_bytes"])
        print("HC10_CPU_PACK_PEAK",peak[0],"declared workspace bound",kw["workspace_bytes"])

    def test_phase_required_executor_without_fixed_width_or_linear_sidecar(self):
        from layer_streaming import ContinuousBatchScheduler, SamplingConfig
        from tests.test_batch_scheduler import BatchSchedulerTest,FakeKVRuntime
        seen=[]
        class DistributedDouble:
            device=torch.device("cpu")
            requires_explicit_phase=True
            def run_batch_work_item(self,ex,ids,tokens,pos):
                m=ex.kv_cache.work_item_meta
                m.check_live(ex.kv_cache.states);m.check_positions(pos)
                self_test.assertFalse(ex.kv_cache._legacy_shape_phase)
                seen.append((m.phase,tuple(ids),m.starts,m.query_lengths))
                return BatchSchedulerTest.fake_work(ex,self,ids,tokens,pos)
        self_test=self
        s=ContinuousBatchScheduler(FakeKVRuntime(32),NS(top_k=2,kv_cache=None),DistributedDouble(),
                                   max_active=3,max_batch_size=3,prefill_chunk_tokens=2)
        try:
            for i,p in enumerate(((1,2,3),(4,),(5,))):
                s.submit(i,p,SamplingConfig(top_k=1,max_new_tokens=3))
            for _ in range(30):
                if not s.active and not s.queued:break
                s.step()
            self.assertEqual({s.requests[i].status for i in range(3)},{"finished"})
            self.assertTrue(any(ph=="prefill" and ids==(0,) and start==(2,) and q==(1,)
                                for ph,ids,start,q in seen))
            self.assertTrue(any(ph=="decode" and len(ids)>=2 for ph,ids,_,_ in seen))
        finally:s.close()
