"""Independent request-private ragged Active Tier witnesses; CPU payloads are not CUDA evidence."""
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch
from layer_streaming.attention.paged.tiered_ragged_research import TieredDenseRaggedPlan
from layer_streaming.kv.errors import KVCapacityError, KVLifecycleError
from layer_streaming.kv.page_view import SelectedPageView
from layer_streaming.kv.runtime import PagedKVRuntime
from layer_streaming.kv_policy import KVPolicy


def make(*, kh=2, h=6, d=8, hot=6, n=5, budget=2**20, bind=True, layers=2):
    p=16
    size=2*layers*kh*p*d*2
    policy=KVPolicy(storage="gpu_cpu",dtype="fp16",selection="none",reuse="request_only",
        attention_backend="reference_paged_exact",page_size=p,
        gpu_hot_budget_bytes=hot*size,cpu_budget_bytes=48*size,
        gpu_high_watermark_bytes=hot*size,gpu_low_watermark_bytes=(hot-1)*size)
    r=PagedKVRuntime(layer_count=layers,num_query_heads=h,num_kv_heads=kh,head_dim=d,
        page_count=48,page_size=p,dtype=torch.float16,device="cpu",policy=policy,
        allow_reference=True,prefetch_timeout_seconds=2.,
        tier_tensor_factory=lambda shape,**kw:torch.empty(shape,dtype=kw["dtype"],device="cpu"))
    if bind: TieredDenseRaggedPlan("cpu",n,48,64,32,budget).bind(r)
    return r


def sample(id_,layer,start,n,heads,dim,salt):
    g=torch.Generator().manual_seed(731*id_+73*layer+11*start+salt)
    x=torch.randn(n,heads,dim,generator=g)
    if salt==3:x=x+(id_%7)-3+torch.arange(heads).view(1,heads,1)*1.5
    return x.half()


def ref(query,key,value,start,*,wrong_groups=False):
    # Full dense float64, one token/head at a time. No Cascade/PyTorch attention,
    # physical slot/page, online normalization, or product from the implementation.
    q=query.double().numpy();k=key.double().numpy();v=value.double().numpy()
    out=np.empty_like(q);lse=np.empty(q.shape[:2]);h,kh=q.shape[1],k.shape[1]
    for i in range(len(q)):
        for j in range(h):
            g=(j//(h//kh) + int(wrong_groups))%kh
            a=k[:start+i+1,g,:]@q[i,j]/math.sqrt(q.shape[2]);m=a.max()
            w=np.exp(a-m);z=w.sum();out[i,j]=w@v[:start+i+1,g,:]/z;lse[i,j]=m+np.log(z)
    return out,lse


class IndependentTieredRagged(unittest.TestCase):
    def test_physical_hot_cold_ragged_join_matches_fp64_for_gqa_and_mha(self):
        for h,kh,d in ((6,2,8),(3,3,7)):
            with self.subTest(h=h,kh=kh,d=d):
                r=make(kh=kh,h=h,d=d)
                rows=[r.create_request(48,request_id=i) for i in (41,17,23,59,31)]
                history={}
                lengths={41:17,17:21,23:30,59:16,31:15}
                def tick(order,lens,prefill):
                    for layer in range(r.layer_count):
                        keys=[];values=[];queries=[];expected=[];wrong=[]
                        for st,n in zip(order,lens):
                            id_=st.request_id;old=history.get((id_,layer))
                            start=0 if old is None else len(old[0])
                            k=sample(id_,layer,start,n,kh,d,2);v=sample(id_,layer,start,n,kh,d,3)
                            q=sample(id_,layer,start,n,h,d,1)
                            kk,vv=(k,v) if old is None else (torch.cat((old[0],k)),torch.cat((old[1],v)))
                            history[id_,layer]=(kk,vv)
                            expected.append(ref(q,kk,vv,start));wrong.append(ref(q,kk,vv,start,wrong_groups=True)[0])
                            keys.append(k);values.append(v);queries.append(q)
                        real_append=r.kv_kernel_backend.append_kv
                        with patch.object(r.kv_kernel_backend,"append_kv",wraps=real_append) as writer:
                            r.append(order,layer,torch.cat(keys),torch.cat(values),lens)
                        self.assertEqual(writer.call_count,1)
                        if layer==0:
                            fences=[s.pending_append.layer_fences[0] for s in order]
                            self.assertTrue(all(f is fences[0] for f in fences))
                        visits=[]
                        actual_acquire=r.active_tier.acquire_wave
                        def physically_pin(keys,**kwargs):
                            self.assertEqual(len(keys),1)
                            wave=actual_acquire(keys,**kwargs)
                            rec,=wave.pin_records
                            self.assertEqual(r.page_pool.compute_token_state(rec.pool_token),'acquired')
                            self.assertEqual(r.store.compute_token_state(rec.hot_token),'acquired')
                            visits.append(keys[0])
                            return wave
                        with patch.object(r.active_tier,'acquire_wave',side_effect=physically_pin),patch.object(r._tier_streaming_attention,"execute",
                            side_effect=AssertionError("silent singleton route")),patch.object(r.dispatcher,"dispatch",
                            side_effect=AssertionError("silent dispatcher route"),create=True):
                            result=r.attend(order,layer,torch.cat(queries),lens,
                                phase="prefill" if prefill else "decode",return_logsumexp=True)
                        y=np.concatenate([a[0] for a in expected]);z=np.concatenate([a[1] for a in expected])
                        self.assertGreater(np.max(np.abs(y-np.concatenate(wrong))),0.25)
                        np.testing.assert_allclose(result.output.double().numpy(),y,atol=.002,rtol=.0008)
                        np.testing.assert_allclose(result.logsumexp.double().numpy(),z,atol=3e-6,rtol=3e-6)
                        m=result.provider_metrics
                        self.assertEqual((m['attention_batch_size'],m['request_ids'],m['query_tokens']),
                            (len(order),tuple(s.request_id for s in order),tuple(lens)))
                        expected_visits=[]
                        for state in order:
                            physical=[r._tier_registered_key(handle) for handle in state.block_table.handles]
                            expected_visits.extend(physical+physical)
                        self.assertEqual(visits,expected_visits)
                        self.assertEqual(m['streamed_page_visits'],2*sum(m['page_counts']))
                        self.assertEqual((m['resident_working_set_pages'],m['temporary_attention_pin_peak']), (1,1))
                        self.assertFalse(m['full_kv_workspace']);self.assertFalse(m['full_score_matrix'])
                        f=r.ownership.wait_attention_fence(m['attention_fence_id'])
                        self.assertEqual(f.request_id,tuple(s.request_id for s in order))
                        self.assertIsNone(f.cuda_event)
                        self.assertEqual(set(f.source_handles),{handle for st in order for handle in st.block_table.handles})
                try:
                    for order in (rows[:2],rows[2:]):
                        tick(order,tuple(lengths[st.request_id] for st in order),True)
                    for idx in ((3,0,4,1,2),(2,4,3),(4,1,0,2,3)):
                        tick([rows[i] for i in idx],(1,)*len(idx),False)
                    st=r.profile_stats()
                    self.assertGreater(st['prefetch_count'],0);self.assertGreater(st['eviction_count'],0)
                    self.assertEqual(st['total_pin_count'],0)
                finally:r.close()
                self.assertEqual(r.page_pool.allocated_pages,0)

    def test_owner_entry_substitution_rejected_before_pin_or_fallback(self):
        r=make(layers=1);rows=[r.create_request(16,request_id=i) for i in (41,23,17)]
        k=torch.zeros((3,2,8),dtype=torch.float16);q=torch.ones((3,6,8),dtype=torch.float16)
        try:
            r.append(rows,0,k,k,(1,1,1))
            r.append(rows,0,k,k,(1,1,1))
            real=SelectedPageView.resolve_entries
            def corrupt(view,*a,**kw):
                orig=real(view,*a,**kw);return tuple(reversed(orig))
            with patch.object(SelectedPageView,"resolve_entries",corrupt),patch.object(r.active_tier,"acquire_wave",
                    side_effect=AssertionError("pinned before owner validation")) as pin:
                with self.assertRaisesRegex(ValueError,"owner|duplicate|tail"):r.attend(rows,0,q,(1,1,1),phase="decode")
                self.assertEqual(pin.call_count,0)
            self.assertEqual(set(x.request_id for x in r._tier_ragged_scope.poisoned[0]),{41,23,17})
            with self.assertRaises(KVLifecycleError):r.attend(rows,0,q,(1,1,1),phase="decode")
        finally:r.close()
        self.assertEqual(r.page_pool.allocated_pages,0)

    def test_budget_admission_precedes_any_reservation_and_preserves_legacy_b1(self):
        raw=make(bind=False)
        try:
            with self.assertRaises(KVCapacityError):TieredDenseRaggedPlan("cpu",5,48,64,32,256).bind(raw)
            a=raw.create_request(16);b=raw.create_request(16)
            x=torch.zeros(2,2,8,dtype=torch.float16)
            with self.assertRaises(NotImplementedError):raw.append((a,b),0,x,x,(1,1))
            self.assertEqual(raw.page_pool.allocated_pages,0)
        finally:raw.close()
        r=make(n=3,hot=4)
        try:
            rows=[r.create_request(32,request_id=i) for i in range(4)]
            x=torch.zeros(4,2,8,dtype=torch.float16)
            with self.assertRaises(ValueError):r.append(rows,0,x,x,(1,1,1,1))
            # Three owners touch two pages each; capacity four includes one streamed-page reserve.
            y=torch.zeros(3*17,2,8,dtype=torch.float16)
            with self.assertRaises(KVCapacityError):r.append(rows[:3],0,y,y,(17,17,17))
            self.assertEqual(r.page_pool.allocated_pages,0);self.assertIsNone(r._tier_ragged_scope.poisoned)
        finally:r.close()

    def test_failed_inflight_writer_holds_all_pages_until_cleanup_proof(self):
        r=make(layers=2);scope=r._tier_ragged_scope
        rows=[r.create_request(16,request_id=i) for i in (41,23,17)]
        x=torch.zeros(3,2,8,dtype=torch.float16);writer=r.kv_kernel_backend.append_kv
        def fail_after_write(a):
            writer(a);raise RuntimeError("copy submitted but completion ambiguous")
        with patch.object(scope,"drain_for_cleanup",side_effect=RuntimeError("completion unproved")):
            with patch.object(r.kv_kernel_backend,"append_kv",side_effect=fail_after_write):
                with self.assertRaisesRegex(RuntimeError,"copy submitted but completion ambiguous") as caught:
                    r.append(rows,0,x,x,(1,1,1))
                self.assertIn("completion unproved",str(caught.exception.kv_cleanup_errors[0]))
            self.assertEqual(r.page_pool.allocated_pages,3)
            self.assertEqual(tuple(st.sequence_length for st in rows),(0,0,0))
            with self.assertRaises(KVLifecycleError):r.create_request(16)
            with self.assertRaisesRegex(RuntimeError,"completion unproved"):r.close()
            self.assertEqual(r.page_pool.allocated_pages,3)
        r.close()
        self.assertEqual(r.page_pool.allocated_pages,0)

    def test_group_with_one_reader_pin_does_not_publish_another_owners_writes(self):
        r=make(layers=1);rows=[r.create_request(16,request_id=i) for i in (41,23,17)]
        x=torch.ones(3,2,8,dtype=torch.float16)
        try:
            r.append(rows,0,x,x,(1,1,1))
            page=r._tier_registered_key(rows[1].block_table.handles[0])
            wave=r.active_tier.acquire_wave((page,),request_id='external-reader',layer=0)
            epoch=tuple(r._tier_registered_key(s.block_table.handles[0]) for s in rows)
            try:
                with patch.object(r.kv_kernel_backend,'append_kv',side_effect=AssertionError('partial writer')) as writer:
                    with self.assertRaises((KVCapacityError,KVLifecycleError)):
                        r.append(rows,0,x*3,x*4,(1,1,1))
                    self.assertEqual(writer.call_count,0)
                self.assertEqual(tuple(s.sequence_length for s in rows),(1,1,1))
                self.assertEqual(tuple(r._tier_registered_key(s.block_table.handles[0]) for s in rows),epoch)
                rec,=wave.pin_records
                self.assertEqual(r.store.compute_token_state(rec.hot_token),'acquired')
                self.assertEqual(r.page_pool.compute_token_state(rec.pool_token),'acquired')
            finally:wave.close()
        finally:r.close()
        self.assertEqual(r.page_pool.allocated_pages,0)

    def test_failed_unpublished_append_pins_retried_without_double_release(self):
        for failed_after_unpin in (False,True):
            with self.subTest(after_unpin=failed_after_unpin):
                r=make(layers=2)
                rows=[r.create_request(16,request_id=i) for i in (41,23,17)]
                x=torch.ones(3,2,8,dtype=torch.float16)
                handles=[];actual_unpin=r.page_pool.unpin
                def acquire(layer,states,pending):
                    found=r.ownership.append_target_handles(states,pending,r.page_size)
                    for hh in found:r.page_pool.pin(hh);handles.append(hh)
                    return tuple(found)
                def break_unpin(hh):
                    if failed_after_unpin:actual_unpin(hh)
                    raise RuntimeError("uncertain release")
                with patch.object(r.ownership,"begin_append_kernel",side_effect=acquire),patch.object(
                        r.kv_kernel_backend,"append_kv",side_effect=RuntimeError("original append error")),patch.object(
                            r.page_pool,"unpin",side_effect=break_unpin):
                    with self.assertRaisesRegex(RuntimeError,"original append error") as caught:r.append(rows,0,x,x,(1,1,1))
                    self.assertIn("uncertain release",str(caught.exception.kv_cleanup_errors[0]))
                    self.assertTrue(r._tier_ragged_scope.poisoned)
                    self.assertEqual(len(handles),3)
                    counts=[r.page_pool.descriptor(hh).inflight_compute for hh in handles]
                    self.assertEqual(sum(counts),3-int(failed_after_unpin))
                r.close()
                self.assertEqual(r.page_pool.allocated_pages,0)

    def test_completion_or_registration_failure_after_real_compute_quarantines_and_is_counted(self):
        for site in ('event_record','group_register'):
            with self.subTest(site=site):
                r=make(layers=1)
                owners=[r.create_request(32,request_id=i) for i in (41,17,23)]
                x=torch.ones(6,2,8,dtype=torch.float16);q=torch.ones(6,6,8,dtype=torch.float16)
                r.append(owners,0,x,x,(2,2,2))
                primary=RuntimeError("group completion evidence unavailable")
                prov=r._tier_streaming_attention
                target,method=(r.execution,'_attention_completion_fence') if site=='event_record' else (r.ownership,'_remember_fence')
                original=getattr(target,method)
                def fail(*a,**kw):
                    if site=='event_record' or str(a[0].kind).startswith('attention_tiered'):raise primary
                    return original(*a,**kw)
                try:
                    with patch.object(prov,'execute_ragged_dense',wraps=prov.execute_ragged_dense) as kernel:
                        with patch.object(target,method,side_effect=fail):
                            with self.assertRaisesRegex(RuntimeError,"group completion evidence unavailable"):
                                r.attend(owners,0,q,(2,2,2),phase="prefill")
                        self.assertTrue(r._tier_ragged_scope.poisoned)
                        self.assertIs(r._tier_ragged_scope.poisoned[1],primary)
                        with self.assertRaises(KVLifecycleError):r.create_request(16,request_id=99)
                        with self.assertRaises(KVLifecycleError):r.attend(owners,0,q,(2,2,2),phase="prefill")
                        self.assertEqual(kernel.call_count,1)
                    summary=r.profile_stats()['actual_attention_execution_summary']
                    self.assertEqual((summary['failed_calls'],summary['total_calls']),(1,1))
                finally:r.close()
                self.assertEqual(r.page_pool.allocated_pages,0)

    def test_late_known_failed_completion_refuses_any_new_owner_or_shared_step(self):
        r=make(layers=1)
        owners=[r.create_request(32,request_id=i) for i in (41,17,23)]
        x=torch.ones(6,2,8,dtype=torch.float16);q=torch.ones(6,6,8,dtype=torch.float16)
        r.append(owners,0,x,x,(2,2,2))
        class PendingEvent:
            def query(self):return False
        f=r.ownership._fence("attention_tiered_call",cuda_event=PendingEvent(),
                request_id=tuple(s.request_id for s in owners),
                source_handles=tuple(st.block_table.handles[0] for st in owners))
        try:
            with patch.object(r.execution,'_attention_completion_fence',return_value=f):
                result=r.attend(owners,0,q,(2,2,2),phase="prefill")
            self.assertEqual(result.provider_metrics['attention_fence_id'],f.operation_id)
            lost=RuntimeError("asynchronous failure after group caller returned")
            f.mark_failed(lost)
            r.confirm_attention_execution(f.operation_id)
            with self.assertRaises((RuntimeError,KVLifecycleError)):r.create_request(16,request_id=99)
            with patch.object(r.kv_kernel_backend,'append_kv',side_effect=AssertionError("must not write")) as write:
                with self.assertRaises((RuntimeError,KVLifecycleError)):r.append(owners,0,x[:3],x[:3],(1,1,1))
                self.assertEqual(write.call_count,0)
            with patch.object(r._tier_streaming_attention,'execute_ragged_dense',side_effect=AssertionError("must not compute")) as kernel:
                with self.assertRaises((RuntimeError,KVLifecycleError)):r.attend(owners,0,q,(2,2,2),phase="prefill")
                self.assertEqual(kernel.call_count,0)
            self.assertIsNotNone(r._tier_ragged_scope.poisoned)
        finally:
            # This is only a synthetic submitted receipt on CPU: completed-proof
            # must not be fabricated or ignored just to tear a test runtime down.
            try:r.close()
            except (RuntimeError,KVLifecycleError):
                self.assertTrue(r.page_pool.allocated_pages or not r._closed)
