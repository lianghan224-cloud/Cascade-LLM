"""CPU research simulation only, never a GPU/HF certificate."""
import unittest
from dataclasses import replace
from unittest.mock import patch
import torch
from layer_streaming.backend_plan import resolve_backend_plan
from layer_streaming.batch_scheduler import ContinuousBatchScheduler
from layer_streaming.chat import SamplingConfig
from layer_streaming.qwen4_streaming_binding import Qwen4ResearchSim
from layer_streaming.qualification import require_hybrid_service
from tests.test_qwen4_streaming_binding import fixture,plan

ROUTE="qwen4_hybrid_qsa_paged"


def scoped(c,p,*,device="sim",offline=False):
    return resolve_backend_plan(c,"qwen4_private_group",device=device,width=p.max_batch_requests,
              prefill=ROUTE,decode=ROUTE,plan_only=offline).require().with_hybrid_budget(p)


def group(c,w,*,width=3,live=4,sink=None):
    budget=plan(c,max_batch_requests=width,max_live_requests=live,max_batch_tokens=6)
    bp=scoped(c,budget)
    b=bp.factory()(c,w,budget,backend_plan=bp,device="sim",logits_sink=sink)
    sched=ContinuousBatchScheduler(None,b,b,max_active=live,max_batch_size=width,prefill_chunk_tokens=4,
                                  max_context_tokens=32,hybrid_binding=b,hybrid_mode="research")
    return b,sched


class Qwen4GroupService(unittest.TestCase):
    def test_separate_budget_and_entry_fail_closed(self):
        c,w=fixture()
        one=plan(c)
        p=plan(c,max_batch_requests=3,max_live_requests=4,max_batch_tokens=6)
        self.assertEqual(p.model_bytes,one.model_bytes)
        self.assertEqual(p.physical_kv_bytes,4*one.physical_kv_bytes)
        self.assertEqual(p.page_count,4*one.page_count)
        self.assertEqual(dict(p.state_capacity),{k:n*4 for k,n in one.state_capacity})
        self.assertGreater(p.workspace_min,one.workspace_min)
        for opts in (dict(max_live_requests=2,max_batch_requests=3),dict(max_batch_requests=True),
                     dict(max_batch_requests=4,max_batch_tokens=3),dict(max_batch_requests=4,workspace_bytes=100)):
            with self.subTest(opts=opts),self.assertRaises(ValueError): plan(c,**opts)
        bp=scoped(c,p)
        with self.assertRaises(ValueError):
            resolve_backend_plan(c,"qwen4_private_b1",width=3,device="sim",prefill=ROUTE,decode=ROUTE).require()
        with patch("layer_streaming.qwen4_transfer.make_transport",side_effect=AssertionError("allocated")):
            for candidate,allocation in ((scoped(c,p,offline=True),p),(bp,replace(p,physical_kv_bytes=1)),
                                         (replace(bp,device="cuda:0"),p)):
                with self.assertRaises(ValueError):
                    bp.factory()(c,w,allocation,backend_plan=candidate,device="sim")
            with self.assertRaises(ValueError): Qwen4ResearchSim(c,w,p,device="sim")
        b,s=group(c,w)
        with self.assertRaises(ValueError): require_hybrid_service(b,b,b,mode="production")
        with self.assertRaisesRegex(ValueError,"full prompt"): s.submit(1,[1,2,3,4,5],SamplingConfig(max_new_tokens=2))
        with self.assertRaises(ValueError): b.run_hybrid_work_item([],[],[])
        s.close()

    def test_group_decode_mixed_lengths_join_cancel_against_independent_b1(self):
        c,w=fixture()
        rows={1:[1,3],2:[2,5,8],3:[4],4:[6,5,3,2],5:[11]}
        frozen={}
        lengths={1:7,2:6,3:5,4:3,5:2}
        for rid,prompt in rows.items():
            got=[]
            b=Qwen4ResearchSim(c,w,plan(c),device="sim",logits_sink=lambda _,pos,v:got.append((pos,v.clone())))
            s=ContinuousBatchScheduler(None,b,b,max_active=1,max_batch_size=1,prefill_chunk_tokens=4,
                                       hybrid_binding=b,hybrid_mode="research")
            r=s.submit(rid,prompt,SamplingConfig(top_k=1,max_new_tokens=lengths[rid],temperature=0))
            while r.status!="finished": s.step()
            frozen[rid]=dict(got),tuple(r.generated)
            s.close()
        obs={rid:[] for rid in rows}
        b,s=group(c,w,sink=lambda rid,pos,v:obs[rid].append((pos,v.clone())))
        def submit(rid): return s.submit(rid,rows[rid],SamplingConfig(top_k=1,max_new_tokens=lengths[rid],temperature=0))
        requests={rid:submit(rid) for rid in (1,2,3)}
        seen=[]
        for _ in range(8):
            s.step();seen.append(b.last_group)
            if b.last_group.width==3: break
        self.assertTrue(any(m.phase=="decode" and m.width==3 and len(set(m.starts))>1 for m in seen))
        s.cancel(1)
        requests[4]=submit(4);requests[5]=submit(5)
        while any(r.status not in ("cancelled","finished") for r in requests.values()):
            s.step();seen.append(b.last_group)
        self.assertTrue(any(4 in m.request_ids and m.width>1 for m in seen))
        self.assertTrue(any(m.phase=="decode" and max(m.starts)>=4 for m in seen))
        for rid,r in requests.items():
            expected,generated=frozen[rid]
            self.assertEqual(tuple(r.generated),generated[:len(r.generated)])
            for pos,actual in obs[rid]:
                torch.testing.assert_close(actual,expected[pos],rtol=.05,atol=.05)
                self.assertTrue(torch.equal(actual.topk(10).indices,expected[pos].topk(10).indices))
        self.assertEqual(b.coordinator.snapshot()["owners"],0)
        self.assertEqual(b.pool.snapshot()["allocated_pages"],0)
        s.close()

    def test_failure_does_not_publish_any_owner_or_repeat_compute(self):
        c,w=fixture(); b,s=group(c,w,width=2,live=2)
        for rid in (1,2):
            s.submit(rid,[rid],SamplingConfig(top_k=1,max_new_tokens=4,temperature=0))
        s.step();s.step()
        original=b._executor.step_batch
        calls=[]
        class Broken:
            def wait(self): raise RuntimeError("shared completion unproven")
        def broken(*args,**kwargs):
            calls.append(tuple(kwargs["request_ids"]))
            logits,payload,_=original(*args,**kwargs)
            return logits,payload,Broken()
        with patch.object(b._executor,"step_batch",side_effect=broken):
            with self.assertRaisesRegex(RuntimeError,"shared completion unproven"): s.step()
        self.assertEqual(len(calls),1)
        self.assertEqual(set(calls[0]),{1,2})
        self.assertEqual(b.completed_groups,2)
        self.assertEqual(b.coordinator.snapshot()["owners"],2)
        self.assertTrue(b.coordinator.snapshot()["quarantined"])
        self.assertTrue(b.pool.snapshot()["quarantined"])
        with self.assertRaises(RuntimeError): b.close()

    def test_singleton_group_capacity_and_live_token_checks(self):
        c,w=fixture()
        p=plan(c,max_batch_requests=1)
        self.assertTrue(p.group_execution)
        bp=scoped(c,p)
        b=bp.factory()(c,w,p,device="sim",backend_plan=bp)
        s=ContinuousBatchScheduler(None,b,b,max_active=1,max_batch_size=1,prefill_chunk_tokens=4,
                                   hybrid_binding=b,hybrid_mode="research")
        r=s.submit(1,[2,5],SamplingConfig(top_k=1,max_new_tokens=2,temperature=0))
        original=b.run_group_work_item
        def attempt(meta,chosen,tokens,positions):
            for invalid in (replace(meta,request_ids=(2,)),replace(meta,starts=(7,)),
                            replace(meta,generations=((0,None),)),replace(meta,phase="decode")):
                with self.assertRaises(ValueError): original(invalid,chosen,tokens,positions)
            with self.assertRaises(ValueError): original(meta,chosen,[(6,7)],positions)
            self.assertFalse(b.coordinator.snapshot()["quarantined"])
            self.assertEqual(b.pool.snapshot()["pending"],0)
            return original(meta,chosen,tokens,positions)
        with patch.object(b,"run_group_work_item",side_effect=attempt): s.step()
        self.assertEqual(b.completed_groups,1)
        s.step();self.assertEqual(r.status,"finished")
        s.close()

    def test_post_commit_sink_failure_invalidates_evidence_not_request(self):
        c,w=fixture(); observed=[]; n=[]
        def sink(rid,start,logits):
            self.assertEqual(b.coordinator.position(s.requests[rid].state.lease),start+logits.shape[1])
            if b.last_group.phase=="decode":
                n.append(rid)
                if len(n)==2: raise OSError("diagnostic disk full")
            observed.append((rid,start))
        b,s=group(c,w,width=2,live=2,sink=sink)
        for rid in (1,2):
            s.submit(rid,[rid],SamplingConfig(top_k=1,max_new_tokens=3,temperature=0))
        s.step();s.step();s.step()
        self.assertEqual(len(n),2)
        self.assertTrue(all(len(r.generated)==2 for r in s.requests.values()))
        self.assertFalse(b.coordinator.snapshot()["quarantined"])
        with self.assertRaisesRegex(RuntimeError,"diagnostic disk full"): b.require_diagnostics()
        s.step()
        self.assertEqual(b.completed_groups,4)
        self.assertTrue(all(r.status=="finished" for r in s.requests.values()))
        self.assertEqual(len(n),2)
        s.close()

    def test_post_commit_ledger_exception_never_replays_model_tick(self):
        from layer_streaming.qwen4_transfer_ledger import TransferLedger
        c,w=fixture();b,s=group(c,w,width=2,live=2)
        for rid in (1,2): s.submit(rid,[rid],SamplingConfig(top_k=1,max_new_tokens=3,temperature=0))
        s.step();s.step()
        ledger=TransferLedger("sim")
        b._transport.ledger=ledger
        with patch.object(ledger,"finish",side_effect=OSError("disk after commit")) as fail:
            s.step()
        fail.assert_called_once_with(True)
        self.assertEqual(b.completed_groups,3)
        self.assertEqual([r.state.sequence_length for r in s.requests.values()],[2,2])
        self.assertTrue(all(len(r.generated)==2 for r in s.requests.values()))
        with self.assertRaisesRegex(RuntimeError,"disk after commit"): b.require_diagnostics()
        s.step();s.close()

    def test_wrong_returned_state_is_never_published(self):
        c,w=fixture();b,s=group(c,w,width=2,live=2)
        for rid in (1,2): s.submit(rid,[rid],SamplingConfig(top_k=1,max_new_tokens=3,temperature=0))
        s.step();s.step()
        original=b._executor.step_batch
        def wrong(*args,**kw):
            logits,state,proof=original(*args,**kw)
            return logits,(state[0],{}),proof
        with patch.object(b._executor,"step_batch",side_effect=wrong):
            with self.assertRaises((KeyError,ValueError)): s.step()
        self.assertEqual(b.completed_groups,2)
        self.assertTrue(b.coordinator.snapshot()["quarantined"])
        self.assertTrue(b.pool.snapshot()["quarantined"])

    def test_wrong_floating_logits_dtype_is_not_a_valid_group_result(self):
        c,w=fixture();b,s=group(c,w,width=2,live=2)
        for rid in (1,2): s.submit(rid,[rid],SamplingConfig(top_k=1,max_new_tokens=3,temperature=0))
        s.step();s.step()
        original=b._executor.step_batch
        def wrong(*args,**kw):
            logits,state,proof=original(*args,**kw)
            return (logits[0],logits[1].float()),state,proof
        with patch.object(b._executor,"step_batch",side_effect=wrong):
            with self.assertRaisesRegex(ValueError,"group logits"): s.step()
        self.assertEqual(b.completed_groups,2)
        self.assertTrue(b.coordinator.snapshot()["quarantined"])
        self.assertTrue(b.pool.snapshot()["quarantined"])
