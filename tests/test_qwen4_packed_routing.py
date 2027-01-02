"""Private B1 tiny CPU simulator only. This does not initialize CUDA."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch

from layer_streaming.batch_scheduler import ContinuousBatchScheduler
from layer_streaming.chat import SamplingConfig
from layer_streaming.qwen4_streaming_binding import Qwen4ResearchSim
from layer_streaming.qwen4_transfer import make_transport
from layer_streaming.qwen4_transfer_ledger import TransferLedger
from tests.test_qwen4_streaming_binding import fixture, plan


class PackedRoutingTests(unittest.TestCase):
    def test_allocations_budget_and_zero_compat(self):
        c,_=fixture()
        old=plan(c)
        self.assertEqual(old.as_dict(),plan(c,pack_dispatch_indices=False).as_dict())
        self.assertNotIn('dispatch_buffer_bytes',old.transfer.as_dict())
        self.assertIsNone(make_transport(old.transfer,device='sim')._dispatch)
        new=plan(c,pack_dispatch_indices=True)
        n=16*4*2
        self.assertEqual(new.transfer.dispatch_buffer_bytes,n)
        self.assertEqual(new.transfer.pinned_bytes-old.transfer.pinned_bytes,n)
        self.assertEqual(new.host_required-old.host_required,n+new.transfer.dispatch_host_scratch_estimate)
        self.assertEqual(new.device_required-old.device_required,n)
        for key,limit in [('pinned_budget',new.transfer.pinned_bytes),('device_budget',new.device_required),
                          ('host_budget',new.host_required)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                plan(c,pack_dispatch_indices=True,**{key:limit-1})
        for bad in [0,1,None,"yes"]:
            with self.assertRaises(ValueError):plan(c,pack_dispatch_indices=bad)

    def test_no_reuse_in_scope_or_after_unknown_copy(self):
        c,_=fixture();tr=make_transport(plan(c,pack_dispatch_indices=True).transfer,device='sim')
        raw=torch.tensor([[1,0],[0,1]])
        def context():return tr.packed_routing(raw,num_experts=4,top_k=2)
        h,d=tr._dispatch
        self.assertNotEqual(h.data_ptr(),d.data_ptr())
        with context() as p:
            self.assertEqual(p.payload.data_ptr(),d.data_ptr())
            for i,e in enumerate(p.expert_ids):
                for a,b in zip(p.group(i),torch.where(raw.T==e)):self.assertTrue(torch.equal(a,b))
            with self.assertRaises(RuntimeError),context(): pass
            with self.assertRaises(RuntimeError):tr.close()
        tr.ledger=TransferLedger('sim');tr.ledger.begin(9,'prefill',0,2)
        forward=tr.ledger.copy
        def bad(rec,call,**kwargs):
            if rec['group']=='dispatch_indices_packed':
                def fail():call();raise RuntimeError('completion unknown')
                return forward(rec,fail,**kwargs)
            return forward(rec,call,**kwargs)
        with patch.object(tr.ledger,'copy',side_effect=bad):
            with self.assertRaisesRegex(RuntimeError,'completion unknown'),context(): pass
        tr.ledger.finish(False)
        entry=next(row for row in tr.ledger.summary()['groups'] if row['group']=='dispatch_indices_packed')
        self.assertEqual((entry['unknown_bytes'],entry['completed_bytes']),(64,0))
        self.assertTrue(tr.quarantined)
        self.assertIs(tr._dispatch[0],h);self.assertIs(tr._dispatch[1],d)
        with self.assertRaises(RuntimeError),context(): pass

    def test_reference_greedy_trace_routes_and_transfers(self):
        c,w=fixture()
        def run(flag):
            stages=[];logits=[]
            b=Qwen4ResearchSim(c,w,plan(c,pack_dispatch_indices=flag,expert_cache_entries=1),device='sim',
                trace=lambda name,val:stages.append((name,val.clone())),
                logits_sink=lambda rid,pos,val:logits.append((pos,val.clone())))
            tr=b._transport
            with tempfile.TemporaryDirectory() as tmp:
                ledger=tr.ledger=TransferLedger('sim',output=tmp,detail=True)
                sched=ContinuousBatchScheduler(None,b,b,max_active=1,max_batch_size=1,
                    prefill_chunk_tokens=4,hybrid_binding=b,hybrid_mode='research')
                req=sched.submit(11,[2,5,0,3,7],SamplingConfig(top_k=1,max_new_tokens=3,temperature=0))
                while req.status!='finished':sched.step()
                gen=list(req.generated);sched.retire(11);sched.close()
                ledger.require_valid()
                rows=[json.loads(row) for row in (Path(tmp)/'transfers.jsonl').read_text().splitlines()]
            self.assertEqual(b.coordinator.snapshot()['owners'],0)
            self.assertEqual(b.pool.snapshot()['allocated_pages'],0)
            self.assertIsNone(tr._dispatch)
            return gen,stages,logits,rows,tr.counters
        a,b=run(False),run(True)
        self.assertEqual(a[0],b[0]);self.assertEqual(len(a[0]),3)
        for old,new in [(a[1],b[1]),(a[2],b[2])]:
            self.assertEqual(len(old),len(new));self.assertGreater(len(new),0)
            for (name,v),(name2,w) in zip(old,new):
                self.assertEqual(name,name2);self.assertTrue(torch.equal(v,w),name)
        def groups(run,group):return [r for r in run[3] if r['group']==group]
        old=groups(a,'dispatch_indices');new=groups(b,'dispatch_indices_packed')
        left=[r['ordered_unique_expert_ids'] for r in a[3] if r['kind']=='route_group']
        right=[r['ordered_unique_expert_ids'] for r in b[3] if r['kind']=='route_group']
        self.assertEqual(left,right);self.assertEqual(len(new),8)
        self.assertEqual(len(old),2*sum(map(len,left)))
        self.assertTrue(all(r['domain']=='cpu_simulated' and r['completed'] for r in new))
        self.assertTrue(all(r['domain']=='cpu_alias' and not r['submitted'] for r in old))
        self.assertEqual(sum(r['cpu_alias_bytes'] for r in old),sum(r['completed_bytes'] for r in new))
        self.assertEqual(sum(r['completed_bytes'] for r in new),448)
        self.assertEqual(a[4]['dispatch_index_h2d_bytes'],b[4]['dispatch_index_h2d_bytes'])
        self.assertEqual([(r['step'],r['layer'],r['bytes']) for r in groups(a,'router_ids')],
                         [(r['step'],r['layer'],r['bytes']) for r in groups(b,'router_ids')])
        self.assertFalse(groups(b,'dispatch_indices'));self.assertFalse(groups(a,'dispatch_indices_packed'))
        self.assertEqual([(r['step'],r['layer']) for r in new],[(s,l) for s in range(4) for l in range(2)])


    def test_submitted_copy_error_quarantines_binding_and_retains_owners(self):
        from types import SimpleNamespace
        c,w=fixture();b=Qwen4ResearchSim(c,w,plan(c,pack_dispatch_indices=True),device='sim')
        tr=b._transport
        tr.ledger=TransferLedger('sim')
        req=b.create_request(8,42);item=SimpleNamespace(request_id=42,state=req)
        h,d=tr._dispatch;forward=tr.ledger.copy
        def raise_after_copy(rec,call,**kwargs):
            if rec['group']=='dispatch_indices_packed':
                def fail():call();raise RuntimeError('unknown completion')
                return forward(rec,fail,**kwargs)
            return forward(rec,call,**kwargs)
        with patch.object(tr.ledger,'copy',side_effect=raise_after_copy):
            with self.assertRaisesRegex(RuntimeError,'unknown completion'):
                b.run_hybrid_work_item([item],[[2,5]],[[0,1]])
        with self.assertRaisesRegex(RuntimeError,"quarantined"): _=req.sequence_length
        self.assertEqual(b.coordinator.snapshot()['owners'],1)
        self.assertTrue(b.coordinator.snapshot()['quarantined']);self.assertTrue(b.pool.snapshot()['quarantined'])
        self.assertIs(tr._dispatch[0],h);self.assertIs(tr._dispatch[1],d)
        with self.assertRaises(RuntimeError):b.release(req)
        with self.assertRaises(RuntimeError):b.close()
        with self.assertRaises(RuntimeError):b.create_request(8,43)

    def test_cancel_proved_group_before_next_request(self):
        c,w=fixture();b=Qwen4ResearchSim(c,w,plan(c,pack_dispatch_indices=True),device='sim')
        tr=b._transport;h,d=tr._dispatch
        sched=ContinuousBatchScheduler(None,b,b,max_active=1,max_batch_size=1,
            prefill_chunk_tokens=4,hybrid_binding=b,hybrid_mode='research')
        opts=SamplingConfig(top_k=1,max_new_tokens=3,temperature=0)
        sched.submit(1,[2,5,0,3,7],opts);sched.step();sched.cancel(1)
        self.assertEqual(b.coordinator.snapshot()['owners'],0)
        self.assertEqual(b.pool.snapshot()['allocated_pages'],0)
        self.assertIs(tr._dispatch[0],h);self.assertIs(tr._dispatch[1],d)
        req=sched.submit(2,[7,3],opts)
        while req.status!='finished':sched.step()
        self.assertEqual(len(req.generated),3)
        sched.retire(2);sched.close()
        self.assertIsNone(tr._dispatch)

    def test_four_arms_match_and_budgets_and_ledgers_are_independent(self):
        c,w=fixture()
        def run(packed,heads):
            p=plan(c,head_rows=7,resident_head_tiles=heads,pack_dispatch_indices=packed)
            stages=[];records=[]
            b=Qwen4ResearchSim(c,w,p,device='sim',
                trace=lambda k,v:stages.append((k,v.clone())),
                logits_sink=lambda req,pos,v:records.append((pos,v.clone())))
            tr=b._transport
            tr.ledger=TransferLedger('sim')
            sched=ContinuousBatchScheduler(None,b,b,max_active=1,max_batch_size=1,
                prefill_chunk_tokens=4,hybrid_binding=b,hybrid_mode='research')
            r=sched.submit(7,[2,5,0,3,7],SamplingConfig(top_k=1,max_new_tokens=3,temperature=0))
            while r.status!='finished':sched.step()
            tokens=list(r.generated);sched.retire(7);sched.close();tr.ledger.require_valid()
            groups={row['group']:row for row in tr.ledger.summary()['groups']}
            group='dispatch_indices_packed' if packed else 'dispatch_indices'
            self.assertEqual(groups[group]['planned_bytes'],448)
            self.assertEqual(groups[group]['completed_copies'],8 if packed else 0)
            self.assertEqual(groups[group]['cpu_alias_bytes'],0 if packed else 448)
            self.assertEqual(tr.counters['resident_head_init_submitted_bytes'],heads*7*8*2)
            self.assertEqual(b.coordinator.snapshot()['owners'],0)
            return tokens,stages,records,p,groups
        base=run(False,0);hk=run(False,2);ip=run(True,0);both=run(True,2)
        for r in (hk,ip,both):
            self.assertEqual(r[0],base[0]);self.assertEqual(len(r[0]),3)
            for first,second in [(r[1],base[1]),(r[2],base[2])]:
                self.assertEqual(len(first),len(second))
                for (k,v),(k2,v2) in zip(first,second):
                    self.assertEqual(k,k2);self.assertTrue(torch.equal(v,v2),k)
        self.assertEqual(both[3].device_required-base[3].device_required,
                         hk[3].transfer.resident_head_bytes+ip[3].transfer.dispatch_buffer_bytes)
        self.assertEqual(both[3].host_required,ip[3].host_required)
        self.assertEqual(both[3].transfer.pinned_bytes,ip[3].transfer.pinned_bytes)
        self.assertEqual(both[4]['lm_head'],hk[4]['lm_head'])
        self.assertEqual(base[4]['lm_head'],ip[4]['lm_head'])

    def test_simulation_host_charges_emulated_device_slabs_without_double_count(self):
        c,w=fixture()
        for packed,heads in [(True,0),(False,2),(True,2)]:
            kw=dict(head_rows=7,pack_dispatch_indices=packed,resident_head_tiles=heads)
            p=plan(c,**kw)
            needed=p.host_required+(16*4*2 if packed else 0)+heads*7*8*2
            self.assertEqual(p.simulation_host_required,needed)
            self.assertEqual(p.as_dict()['simulation_host_required_bytes'],needed)
            self.assertEqual(p.check_host_capacity(simulate=False,available=p.host_required),p.host_required)
            self.assertEqual(p.check_host_capacity(simulate=True,available=needed),needed)
            with self.assertRaisesRegex(ValueError,'simulation resident host budget'):
                p.check_host_capacity(simulate=True,available=needed-1)
            below=plan(c,host_budget=needed-1,**kw)
            with patch('layer_streaming.qwen4_transfer.make_transport',side_effect=AssertionError('allocated')):
                with self.assertRaisesRegex(ValueError,'simulation resident host budget'):
                    Qwen4ResearchSim(c,w,below,device='sim')
            exact=Qwen4ResearchSim(c,w,plan(c,host_budget=needed,**kw),device='sim')
            exact.close()
        base=plan(c)
        self.assertEqual(base.simulation_host_required,base.host_required)
        self.assertNotIn('simulation_host_required_bytes',base.as_dict())

    def test_simulate_cli_rejects_short_before_opening_weights(self):
        from tools.qwen4_streaming_research import main
        c,_=fixture()
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)
            (directory/'config.json').write_text(json.dumps(c))
            for packed,heads in [(True,0),(False,2),(True,2)]:
                kw=dict(head_rows=7,pack_dispatch_indices=packed,resident_head_tiles=heads)
                large=plan(c,**kw)
                p=plan(c,host_budget=large.simulation_host_required-1,**kw)
                args=['--simulate','--checkpoint',tmp,'--output',str(directory/f'{packed}-{heads}'),
                      '--input-ids','2,5','--context','32','--prefill-chunk','4','--head-rows','7',
                      '--resident-head-tiles',str(heads)]
                if packed: args.append('--pack-dispatch-indices')
                with patch('tools.qwen4_artifact_identity.checkpoint_identity',return_value={}), \
                     patch('layer_streaming.qwen4_text_weights.preflight_qwen4_text_checkpoint',return_value={}), \
                     patch('layer_streaming.qwen4_streaming_binding.plan_streaming',return_value=p), \
                     patch('layer_streaming.qwen4_text_weights.Qwen4TextTensorStore',side_effect=AssertionError('opened')):
                    with self.assertRaisesRegex(ValueError,'simulation resident host budget'):
                        main(args)
