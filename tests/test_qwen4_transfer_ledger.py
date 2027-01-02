"""Guarded CPU acceptance of software payload, not CUDA/PCIe qualification."""
import csv
import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch

from layer_streaming.batch_scheduler import ContinuousBatchScheduler
from layer_streaming.chat import SamplingConfig
from layer_streaming.qwen4_streaming_binding import Qwen4ResearchSim
from layer_streaming.qwen4_transfer import IndexedWeights, make_transport
from layer_streaming.qwen4_transfer_ledger import TransferLedger
from tests.test_qwen4_streaming_binding import fixture, plan


def nbytes(t):
    return t.numel()*t.element_size()


class TransferLedgerTests(unittest.TestCase):
    def check_model(self,slots,prefetch,cache):
        cfg,w=fixture()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            p=plan(cfg,slots=slots,prefetch=prefetch,expert_cache_entries=cache,head_rows=7)
            routes=[]
            def trace(name,t):
                if name.endswith('.router_ids'): routes.append(t.tolist())
            b=Qwen4ResearchSim(cfg,w,p,device='sim',trace=trace)
            self.assertIsNone(b._transport.ledger)
            lg=b._transport.ledger=TransferLedger('sim',output=path,detail=True,run_id='cpu-fixture')
            sched=ContinuousBatchScheduler(None,b,b,max_active=1,max_batch_size=1,
                prefill_chunk_tokens=4,hybrid_binding=b,hybrid_mode='research')
            req=sched.submit(11,[2,5,0,3,7],SamplingConfig(top_k=1,max_new_tokens=3,temperature=0))
            while req.status!='finished': sched.step()
            sched.retire(11); sched.close()
            self.assertEqual(b.pool.snapshot()['allocated_pages'],0)
            data=[json.loads(line) for line in (path/'transfers.jsonl').read_text().splitlines()]
            with (path/'bytes_by_step.csv').open() as f: summary=list(csv.DictReader(f))
        self.assertEqual(lg.steps,4)
        self.assertEqual(lg.failed_steps,0)
        self.assertIsNone(lg.summary()['physical_pcie_bytes'])
        self.assertTrue(all(r['request_id']==11 and r['run_id']=='cpu-fixture' and r['status']=='succeeded' for r in data))
        copies=[r for r in data if r['kind']=='copy']
        self.assertEqual(len({r['ticket'] for r in copies}),len(copies))
        slots_used=[(r['slot'],r['slot_generation']) for r in copies if r['slot'] is not None]
        self.assertEqual(len(slots_used),len(set(slots_used)))
        self.assertEqual(sum(int(r['completed_bytes']) for r in summary),sum(r['completed_bytes'] for r in copies))
        self.assertEqual(sum(int(r['unknown_bytes']) for r in summary),0)
        self.assertEqual(sum(int(r['unused_prefetch_bytes']) for r in summary),0)
        self.assertFalse(any(r['domain']=='software_device' for r in copies))
        self.assertEqual(sum(r['completed_bytes'] for r in copies if r['direction']=='H2D'),
                         b._transport.counters['simulated_copy_bytes'])
        self.assertEqual(sum(r['submitted_bytes'] for r in copies if r['direction']=='H2D' and r['domain']=='software_device'),0)
        pre='model.language_model.'
        for step,(length,phase) in enumerate([(4,'prefill'),(1,'prefill'),(1,'decode'),(1,'decode')]):
            rows=[r for r in data if r['step']==step]
            self.assertEqual({r['phase'] for r in rows},{phase})
            self.assertEqual({r['tokens'] for r in rows},{length})
            def amount(group,layer=None,field='completed_bytes'):
                return sum(r[field] for r in rows if r['group']==group and (layer is None or r['layer']==layer))
            self.assertEqual(amount('embedding_rows'),nbytes(w[pre+'embed_tokens.weight'][0])*length)
            self.assertEqual(amount('ple_rows'),cfg['text_config']['ple_embed_dim']*2*length)
            self.assertEqual(amount('lm_head'),nbytes(w['lm_head.weight']))
            self.assertEqual([r['bytes'] for r in rows if r['group']=='lm_head'],
                             [nbytes(w['lm_head.weight'][i:i+7]) for i in range(0,len(w['lm_head.weight']),7)])
            self.assertEqual(amount('final_mixer'),sum(nbytes(t) for k,t in w.items() if k.startswith(pre+'hyper_connection_mixer.')))
            for layer in range(2):
                base=pre+f'layers.{layer}.'
                common=sum(nbytes(t) for k,t in w.items() if k.startswith(base) and
                           '.mlp.experts.' not in k and '.ple_embedding.' not in k)
                self.assertEqual(amount('common',layer),common) # includes shared expert once
                rg,=[r for r in rows if r['kind']=='route_group' and r['layer']==layer]
                exact_ids=routes[step*2+layer]
                union=sorted({i for top in exact_ids for i in top})
                physical=sum(nbytes(t[0]) for k,t in w.items() if k.startswith(base+'mlp.experts.'))
                self.assertEqual(rg['ordered_unique_expert_ids'],union)
                self.assertEqual(rg['logical_expert_bytes'],sum(len(top) for top in exact_ids)*physical)
                self.assertEqual(rg['unique_expert_bytes'],len(union)*physical)
                self.assertEqual(rg['hit_bytes']+rg['miss_bytes'],rg['unique_expert_bytes'])
                self.assertEqual(amount('routed_expert',layer),rg['miss_bytes'])
                self.assertEqual(amount('expert_cache_fill',layer),rg['miss_bytes'] if cache else 0)
                self.assertEqual(amount('router_ids',layer,field='cpu_alias_bytes'),sum(len(top)*8 for top in exact_ids))
                self.assertEqual(amount('dispatch_indices',layer,field='cpu_alias_bytes'),2*sum(len(top)*8 for top in exact_ids))
        return [r for r in data if r['kind']=='route_group']

    def test_one_slot_shape_slice_and_tail(self):
        rs=self.check_model(1,False,0)
        self.assertTrue(any(r['logical_expert_bytes']>r['unique_expert_bytes'] for r in rs))
        self.assertEqual(sum(r['hit_bytes'] for r in rs),0)

    def test_two_slots_prefetch_eviction(self):
        rs=self.check_model(2,True,1)
        self.assertGreater(sum(r['expert_reloads'] for r in rs),0)

    def test_two_slots_warm_cache(self):
        rs=self.check_model(2,True,8)
        self.assertGreater(sum(r['hit_bytes'] for r in rs),0)

    def test_duplicate_precheck_no_accounting(self):
        cfg,w=fixture(); tr=make_transport(plan(cfg).transfer,device='sim')
        tr.ledger=TransferLedger('sim'); tr.ledger.begin(1,'prefill',0,2)
        with self.assertRaisesRegex(ValueError,'deduplicated'): list(tr.expert_groups(IndexedWeights(w,cfg),0,[1,1]))
        self.assertEqual(tr.by_layer,{})
        self.assertFalse(tr.counters or tr.ledger.routes or tr.ledger.ops)
        tr.ledger.finish(False);tr.close()

    def test_cancel_prefetch_not_demand_and_close_retry(self):
        cfg,w=fixture(); tr=make_transport(plan(cfg,slots=2,prefetch=True).transfer,device='sim')
        lg=tr.ledger=TransferLedger('sim');lg.begin(3,'decode',2,1)
        items=tr.expert_groups(IndexedWeights(w,cfg),0,[0,1])
        next(items)
        with self.assertRaisesRegex(RuntimeError,'active'): tr.close()
        items.close() # generator abandoned after next expert was already prefetched
        self.assertTrue(tr.quarantined)
        with self.assertRaises(RuntimeError): tr.submit([('q',torch.zeros(1))],'reused')
        lg.finish(False)
        groups=lg.summary()['groups']; ex=next(v for v in groups if v['group']=='routed_expert')
        self.assertEqual(ex['completed_bytes'],tr.plan.expert_bytes*2)
        self.assertEqual(ex['unused_prefetch_bytes'],tr.plan.expert_bytes)
        with patch.object(tr,'synchronize',side_effect=RuntimeError('no proof')):
            with self.assertRaisesRegex(RuntimeError,'no proof'): tr.close()
        self.assertFalse(tr.closed); self.assertEqual(len(tr._slots),2)
        tr.close();tr.close()

    def test_failed_copy_quarantines_and_stale_ticket_does_not_consume(self):
        cfg,_=fixture();tr=make_transport(plan(cfg,slots=1,prefetch=False).transfer,device='sim')
        lg=tr.ledger=TransferLedger('sim');lg.begin(7,'prefill',0,1)
        first=tr.submit([('x',torch.ones(1))],'fixture')
        with tr.consume(first): pass
        second=tr.submit([('x',torch.ones(1))],'fixture',prefetch=True)
        with self.assertRaisesRegex(RuntimeError,'stale'):
            with tr.consume(first): pass
        self.assertFalse(second.record['consumed'])
        with tr.consume(second): pass
        # Fault the actual copy call, not the allocation identity. Replacing the
        # whole slot is now rejected before any data-copy attempt is recorded.
        dest=tr._slots[0].dev.data_ptr()
        original=torch.Tensor.copy_
        def failing_copy(target, *args, **kwargs):
            if target.data_ptr()==dest: raise RuntimeError('copy failed')
            return original(target,*args,**kwargs)
        with patch.object(torch.Tensor,"copy_",failing_copy):
            with self.assertRaisesRegex(RuntimeError,'copy failed'):
                tr.submit([('x',torch.ones(1))],'fixture')
        self.assertTrue(tr.quarantined)
        lg.finish(False)
        receipt=lg.summary()['groups'][0]
        self.assertEqual((receipt['planned_bytes'],receipt['submitted_bytes'],receipt['completed_bytes'],receipt['unknown_bytes']),(12,8,8,4))
        tr.close()

    def test_mock_post_enqueue_event_failure_not_completion(self):
        # This unit test uses CPU tensors and a fake stream, never a CUDA device or hardware receipt.
        cfg,_=fixture();tr=make_transport(plan(cfg,slots=1,prefetch=False).transfer,device='sim')
        class Stream:
            def synchronize(self): pass
        tr.copy=tr.compute=Stream()
        lg=tr.ledger=TransferLedger('cuda'); lg.begin(1,'prefill',0,1)
        with patch('torch.cuda.stream',return_value=nullcontext()),patch.object(tr,'fence',side_effect=RuntimeError('no event')):
            with self.assertRaisesRegex(RuntimeError,'no event'): tr.submit([('x',torch.arange(3))],'mock')
        self.assertTrue(tr.quarantined)
        with self.assertRaisesRegex(RuntimeError,'quarantined'): tr.submit([('x',torch.arange(3))],'mock')
        lg.finish(False)
        r=lg.summary()['groups'][0]
        self.assertEqual((r['planned_bytes'],r['submitted_bytes'],r['completed_bytes'],r['unknown_bytes']),(24,24,0,24))
        tr.close()
        self.assertEqual(lg.summary()['groups'][0]['unknown_bytes'],24)

    def test_completion_snapshot_not_future_ticket_or_unreturned_call(self):
        lg=TransferLedger('cuda');lg.begin(2,'decode',8,1)
        a=lg.op('mock','H2D',5,'copy');lg.copy(a,lambda:None)
        confirm=lg.witness('copy')
        b=lg.op('mock','H2D',9,'copy');lg.copy(b,lambda:None)
        confirm('mock_prior_event')
        lg.finish(False)
        r=lg.summary()['groups'][0]
        self.assertEqual((r['completed_bytes'],r['unknown_bytes']),(5,9))
        self.assertFalse(b['completed'])

    def test_summary_only_writes_no_trace(self):
        with tempfile.TemporaryDirectory() as d:
            lg=TransferLedger('sim',output=d);lg.begin(1,'prefill',0,1)
            r=lg.op('mock','H2D',4,'copy');lg.copy(r,lambda:None)
            lg.finish(True)
            self.assertEqual(list(Path(d).iterdir()),[])
            self.assertEqual(lg.summary()['groups'][0]['completed_bytes'],4)
    def test_post_publication_sink_failure_does_not_retry_or_leave_owners(self):
        class BrokenSink:
            def open(self,*a,**k): raise OSError('diagnostic disk is full')
        cfg,w=fixture()
        with tempfile.TemporaryDirectory() as d:
            counts=[]
            b=Qwen4ResearchSim(cfg,w,plan(cfg),device='sim',
                               logits_sink=lambda rid,pos,t:counts.append((rid,pos,t.size(1))))
            lg=b._transport.ledger=TransferLedger('sim',output=d,detail=True)
            lg._json=BrokenSink()
            sched=ContinuousBatchScheduler(None,b,b,max_active=1,max_batch_size=1,
                prefill_chunk_tokens=4,hybrid_binding=b,hybrid_mode='research')
            req=sched.submit(9,[2,5],SamplingConfig(top_k=1,max_new_tokens=2,temperature=0))
            while req.status!='finished': sched.step()
            sched.retire(9);sched.close()
            self.assertEqual(counts,[(9,0,2),(9,2,1)])
            self.assertEqual(b.pool.snapshot()['allocated_pages'],0)
            self.assertFalse(b.coordinator.snapshot()['owners'])
            self.assertEqual(lg.steps,2)
            self.assertFalse(lg.summary()['complete_evidence'])
            with self.assertRaisesRegex(RuntimeError,'diagnostic disk is full'): lg.require_valid()

    def test_success_cannot_certify_unresolved_submission(self):
        lg=TransferLedger('cuda');lg.begin(2,'decode',8,1)
        r=lg.op('mock','H2D',9,'copy');lg.copy(r,lambda:None)
        lg.finish(True)
        self.assertEqual(lg.summary()['groups'][0]['unknown_bytes'],9)
        with self.assertRaisesRegex(RuntimeError,'unresolved transfers'): lg.require_valid()

    def test_stream_consumer_failure_preserves_actual_copy_not_model_completion(self):
        cfg,_=fixture();tr=make_transport(plan(cfg).transfer,device='sim')
        lg=tr.ledger=TransferLedger('sim');lg.begin(2,'decode',8,1)
        with self.assertRaisesRegex(RuntimeError,'failure after copy'):
            with tr.pack([('x',torch.arange(3))],'fixture'):
                raise RuntimeError('failure after copy')
        self.assertTrue(tr.quarantined)
        lg.finish(False);tr.close()
        self.assertEqual(lg.failed_steps,1)
        self.assertEqual(lg.summary()['groups'][0]['completed_bytes'],24)
        self.assertEqual(lg.summary()['groups'][0]['unknown_bytes'],0)
    def test_summary_matches_diagnostics_for_whole_scheduler_instance(self):
        cfg,w=fixture()
        sums=[]
        with tempfile.TemporaryDirectory() as d:
            for detail in (False,True):
                b=Qwen4ResearchSim(cfg,w,plan(cfg,prefetch=True,expert_cache_entries=8),device='sim')
                ledger=b._transport.ledger=TransferLedger('sim',output=d,detail=detail)
                sched=ContinuousBatchScheduler(None,b,b,max_active=1,max_batch_size=1,
                    prefill_chunk_tokens=4,hybrid_binding=b,hybrid_mode='research')
                req=sched.submit(1,[2,5,0,3,7],SamplingConfig(top_k=1,max_new_tokens=3,temperature=0))
                while req.status!='finished': sched.step()
                sched.retire(1);sched.close();ledger.require_valid()
                sums.append(ledger.summary()['groups'])
        self.assertEqual(sums[0],sums[1])
