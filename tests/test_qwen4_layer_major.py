"""Real tiny BF16 and actual paged transactions, simulated transport, never GPU."""
import csv
import json
from pathlib import Path
import tempfile
from unittest import TestCase, mock
import torch

from tests.test_qwen4_streaming import fixture
from layer_streaming.qwen4_paged_state import QSAPagePool
from layer_streaming.qwen4_streaming import Qwen4StreamingExecutor
from layer_streaming.qwen4_text_cpu import Qwen4TextCPUSession
from layer_streaming.qwen4_transfer import make_transport, plan_transfer
from layer_streaming.qwen4_transfer_ledger import TransferLedger
from layer_streaming.state_resources import BatchStep,Lease,Step


def setup(config,w,*,trace=None,**changes):
    opts=dict(slots=2,head_rows=7,max_prefill_tokens=3,max_batch_requests=3,max_batch_tokens=7)
    opts.update(changes)
    tr=make_transport(plan_transfer(config,**opts),device='sim')
    eng=Qwen4StreamingExecutor(w,config,transport=tr,max_context=24,head_rows=7,trace=trace)
    c=config['text_config']
    pool=QSAPagePool(c['layer_types'],pages=18,page_size=2,head_dim=c['head_dim'],
                     kv_heads=c['num_key_value_heads'],dtype=eng.dtype,device='cpu')
    return eng,tr,pool


def compare_tree(case,a,b):
    if isinstance(a,torch.Tensor):
        case.assertTrue(torch.equal(a,b),(a.shape,b.shape));return
    if a is None: case.assertIsNone(b);return
    if isinstance(a,dict):
        case.assertEqual(a.keys(),b.keys())
        for key in a: compare_tree(case,a[key],b[key])
        return
    case.assertEqual(len(a),len(b))
    for x,y in zip(a,b): compare_tree(case,x,y)


class LayerMajor(TestCase):
    def test_unequal_requests_qsa_cross_pages_exact_and_unioned(self):
        cfg,w=fixture()
        for packed,resident,cache in ((False,0,0),(True,1,2)):
            events={}
            eng,tr,pool=setup(cfg,w,trace=lambda k,v:events.__setitem__(k,v.clone()),pack_dispatch_indices=packed,
                              resident_head_tiles=resident,expert_cache_entries=cache)
            leases=tuple(Lease(i+7,1) for i in range(3))
            single=[setup(cfg,w,max_batch_requests=1,max_batch_tokens=None) for _ in leases]
            refs=[Qwen4TextCPUSession(cfg,w,dtype=torch.bfloat16) for _ in leases]
            old=({}, {}, {}); expected_states=[{}, {}, {}];positions=(0,0,0)
            with tempfile.TemporaryDirectory() as folder:
                ledger=tr.ledger=TransferLedger("sim",output=folder,detail=True)
                with mock.patch.object(eng,'step',side_effect=AssertionError('B1 replay is not batch compute')):
                    for tick,inputs in enumerate((((2,5,0),(3,2),(7,)),((5,),(6,),(3,)),((2,),(4,),(0,)))):
                        ids=tuple(torch.tensor([row]) for row in inputs)
                        lengths=tuple(map(len,inputs))
                        steps=tuple(Step(l,pos,pos+ln) for l,pos,ln in zip(leases,positions,lengths))
                        group=pool.begin_batch(BatchStep(steps));group.mark_submitted()
                        ledger.begin_batch(tuple(l.request_id for l in leases),'prefill' if not tick else 'decode',positions,lengths)
                        logits,proposed,proof=eng.step_batch(ids,positions=positions,previous_states=old,pages=group.transactions,
                                                          request_ids=tuple(l.request_id for l in leases))
                        group.commit(proof.wait);ledger.finish(True)
                        for r,(sq,_,sp) in enumerate(single):
                            tx=sp.begin(steps[r]);tx.mark_submitted()
                            refout,snew,done=sq.step(ids[r],position=positions[r],previous_state=expected_states[r],pages=tx)
                            tx.commit(done.wait)
                            actual=refs[r].append(ids[r],expected_position=positions[r])
                            self.assertTrue(torch.equal(logits[r],refout))
                            self.assertTrue(torch.equal(logits[r],actual))
                            expected_states[r]=snew
                            compare_tree(self,proposed[r],snew)
                            for suffix in ('layer.0.router_ids','layer.0.router_weights','layer.1.qsa_visible'):
                                self.assertIn(f'request.{leases[r].request_id}.{suffix}',events)
                        positions=tuple(s.stop for s in steps);old=proposed
                ledger.require_valid()
                evidence=list(map(json.loads,(Path(folder)/'transfers.jsonl').read_text().splitlines()))
                self.assertTrue(all(rec['request_ids']==[7,8,9] and rec['batch_width']==3 for rec in evidence))
                with (Path(folder)/'bytes_by_step.csv').open() as stream:
                    lines=list(csv.reader(stream))
                self.assertTrue(all(len(line)==len(lines[0]) for line in lines[1:]))
                commons=[rec for rec in evidence if rec['group']=='common' and rec['kind']=='copy']
                self.assertEqual(len(commons),3*len(eng.c['layer_types']))
                for tick in range(3):
                    group=[rec for rec in evidence if rec['step']==tick]
                    tickets=[(r['layer'],r['expert']) for r in group if r['group']=='routed_expert' and r['kind']=='copy']
                    self.assertEqual(len(set(tickets)),len(tickets))
                    self.assertEqual(len([r for r in group if r['group']=='router_ids']),len(eng.c['layer_types']))
                    self.assertEqual(len([r for r in group if r['group']=='final_mixer']),1)
                self.assertEqual(tr.counters['batch_ticks_submitted'],3)
                self.assertEqual(tr.counters['batch_request_rows_submitted'],9)
                self.assertEqual(tr.counters['batch_head_tile_uses'],3*((eng.c['vocab_size']+6)//7))
                self.assertIsNone(ledger.summary()['physical_pcie_bytes'])
            for l,(sq,_,sp) in zip(leases,single):
                pool.release(l);sp.release(l);sp.close();sq.close()
            pool.close();eng.close()

    def test_owner_order_limit_and_alias_reject_before_work(self):
        cfg,w=fixture()
        eng,tr,pool=setup(cfg,w,max_batch_tokens=3)
        leases=(Lease(1,1),Lease(2,1))
        ids=(torch.tensor([[2,3]]),torch.tensor([[4,5]]));steps=tuple(Step(l,0,2) for l in leases)
        group=pool.begin_batch(BatchStep(steps));group.mark_submitted()
        opts=dict(positions=(0,0),previous_states=({},{}),request_ids=(1,2),pages=group.transactions)
        with mock.patch.object(tr,'pack',side_effect=AssertionError('validation issued transfer')):
            for change in ({},{'request_ids':(2,1)},{'pages':group.transactions[::-1]},{'positions':(1,0)}):
                with self.assertRaises(ValueError): eng.step_batch(ids,**(opts|change))
        self.assertFalse(tr.quarantined)
        self.assertNotIn('batch_ticks_submitted',tr.counters)
        group.quarantine(RuntimeError('group not executed'))

    def test_plan_preserves_old_serialization_and_bounds(self):
        cfg,_=fixture()
        old=plan_transfer(cfg,max_prefill_tokens=4).as_dict()
        self.assertNotIn('max_batch_tokens',old);self.assertNotIn('max_batch_requests',old)
        for kw in ({'max_batch_requests':True},{'max_batch_requests':3},
                   {'max_batch_requests':3,'max_batch_tokens':2},{'max_batch_requests':3,'max_batch_tokens':13}):
            with self.assertRaises(ValueError): plan_transfer(cfg,max_prefill_tokens=4,**kw)

    def test_n1_new_route_and_later_failure_no_publication(self):
        cfg,w=fixture()
        eng,tr,pool=setup(cfg,w)
        lease=Lease(7,1); ids=(torch.tensor([[2,5]]),)
        g=pool.begin_batch(BatchStep((Step(lease,0,2),)));g.mark_submitted()
        with mock.patch.object(eng,'step',side_effect=AssertionError('must not branch to B1')):
            logits,proposed,proof=eng.step_batch(ids,positions=(0,),previous_states=({},),
                                                 pages=g.transactions,request_ids=(7,))
        g.commit(proof.wait)
        self.assertTrue(torch.equal(logits[0],Qwen4TextCPUSession(cfg,w,dtype=torch.bfloat16).append(ids[0],expected_position=0)))
        g2=pool.begin_batch(BatchStep((Step(lease,2,3),)));g2.mark_submitted()
        with mock.patch.object(tr,'proof',side_effect=RuntimeError('completion proof failed')):
            with self.assertRaisesRegex(RuntimeError,'completion proof failed'):
                eng.step_batch((torch.tensor([[2]]),),positions=(2,),previous_states=proposed,
                               pages=g2.transactions,request_ids=(7,))
        self.assertTrue(tr.quarantined)
        self.assertEqual(tr.counters['batch_ticks_submitted'],1)
        g2.quarantine(RuntimeError('unproved completion'),eng)
