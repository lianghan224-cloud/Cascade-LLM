"""Fixed prefix of existing output-head tiles; CPU simulation, never PCIe proof."""
import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from tests.test_qwen4_streaming_binding import fixture, plan
from layer_streaming.qwen4_streaming_binding import Qwen4ResearchSim
from layer_streaming.qwen4_transfer_ledger import TransferLedger


class FixedHeadTests(TestCase):
    def test_exact_budget_prefix_tail_and_zero(self):
        cfg,w=fixture(); row=w['lm_head.weight'][0]
        rowbytes=row.numel()*row.element_size()
        zero=plan(cfg,head_rows=7)
        self.assertEqual(zero,plan(cfg,head_rows=7,resident_head_tiles=0))
        self.assertNotIn('resident_head_tiles',zero.transfer.as_dict())
        for n in (1,2,4,5):
            expected=min(7*n,32)*rowbytes
            p=plan(cfg,head_rows=7,resident_head_tiles=n)
            self.assertEqual(p.transfer.resident_head_bytes,expected)
            self.assertEqual(p.device_required-zero.device_required,expected)
            self.assertEqual(p.host_required,zero.host_required)
            self.assertEqual(p.transfer.pinned_bytes,zero.transfer.pinned_bytes)
            self.assertEqual(plan(cfg,head_rows=7,resident_head_tiles=n,device_budget=p.device_required).device_required,p.device_required)
            with self.assertRaisesRegex(ValueError,'required.*available'):
                plan(cfg,head_rows=7,resident_head_tiles=n,device_budget=p.device_required-1)
            hostlow=plan(cfg,head_rows=7,resident_head_tiles=n,host_budget=p.host_required+expected-1)
            with patch('layer_streaming.qwen4_transfer.make_transport',side_effect=AssertionError('allocated')):
                with self.assertRaisesRegex(ValueError,'simulation resident host budget'):
                    Qwen4ResearchSim(cfg,w,hostlow,device='sim')
        for bad in (-1,6,True,1.0):
            with self.assertRaisesRegex(ValueError,'exact count'):plan(cfg,head_rows=7,resident_head_tiles=bad)

    def _run(self,n,w,cfg,d):
        traces=[]; logits=[]
        p=plan(cfg,head_rows=7,resident_head_tiles=n)
        b=Qwen4ResearchSim(cfg,w,p,device='sim',trace=lambda name,t:traces.append((name,t.clone())),
                           logits_sink=lambda rid,pos,t:logits.append(t.clone()))
        tr=b._transport
        lg=tr.ledger=TransferLedger('sim',detail=True,output=d)
        for rid in (7,11):
            state=b.create_request(4,rid)
            item=SimpleNamespace(request_id=rid,state=state,transfer_phase='prefill')
            b.run_hybrid_work_item([item],[[2,5,0]],[(0,1,2)])
            item.transfer_phase='decode'
            b.run_hybrid_work_item([item],[[3]],[(3,)])
            b.release(state)
        self.assertEqual(b.pool.snapshot()['allocated_pages'],0)
        live=tr.head_snapshot()
        b.close(); self.assertEqual(tr.head_snapshot()['live_payload_bytes'],0)
        lg.require_valid()
        rows=[json.loads(l) for l in (Path(d)/'transfers.jsonl').read_text().splitlines()]
        return logits,traces,rows,live,dict(tr.counters)

    def test_zero_partial_full_bitwise_across_requests_and_ledger(self):
        cfg,w=fixture();full=w['lm_head.weight'].numel()*2
        with TemporaryDirectory() as d:
            base=self._run(0,w,cfg,d)
        raw=[r for r in base[2] if r['group']=='lm_head']
        self.assertEqual(sum(r['completed_bytes'] for r in raw),full*4)
        for n in (1,2,5):
            with self.subTest(tiles=n),TemporaryDirectory() as d:
                got=self._run(n,w,cfg,d)
                self.assertTrue(all(torch.equal(a,b) for a,b in zip(base[0],got[0])))
                self.assertEqual(len(base[0]),len(got[0]))
                self.assertEqual([k for k,_ in base[1]],[k for k,_ in got[1]])
                self.assertTrue(all(torch.equal(a,b) for (_,a),(_,b) in zip(base[1],got[1])))
                cold=[r for r in got[2] if r['group']=='lm_head_resident_init']
                tail=[r for r in got[2] if r['group']=='lm_head']
                hit=[r for r in got[2] if r['group']=='lm_head_resident_hit']
                spent=min(n*7,32)*8*2
                self.assertEqual([r['head_start'] for r in cold],list(range(0,min(n*7,32),7)))
                self.assertEqual({r['step'] for r in cold},{0});self.assertEqual(len(hit),3*n)
                self.assertTrue(all(r['domain']=='cpu_simulated' and r['direction']=='H2D' for r in cold))
                self.assertEqual(sum(r['completed_bytes'] for r in cold),spent)
                self.assertEqual(sum(r['completed_bytes'] for r in tail),(full-spent)*4)
                self.assertEqual(sum(r['resident_hit_bytes'] for r in hit),spent*3)
                self.assertEqual(base[4]['simulated_copy_bytes']-got[4]['simulated_copy_bytes'],3*spent)
                self.assertEqual(got[4]['lm_head_planned_bytes'],full*4-3*spent)
                self.assertEqual((got[3]['budget_bytes'],got[3]['live_payload_bytes'],got[3]['init_completed_bytes']),(spent,spent,spent))
                self.assertEqual(got[3]['unknown_bytes'],0)
                self.assertFalse(any(r['direction']=='D2D' and 'head' in r['group'] for r in got[2]))

    def test_instance_storage_version_and_destination_guards(self):
        cfg,w=fixture();p=plan(cfg,head_rows=7,resident_head_tiles=1)
        b=Qwen4ResearchSim(cfg,w,p,device='sim');tr=b._transport;head=w['lm_head.weight']
        with self.assertRaisesRegex(ValueError,'repeated'): tr.bind_head(b._executor,head)
        with self.assertRaisesRegex(ValueError,'unaligned'):
            with tr.head_pack(head,3): pass
        with tr.head_pack(head,0) as v:
            self.assertEqual(v['head'].data_ptr(),tr._head_slab.data_ptr())
            self.assertNotIn(v['head'].data_ptr(),[s.dev.data_ptr() for s in tr._slots])
        with self.assertRaisesRegex(RuntimeError,'invalid or duplicate'): tr._head_destination(0,[('head',head[:7])],112)
        w['lm_head.weight']=head.clone()
        with self.assertRaisesRegex(RuntimeError,'source/layout'): b.check_contract()
        w['lm_head.weight']=head
        head.add_(1)
        with self.assertRaisesRegex(RuntimeError,'source/layout'): b.check_contract()
        tr.close()

    def test_failed_first_event_and_retryable_close(self):
        cfg,w=fixture();b=Qwen4ResearchSim(cfg,w,plan(cfg,resident_head_tiles=1),device='sim')
        tr=b._transport;head=w['lm_head.weight']
        class Stream:
            def synchronize(self): pass
        tr.copy=tr.compute=Stream()
        with patch('torch.cuda.stream',return_value=nullcontext()),patch.object(tr,'fence',side_effect=RuntimeError('event lost')):
            with self.assertRaisesRegex(RuntimeError,'event lost'):
                with tr.head_pack(head,0): pass
        snap=tr.head_snapshot()
        self.assertEqual(snap['init_submitted_bytes'],128)
        self.assertEqual((snap['init_completed_bytes'],snap['unknown_bytes']),(0,128))
        with self.assertRaisesRegex(RuntimeError,'quarantined'):
            with tr.head_pack(head,0): pass
        with patch.object(tr.copy,'synchronize',side_effect=RuntimeError('no fence')):
            with self.assertRaisesRegex(RuntimeError,'no fence'): tr.close()
        self.assertFalse(tr.closed);self.assertIsNotNone(tr._head_slab)
        tr.close();tr.close();self.assertIsNone(tr._head_slab)
        self.assertEqual(tr.head_snapshot()['init_completed_bytes'],0)
        self.assertEqual(tr.head_snapshot()['unknown_bytes'],128)

    def test_stale_proof_does_not_enable_hit_and_no_hit_sync(self):
        cfg,w=fixture();b=Qwen4ResearchSim(cfg,w,plan(cfg,resident_head_tiles=1),device='sim')
        tr=b._transport;head=w['lm_head.weight']
        class Stream:
            def wait_event(self,e): pass
            def synchronize(self): pass
        class Event:
            calls=0
            def synchronize(self): self.calls+=1
        e=Event();tr.copy=tr.compute=Stream()
        with patch('torch.cuda.stream',return_value=nullcontext()),patch.object(tr,'fence',return_value=e):
            stale=tr.proof()
            with tr.head_pack(head,0) as pack: orig=pack['head'].clone()
            stale.wait()
            with self.assertRaisesRegex(RuntimeError,'completion proof'):
                with tr.head_pack(head,0): pass
            tr.proof().wait();waits=e.calls
            with tr.head_pack(head,0) as pack:
                self.assertTrue(torch.equal(orig,pack['head']))
                with self.assertRaisesRegex(RuntimeError,'active'):tr.close()
            self.assertEqual(e.calls,waits)
            self.assertEqual(tr.counters['resident_head_init_submitted_bytes'],128)
            self.assertEqual(tr.counters['resident_head_hit_bytes'],128)
        tr.close()
    def test_actual_safetensors_header_mapping_lifetime_and_mutation(self):
        import os
        from safetensors.torch import save_file
        from layer_streaming.qwen4_text_weights import Qwen4TextTensorStore
        cfg,w=fixture()
        with TemporaryDirectory() as d:
            path=Path(d);(path/'config.json').write_text(json.dumps(cfg))
            file=path/'model.safetensors'
            save_file(w,str(file))
            with Qwen4TextTensorStore(path,cfg) as store:
                b=Qwen4ResearchSim(cfg,store,plan(cfg,head_rows=7,resident_head_tiles=2),device='sim')
                tr=b._transport
                head=store['lm_head.weight']
                with tr.head_pack(head,0) as pack: self.assertTrue(torch.equal(pack['head'],w['lm_head.weight'][:7]))
                head2=store['lm_head.weight']
                self.assertIsNot(head,head2)
                with tr.head_pack(head2,0) as pack: self.assertTrue(torch.equal(pack['head'],head[:7]))
                with self.assertRaisesRegex(RuntimeError,'source/layout'):
                    with tr.head_pack(head.clone(),0):pass
                stat=file.stat()
                os.utime(file,ns=(stat.st_atime_ns,stat.st_mtime_ns+1000000000))
                with self.assertRaisesRegex(ValueError,'checkpoint changed'): b.check_contract()
            with self.assertRaisesRegex(RuntimeError,'closed or replaced'):
                with tr.head_pack(head,0):pass
            tr.close()

    def test_failed_binding_releases_reserved_slab_without_model_step(self):
        from layer_streaming.qwen4_transfer import _Transport
        cfg,w=fixture(); captured=[]
        real=_Transport.bind_head
        def fail(tr,executor,head):
            real(tr,executor,head);captured.append(tr)
            raise ValueError('rejected binding')
        with patch.object(_Transport,'bind_head',fail),self.assertRaisesRegex(ValueError,'rejected binding'):
            Qwen4ResearchSim(cfg,w,plan(cfg,head_rows=7,resident_head_tiles=1),device='sim')
        tr,=captured
        self.assertTrue(tr.closed)
        self.assertIsNone(tr._head_slab)
        self.assertEqual(tr.head_snapshot()['init_submitted_bytes'],0)
    def test_partial_residency_records_fenced_separately_from_unfenced(self):
        cfg,w=fixture();b=Qwen4ResearchSim(cfg,w,plan(cfg,head_rows=7,resident_head_tiles=3),device='sim')
        tr=b._transport;head=w['lm_head.weight']
        class Stream:
            def synchronize(self): pass
            def wait_event(self,_): pass
        class Event:
            def synchronize(self): pass
        tr.copy=tr.compute=Stream()
        with patch('torch.cuda.stream',return_value=nullcontext()),patch.object(tr,'fence',return_value=Event()):
            with tr.head_pack(head,0):pass
        with patch('torch.cuda.stream',return_value=nullcontext()),patch.object(tr,'fence',side_effect=RuntimeError('event lost')):
            with self.assertRaisesRegex(RuntimeError,'event lost'):
                with tr.head_pack(head,7):pass
        before=tr.head_snapshot()
        self.assertEqual((before['init_submitted_bytes'],before['init_completed_bytes'],before['unknown_bytes']),(224,0,224))
        with self.assertRaisesRegex(RuntimeError,'quarantined'):
            with tr.head_pack(head,0):pass
        tr.close()
        after=tr.head_snapshot()
        self.assertEqual((after['init_submitted_bytes'],after['init_completed_bytes'],after['unknown_bytes']),(224,112,112))
        self.assertEqual(after['live_payload_bytes'],0)

    def test_after_issue_error_with_unknown_submission_remains_unknown(self):
        cfg,w=fixture();b=Qwen4ResearchSim(cfg,w,plan(cfg,head_rows=7,resident_head_tiles=1),device='sim')
        tr=b._transport;head=w['lm_head.weight'];real=torch.Tensor.copy_
        base=tr._head_slab.data_ptr()
        def issue_then_fail(dst,*a,**kw):
            result=real(dst,*a,**kw)
            if dst.data_ptr()==base:raise RuntimeError('unknown submission')
            return result
        with patch.object(torch.Tensor,'copy_',issue_then_fail):
            with self.assertRaisesRegex(RuntimeError,'unknown submission'):
                with tr.head_pack(head,0):pass
        self.assertEqual(tr.head_snapshot()['unknown_bytes'],112)
        tr.close()
        snap=tr.head_snapshot()
        self.assertEqual((snap['init_submitted_bytes'],snap['init_completed_bytes'],snap['unknown_bytes']),(0,0,112))
