import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch

from layer_streaming.batch_scheduler import ContinuousBatchScheduler
from layer_streaming.chat import SamplingConfig
from layer_streaming.qualification import require_hybrid_service
from layer_streaming.entry_binding import decide_entry
from tools.research_old_model_replay import verify_route_ledger
from layer_streaming.qwen4_streaming_binding import (
    Qwen4ResearchSim, Qwen4ResearchCUDA, plan_streaming, MIB, require_cuda_research_build)
from layer_streaming.qwen4_text_cpu import Qwen4TextCPUSession
from tests.test_qwen4_text_cpu import mini


def fixture():
    cfg,w=mini()
    cfg['dtype']='bfloat16'
    cfg['text_config']['dtype']='bfloat16'
    return cfg,{k:v if v.dtype==torch.long else v.bfloat16() for k,v in w.items()}


def plan(c,**kw):
    args=dict(max_context=32,max_prefill=4,page_size=4,head_rows=8,
        host_budget=64*MIB,pinned_budget=4*MIB,device_budget=64*MIB,
        workspace_bytes=8*MIB,safety_bytes=8*MIB)
    args.update(kw)
    return plan_streaming(c,**args)


class StreamingBindingTest(unittest.TestCase):
    def test_static_budget_negative_and_aggregate(self):
        c,w=fixture()
        p=plan(c)
        self.assertEqual(p.page_count,8)
        self.assertEqual(p.physical_kv_bytes,8*1*2*4*1*4*2)
        self.assertEqual(p.model_bytes,sum(t.numel()*t.element_size() for t in w.values()))
        for args in (dict(host_budget=p.host_required-1),dict(pinned_budget=p.transfer.pinned_bytes-1),
                     dict(device_budget=p.device_required-1),dict(workspace_bytes=p.workspace_min-1)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                plan(c,**args)
        with patch('layer_streaming.qwen4_transfer.make_transport',side_effect=AssertionError('allocate')):
            with self.assertRaises(ValueError):
                Qwen4ResearchSim(c,w,replace(p,device_required=1),device='sim')

    def test_bound_sim_scheduler_and_reference(self):
        c,w=fixture()
        records=[]
        b=Qwen4ResearchSim(c,w,plan(c),device='sim',top_k=10,
                           logits_sink=lambda req,pos,logits:records.append((req,pos,logits.clone())))
        self.assertIsNone(require_hybrid_service(b,b,b,mode='research'))
        with self.assertRaises(ValueError): require_hybrid_service(b,b,b,mode='production')
        with self.assertRaises(ValueError): require_hybrid_service(b,object(),b,mode='research')
        with self.assertRaises(ValueError):
            ContinuousBatchScheduler(None,b,b,max_active=2,max_batch_size=2,
                                     prefill_chunk_tokens=4,hybrid_binding=b,hybrid_mode='research')
        sched=ContinuousBatchScheduler(None,b,b,max_active=1,max_batch_size=1,
                           prefill_chunk_tokens=4,hybrid_binding=b,hybrid_mode='research')
        cfg=SamplingConfig(top_k=1,max_new_tokens=3,temperature=0)
        r=sched.submit(11,[2,5,0,3,7],cfg)
        while r.status!='finished': sched.step()
        output=list(r.generated)
        self.assertEqual(len(output),3)
        ref=Qwen4TextCPUSession(c,w,dtype=torch.bfloat16)
        cursor=0
        for rid,pos,got in records:
            self.assertEqual((rid,pos),(11,cursor))
            seq=[2,5,0,3,7]+output[:-1]
            exp=ref.append(torch.tensor([seq[pos:pos+got.shape[1]]]),expected_position=pos)
            # Same CPU mathematical implementation with different storage. Strict frozen gate.
            torch.testing.assert_close(got,exp,atol=.05,rtol=.05)
            self.assertTrue(torch.equal(got.topk(10).indices,exp.topk(10).indices))
            cursor+=got.shape[1]
        self.assertEqual(cursor,7)
        ref.close()
        self.assertEqual(b.coordinator.snapshot()['owners'],0)
        self.assertEqual(b.pool.snapshot()['allocated_pages'],0)
        sched.retire(11)
        sched.close()
        self.assertEqual(b.pool.snapshot()['slab_bytes'],0)

    def test_cancel_before_compute_and_forbidden_id(self):
        c,w=fixture()
        b=Qwen4ResearchSim(c,w,plan(c),device='sim')
        s=b.create_request(8,1)
        b.release(s) # no physical owner was ever constructed
        s=b.create_request(8,1)
        item=SimpleNamespace(request_id=1,state=s)
        with self.assertRaisesRegex(ValueError,'invalid text id'):
            b.run_hybrid_work_item([item],[[31]],[[0]])
        self.assertEqual(s.sequence_length,0)
        self.assertFalse(b.coordinator.snapshot()['quarantined'])
        b.release(s)
        b.close()

    def test_submitted_failure_quarantines_both_owners(self):
        c,w=fixture()
        b=Qwen4ResearchSim(c,w,plan(c),device='sim')
        s=b.create_request(8,1)
        item=SimpleNamespace(request_id=1,state=s)
        with patch.object(b._executor,'step',side_effect=RuntimeError('unknown event')):
            with self.assertRaisesRegex(RuntimeError,'unknown event'):
                b.run_hybrid_work_item([item],[[2]],[[0]])
        self.assertEqual(b.coordinator.snapshot()['owners'],1)
        self.assertEqual(b.pool.snapshot()['allocated_pages'],1)
        self.assertTrue(b.coordinator.snapshot()['quarantined'])
        self.assertTrue(b.pool.snapshot()['quarantined'])
        with self.assertRaises(RuntimeError): b.create_request(8,2)
        with self.assertRaises(RuntimeError): b.close()

    def test_research_entry_and_actual_old_route_ledger(self):
        c,_=fixture()
        route='qwen4_hybrid_qsa_paged'
        good=decide_entry(c,'qwen4_private_b1',device='sim',width=1,prefill=route,decode=route).require()
        self.assertIs(good.factory(),Qwen4ResearchSim)
        with self.assertRaises(ValueError):
            decide_entry(c,'qwen4_private_b1',device='sim',width=2,prefill=route,decode=route).require()
        with self.assertRaises(ValueError):
            decide_entry(c,'qwen4_private_b1',device='sim',width=1,prefill=route,decode='generic_cuda').require()
        old_route='native_flash_sdpa_decode_b4_short'
        decisions = [dict(requested=old_route, selected=provider, attention_backend=provider,
                          workload=phase, selection_mode=mode, is_reference=False,
                          fallback_reason=None, count=1)
                     for provider, phase, mode in (('gather_sdpa_prefill', 'full_prefill', 'configured_prefill'),
                                                   (old_route, 'decode', 'native_decode'))]
        routing = dict(schema_version=2, total_calls=2, fallback_calls=0,
                       reference_fallback_calls=0, decisions=decisions)
        executions = [dict(d, engine=d['selected'], execution_path='paged_dispatcher', error=None,
                           status='completed', completion_source='cpu_return') for d in decisions]
        for e in executions:
            e.update(returned_provider=e['selected'], work_item_width=1)
        executions[0].update(returned_phase='prefill', actual_attention_provider='gather_sdpa_prefill')
        executions[1].update(returned_phase='decode', actual_attention_provider='native_flash_sdpa_decode',
                             native_op='aten::_scaled_dot_product_flash_attention', native_tick='planned_native_singleton',
                             attention_batch_size=1, attention_operator_calls=1)
        ledger = dict(schema_version=2, fallback_calls=0, failed_calls=0, pending_calls=0,
                      unresolved_error_calls=0, total_calls=2, executions=executions)
        stats={'actual_attention_execution_summary':ledger,'provider_routing_summary':routing}
        self.assertEqual(verify_route_ledger(stats,old_route),(ledger,routing))
        ledger['pending_calls']=1
        with self.assertRaises(ValueError): verify_route_ledger(stats,old_route)
        ledger['pending_calls']=0
        routing['decisions'][1]['selected']='generic_cuda'
        with self.assertRaises(ValueError): verify_route_ledger(stats,old_route)

    def test_explicit_sim_never_substitutes_for_cuda(self):
        with patch.object(torch,'__version__','2.4.1+cu121'):
            with self.assertRaises(ValueError): require_cuda_research_build()
        with patch.object(torch,'__version__','2.8.0+cu126'), patch.object(torch.version,'cuda','12.6'):
            self.assertIsNone(require_cuda_research_build())
        c,w=fixture()
        with patch('layer_streaming.qwen4_transfer.make_transport',side_effect=AssertionError('allocate')):
            with self.assertRaises(ValueError):
                Qwen4ResearchCUDA(c,w,plan(c),device='sim')
            with self.assertRaises(ValueError):
                Qwen4ResearchSim(c,w,plan(c),device='cuda:0')


if __name__=='__main__':
    unittest.main()
