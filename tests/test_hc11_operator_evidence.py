"""CSV 22–26, 78–84: CPU/host contract observations, never physical GPU evidence."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import torch

from layer_streaming.numerical_contracts import (default_numerical_contract_registry, evaluate_model_quality,
    evaluate_production_stability, load_kv_numerical_contract)
from layer_streaming.providers.cutlass import build
from layer_streaming.providers.cutlass.provider import CutlassW8A16Provider
from layer_streaming.providers.generic_cuda.lm_head import deterministic_lm_head
from layer_streaming.providers.generic_cuda.paged_attention import GenericCUDAPagedAttentionBackend
from tests.test_gather_sdpa_absolute_positions import fixture

ROOT = Path(__file__).resolve().parents[1]
C = load_kv_numerical_contract(ROOT / 'tests/fixtures/kv_numerical_sm86_bf16_abi1_v2.json')

def quality():
    ref = 'legacy_gather_sdpa_reference'
    def arm(name):
        a = {'provider':name,'perplexity':{'tokens':64,'examples':[{'id':'a','token_count':32},{'id':'b','token_count':32}]}}
        for k,n in [('short_text',8),('long_context',4),('dialogue',6)]:
            a[k] = {'examples':n, 'results':[{'id':str(i)} for i in range(n)]}
        return a
    return dict(evidence_class='QUALIFICATION', hardware=dict(architecture='sm86'),
        candidate_provider='sm86',reference_provider=ref,all_finite=True,
        candidate_kv_policy=dict(attention_backend='sm86',dtype='bf16',accuracy='exact',selection='none'),
        providers=dict(reference=arm(ref),candidate=arm('sm86')),
        coverage=dict(perplexity_tokens=64,short_examples=8,long_context_examples=4,dialogue_examples=6),
        metrics=dict(perplexity_relative_degradation=0,short_accuracy_drop_pp=0,long_hit_rate_drop_pp=0,dialogue_accuracy_drop_pp=0))

def stability():
    d=dict(cuda_allocated_bytes=0,cuda_reserved_bytes=0)
    s=dict(provider='sm86',token_source='generated',load_cycles=1,decode_tokens_per_cycle=1000,
        generated_token_ids=[1]*1000,resource_drift=d.copy(),latency_ms=dict(last_vs_first_quartile_ratio=1.01),
        acceptance=dict(all_pages_released=True,long_request_ref_count_exact=True,quiescent_pin_count_zero=True))
    o=dict(cycles=1000,operations=dict(beam_forks_and_discards=1000,speculative_forks_and_commits=1000),resource_drift=d.copy(),
        acceptance=dict.fromkeys(('ownership_graph_exact_every_sample','quiescent_pin_count_zero','all_pages_released_after_close',
        'thread_count_stable','cuda_allocated_returned','cuda_reserved_steady_during_cycles','allocator_cache_released_after_trim'),True))
    p=[dict(hardware=dict(architecture='sm86'),results=[dict(supported=True,provider='sm86',attention_backend='sm86',workspace_peak_bytes=0)])]
    return s,o,p

class Contracts(TestCase):
    def test_22_nvcc_sm_domain(self):
        for sm in (80,86,89,90):
            self.assertEqual(build.parser().parse_args(['--sm',str(sm)]).sm,sm)
        with mock.patch('sys.stderr'),self.assertRaises(SystemExit):
            build.parser().parse_args(['--sm','100'])

    def test_23_24_cutlass_positive_int32_and_launch_domain(self):
        from layer_streaming.specs import WeightSpec, QuantizationSpec
        p=object.__new__(CutlassW8A16Provider)
        for sm in (80,86):
            p.capability=replace(CutlassW8A16Provider.capability,supported_sms=(sm,))
            w=WeightSpec('w',(8,16),(8,16),'int8','bfloat16','attention_q',QuantizationSpec(8,granularity='per_channel',scale_dtype='bfloat16'))
            self.assertIsNone(p.unsupported_reason(w,(1<<31)-1,sm=sm))
            self.assertIsNotNone(p.unsupported_reason(w,1,sm=166-sm))
            self.assertIn('int32',p.unsupported_reason(w,1<<31,sm=sm))
        reason=p._shape_rejection
        maxint=(1<<31)-1
        self.assertIsNone(reason(maxint,256,16))
        self.assertIn('grid.x',reason(maxint,264,16))
        self.assertIsNone(reason(1,8,(1<<31)-256))
        self.assertIn('increment',reason(1,8,(1<<31)-240))

    def test_25_real_cpu_tensors_at_provider_admission(self):
        w=torch.ones(2,1,dtype=torch.bfloat16)
        for n,reason in ((0,'1..65535'),(65535,'requires CUDA tensors'),(65536,'1..65535')):
            with self.subTest(n=n),self.assertRaisesRegex(Exception,reason):
                deterministic_lm_head(torch.ones(n,1,dtype=torch.bfloat16),w)
        # More than 65535 tokens are not globally disallowed in the resident CPU entry.
        from types import SimpleNamespace
        from layer_streaming.llama31 import Llama31DecodeExecutor
        x=torch.ones(65536,1,dtype=torch.bfloat16)
        y=Llama31DecodeExecutor._resident_logits(SimpleNamespace(resident={'lm_head.weight':w}),x)
        self.assertEqual(y.shape,(65536,2));self.assertTrue(bool((y==1).all()))

    def test_26_actual_owner_partition_not_maximum(self):
        req=fixture((2,(1,),(0,)),(2,(1,),(0,)));p=GenericCUDAPagedAttentionBackend()
        iv=lambda a: torch.tensor(a,dtype=torch.int32)
        with mock.patch.object(p,'_launch_attention',return_value=17) as leaf:
            self.assertEqual(p.decode(req),17)
            for lens,ptr in (([0,1],[0,1,2]),([1,1],[0,0,2]),([0,2],[0,0,2])):
                b=replace(req.batch_view,host_query_lengths=None,host_sequence_lengths=None,
                    query_lengths=iv(lens),query_indptr=iv(ptr))
                with self.assertRaisesRegex(ValueError,'every request'):p.decode(replace(req,batch_view=b))
            self.assertEqual(leaf.call_count,1)

    def test_78_79_quality_sample_counts_and_source(self):
        self.assertTrue(evaluate_model_quality(C,quality())['passed'])
        for name,mut in (
            ('below-ppl',lambda q:q['coverage'].update(perplexity_tokens=63)),
            ('below-long',lambda q:q['coverage'].update(long_context_examples=3)),
            ('fractional',lambda q:q['coverage'].update(long_context_examples=4.75)),
            ('string',lambda q:q['coverage'].update(perplexity_tokens='64')),
            ('duplicate',lambda q:q['providers']['candidate']['long_context']['results'][0].update(id='1')),
            ('missing',lambda q:q['providers']['reference']['perplexity']['examples'].clear()),
            ('smoke',lambda q:q.update(evidence_class='SMOKE_ONLY')),
            ('candidate',lambda q:q.update(candidate_provider='something_else')),
            ('policy',lambda q:q['candidate_kv_policy'].update(selection='quest_flat')),
            ('gpu',lambda q:q['hardware'].update(architecture='sm80')),
            ('finite',lambda q:q.update(all_finite='false')),
            ('negative-inf',lambda q:q['metrics'].update(perplexity_relative_degradation=float('-inf')))):
            with self.subTest(name=name):
                q=quality();mut(q);self.assertFalse(evaluate_model_quality(C,q)['passed'])

    def test_80_81_realized_cycle_counts_and_exact_leaf(self):
        self.assertTrue(evaluate_production_stability(C,*stability())['passed'])
        for name,mut in (
            ('missing-status',lambda s,o,p:p[0]['results'][0].pop('provider')),
            ('foreign',lambda s,o,p:p[0]['results'][0].update(provider='sm80',attention_backend='sm80')),
            ('other-arch',lambda s,o,p:p[0]['hardware'].update(architecture='sm89')),
            ('fallback',lambda s,o,p:p[0]['results'][0].update(attention_backend='legacy_gather_sdpa_reference')),
            ('reference',lambda s,o,p:p[0]['results'][0].update(provider='reference_paged_exact',attention_backend='reference_paged_exact')),
            ('wrong-tokens',lambda s,o,p:s.update(generated_token_ids=[1]*999)),
            ('below',lambda s,o,p:s.update(decode_tokens_per_cycle=999,generated_token_ids=[1]*999)),
            ('scripted',lambda s,o,p:s.update(token_source='synthetic')),
            ('empty',lambda s,o,p:o.update(acceptance={})),
            ('non-owned',lambda s,o,p:o.update(cycles=999)),
            ('no-ops',lambda s,o,p:o['operations'].clear()),
            ('nonzero',lambda s,o,p:p[0]['results'][0].update(workspace_peak_bytes=0.7))):
            with self.subTest(name=name):
                args=stability();mut(*args);self.assertFalse(evaluate_production_stability(C,*args)['passed'])

    def test_82_83_84_archive_exact_key_and_no_qualification(self):
        from layer_streaming.numerical_contracts import NumericalContractRecord
        registry=default_numerical_contract_registry(ROOT)
        rec,=registry.list_contracts()
        self.assertEqual((rec.qualification_status,rec.historical_qualification_status),('declared','numerically_qualified'))
        for bad in ({'architecture':'sm89'},{'provider_abi':3},{'provider_name':'other'},{'model_geometry_id':'renamed'},
                    {'physical_layout':'other'},{'activation_dtype':'fp16'}):
            self.assertIsNone(registry.resolve(replace(rec.key,**bad)))
        with self.assertRaises(ValueError):replace(rec.key,provider_abi=2.0)
        self.assertEqual(NumericalContractRecord(rec.key,rec.contract_path,'production').qualification_status,'declared')
        with TemporaryDirectory() as tmp:
            d=Path(tmp)/'tests/fixtures';d.mkdir(parents=True);(d/Path(rec.contract_path).name).write_text('{}')
            with self.assertRaisesRegex(ValueError,'fixture digest'):default_numerical_contract_registry(tmp)

    def test_26_device_partition_validated_without_readback(self):
        from tests.test_device_paged_attention_abi import _device_request
        p=GenericCUDAPagedAttentionBackend()
        with mock.patch.object(p,'_launch_attention',return_value=11) as leaf:
            self.assertEqual(p.decode_device(_device_request()),11)
            for field, data in [('query_lengths',[0]),('query_indptr',[1,1])]:
                req=_device_request()
                getattr(req.batch_view,field).copy_(torch.tensor(data,dtype=torch.int32))
                with self.assertRaisesRegex(RuntimeError,'one query token'):p.decode_device(req)
            self.assertEqual(leaf.call_count,1)
