"""Offline resolution and actual binding identity, no GPU probes."""
import json
import unittest
from dataclasses import replace
from unittest.mock import patch

from layer_streaming import BackendSelection, ExecutionPolicy, LlamaModelAdapter
from layer_streaming.backend_plan import resolve_backend_plan
from layer_streaming.attention.paged import default_paged_registry
from layer_streaming.attention.paged.native_flash_sdpa_b4_short import NAME
from tests.test_plan import tiny_config


class BackendPlanTest(unittest.TestCase):
    def test_all_entries_same_model_factory_and_config(self):
        cfg = tiny_config()
        with patch('torch.cuda.is_available', side_effect=AssertionError('GPU probe')):
            plans = [resolve_backend_plan(cfg, task, plan_only=True) for task in ('run', 'chat', 'benchmark', 'serve')]
            self.assertEqual(len({p.config_sha256 for p in plans}), 1)
            self.assertEqual(len({p.executor for p in plans}), 1)
            self.assertTrue(all(p.as_dict()['hardware_status']=='UNVERIFIED' for p in plans))
        cfg['hidden_size'] *= 2
        with self.assertRaisesRegex(ValueError, 'config or registration changed'):
            plans[0].require()

    def test_linear_qualification_keeps_v1_and_binds_exact_plan(self):
        cfg = tiny_config()
        policy = ExecutionPolicy(linear_backend='bf16_linear')
        storage = LlamaModelAdapter().build_execution_plan(cfg, policy)
        before = json.dumps(storage.as_dict(), sort_keys=True)
        plan = resolve_backend_plan(cfg, 'run', device='cpu')
        bound = plan.with_linear(storage, BackendSelection('bf16_linear','bf16_linear'),
                                  device='cpu', prefill_m_values=(1,4), decode_m_values=(1,))
        self.assertEqual(before, json.dumps(storage.as_dict(), sort_keys=True))
        self.assertIs(bound.linear_for(storage, device='cpu'), bound.linear)
        with self.assertRaisesRegex(ValueError, 'storage plan changed'):
            bound.linear_for(replace(storage), device='cpu')
        with self.assertRaisesRegex(ValueError, 'device differs'):
            bound.linear_for(storage, device='cuda:0')
        with self.assertRaisesRegex(ValueError, 'offline'):
            resolve_backend_plan(cfg,'run',plan_only=True).with_linear(storage, BackendSelection('bf16_linear','bf16_linear'), device='cpu', prefill_m_values=(1,), decode_m_values=(1,))

    def test_service_route_requires_exact_registry_and_width(self):
        cfg=tiny_config()
        gather='gather_sdpa_prefill'
        registry=default_paged_registry()
        p=resolve_backend_plan(cfg,'serve',device='cuda:0',plan_only=True,
            phased=NAME,decode=NAME,prefill=gather,width=4)
        with self.assertRaisesRegex(ValueError,'differs from requested'):
            p.with_phased_service(registry,prefill='generic_cuda',decode=NAME)
        with self.assertRaisesRegex(ValueError,'not supported'):
            replace(p,binding=replace(p.binding,width=3)).with_phased_service(registry,prefill=gather,decode=NAME)
        bound=p.with_phased_service(registry,prefill=gather,decode=NAME)
        self.assertEqual(bound.as_dict()['decode'],NAME)
        self.assertIs(bound.service.registry,registry)
        with self.assertRaisesRegex(ValueError,'device differs'):
            bound.qualify_service_model(cfg,device='cuda:1')
        with self.assertRaisesRegex(ValueError,'does not describe'):
            bound.qualify_service_model(dict(cfg,hidden_size=128),device='cuda:0')
        registry.register(default_paged_registry().get(NAME),replace=True)
        with self.assertRaisesRegex(ValueError,'changed'):
            bound.require()

    def test_unknown_provider_fails_closed(self):
        cfg=tiny_config()
        p=resolve_backend_plan(cfg,'serve',plan_only=True,width=1,phased='missing',
                               decode='missing',prefill='gather_sdpa_prefill')
        with self.assertRaisesRegex(ValueError,'not registered'):
            p.with_phased_service(default_paged_registry(),prefill='gather_sdpa_prefill',decode='missing')

    def test_live_ordinal_is_concrete_after_binding(self):
        cfg=tiny_config()
        storage=LlamaModelAdapter().build_execution_plan(cfg,ExecutionPolicy(linear_backend='bf16_linear'))
        plan=resolve_backend_plan(cfg,'run',device='cuda')
        with patch('torch.cuda.current_device',return_value=0), patch('layer_streaming.backend_capability.build_backend_phase_plan') as build:
            bound=plan.with_linear(storage,BackendSelection('bf16_linear','bf16_linear'),device='cuda',prefill_m_values=(1,),decode_m_values=(1,))
            self.assertEqual(build.call_args.kwargs['device'],'cuda:0')
            self.assertIs(bound.linear_for(storage,device='cuda:0'),bound.linear)
            with self.assertRaisesRegex(ValueError,'device differs'):
                bound.linear_for(storage,device='cuda:1')
        with patch('torch.cuda.current_device',return_value=1):
            with self.assertRaisesRegex(ValueError,'device differs'):
                bound.linear_for(storage,device='cuda')

    def test_unknown_native_name_and_replaced_executor_are_rejected(self):
        from layer_streaming.entry_binding import _FACTORIES
        cfg=tiny_config()
        p=resolve_backend_plan(cfg,'run',device='cuda:0',prefill='missing_a',decode='missing_b')
        with self.assertRaisesRegex(ValueError,'unknown explicit Attention'):
            p.require()
        p=resolve_backend_plan(cfg,'run')
        with patch.dict(_FACTORIES,llama=_FACTORIES['qwen3']):
            with self.assertRaisesRegex(ValueError,'registered executor changed'):
                p.factory()
        with patch('layer_streaming.llama31.Llama31DecodeExecutor',object()):
            with self.assertRaisesRegex(ValueError,'executor object changed'):
                p.factory()
