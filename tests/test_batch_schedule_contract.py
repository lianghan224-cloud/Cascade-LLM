"""Model-neutral admission/selection contract, real CPU KV and isolated ATen stubs."""
from contextlib import ExitStack
from dataclasses import FrozenInstanceError, replace
from inspect import getsource
from types import SimpleNamespace
import unittest
from unittest.mock import PropertyMock, patch

import torch

from layer_streaming.attention.paged.dispatcher import default_paged_registry
from layer_streaming.attention.paged.native_flash_sdpa_b2_2k_serial import NAME, PAIR_TICK
from layer_streaming.batch_schedule import BatchScheduleCapability, FULL_SINGLETON
from layer_streaming.batch_schedule_compat import bind_trusted_batch_schedule, registered_batch_capability
from layer_streaming.batch_scheduler import ContinuousBatchScheduler
from layer_streaming.chat import SamplingConfig
from layer_streaming.kv import PagedKVRuntime
from layer_streaming.kv.errors import KVUnsupportedError
from layer_streaming.kv.kernel_backend import TorchPagedKVKernelBackend
from layer_streaming.kv_policy import KVPolicy
from layer_streaming.providers.base import PagedProviderBundle
from tests.test_native_b2_2k import tensor

PREFILL="gather_sdpa_prefill"
B1="native_flash_sdpa_decode_2k"
KNOBS=dict(max_active=2,max_batch_size=2,prefill_chunk_tokens=2048)


class ContractDataTest(unittest.TestCase):
    def declaration(self, **updates):
        data=dict(prefill_mode=FULL_SINGLETON,decode_widths=(1,2,4),full_prefill_tokens=64,
                  visible_tokens=64,reservation_tokens=64,max_consecutive_prefills=2,page_size=16,
                  min_usable_pages=16,phase_routes=(("full_prefill","explicit_A"),("decode","explicit_B")))
        return BatchScheduleCapability(**(data|updates))

    def test_contract_schema_immutable_and_no_partially_declared_mode(self):
        d=self.declaration()
        with self.assertRaises(FrozenInstanceError):
            d.decode_widths=(1,2,3,4)
        for change in (
                dict(prefill_mode="mystery"), dict(prefill_mode=True),dict(decode_widths=()),
                dict(decode_widths=(2,4)), dict(decode_widths=(1,3,2)),dict(decode_widths=(1,True,4)),
                dict(full_prefill_tokens=65), dict(visible_tokens=65),dict(reservation_tokens=63),
                dict(max_consecutive_prefills=0),dict(page_size=0),dict(min_usable_pages=15),
                dict(phase_routes=(("decode","A"),("full_prefill","B"))),
                dict(phase_routes=(("full_prefill","A"),("decode","A"))),
                dict(phase_routes=(("prefill","A"),("decode","B"))),dict(prompt_limit_error=5)):
            with self.subTest(change=change),self.assertRaises(ValueError):
                self.declaration(**change)
        with self.assertRaisesRegex(ValueError,"partial strict declaration"):
            BatchScheduleCapability(decode_widths=(1,2))

    def test_frozen_tick_selection_and_no_mixed_or_width_three(self):
        d=self.declaration()
        self.assertEqual(d.choose((False,False,False,False),4,0),((0,1,2,3),0))
        self.assertEqual(d.choose((False,False,False),4,0),((0,1),0))
        self.assertEqual(d.choose((False,False,False,False),3,0),((0,1),0))
        self.assertEqual(d.choose((False,True,False),4,0),((1,),1))
        self.assertEqual(d.choose((False,True,False),4,1),((1,),2))
        self.assertEqual(d.choose((False,True,False),4,2),((0,2),0))
        self.assertEqual(d.choose((True,True),4,2),((0,),3))
        self.assertEqual(BatchScheduleCapability().choose((True,False,True),2,2),((0,1),0))

    def test_scheduler_contains_no_model_specific_provider_or_executor_dispatch(self):
        raw=getsource(ContinuousBatchScheduler)
        for forbidden in ("Llama","Qwen","OLMoE","native_flash","phase_separated_native"):
            self.assertNotIn(forbidden,raw)
        self.assertIn("schedule_binding",raw)
        self.assertIn("capability.choose",raw)


class TrustedBootstrapTest(unittest.TestCase):
    def setUp(self):
        self.stack=ExitStack()
        self.addCleanup(self.stack.close)
        reg=default_paged_registry(load_cuda=False)
        backend=default_paged_registry().get(NAME).attention_backend
        reg.register(PagedProviderBundle(NAME,backend,TorchPagedKVKernelBackend()))
        with patch("layer_streaming.kv.runtime.validate_runtime_provider",return_value=backend):
            self.kv=self.stack.enter_context(PagedKVRuntime(
                1,32,8,128,258,device="cpu",dtype=torch.bfloat16,
                policy=KVPolicy(attention_backend=NAME),provider_registry=reg,prefill_backend=PREFILL))
        self.executor=SimpleNamespace(
            requestwise_linear=True,begin=lambda *a:None,finish=lambda *a:None,kv_cache=object(),top_k=10,
            config=SimpleNamespace(vocab_size=128256,max_position_embeddings=131072))
        self.model=SimpleNamespace(device=torch.device("cpu"),run=lambda *a:None,
                                   max_work_item_requests=2,max_work_item_tokens=2048)
        self.cap=registered_batch_capability(self.kv)

    def bind(self,capability=None):
        return bind_trusted_batch_schedule(self.kv,self.executor,self.model,
                                           capability=self.cap if capability is None else capability)

    def create(self, binding, **overrides):
        return ContinuousBatchScheduler(self.kv,self.executor,self.model,
                                        schedule_binding=binding,**(KNOBS|overrides))

    def test_unknown_declared_or_cross_runtime_binding_fails_before_alloc(self):
        self.assertEqual((self.cap.full_prefill_tokens,self.cap.visible_tokens,self.cap.reservation_tokens),
                         (2048,2050,2051))
        with self.assertRaisesRegex(ValueError,"registered capability"):
            bind_trusted_batch_schedule(self.kv,self.executor,self.model,capability=None)
        with self.assertRaisesRegex(ValueError,"registered capability"):
            self.bind(replace(self.cap,decode_widths=(1,2,3),min_usable_pages=387))
        with self.assertRaisesRegex(ValueError,"live runtime/executor"):
            self.create(self.cap)
        with self.assertRaisesRegex(ValueError,"single-rank"):
            self.create(None)   # still the exact legacy adapter/type gate
        b=self.bind()
        with self.assertRaisesRegex(ValueError,"live runtime/executor"):
            ContinuousBatchScheduler(self.kv,object(),self.model,schedule_binding=b,**KNOBS)
        with patch.object(self.kv.dispatcher,"prefill_provider_name","reference_paged_exact"):
            with self.assertRaisesRegex(ValueError,"real registered"):
                self.create(b)
        with patch.object(self.kv,"_provider_admission",None):
            with self.assertRaisesRegex(ValueError,"real registered"):
                self.create(b)
        with patch.object(PagedKVRuntime,"active_tier_enabled",new_callable=PropertyMock,return_value=True):
            with self.assertRaisesRegex(ValueError,"dense GPU"):
                self.create(b)
        self.assertEqual(self.kv.page_pool.allocated_pages,0)

    def test_registered_strict_provider_cannot_downgrade_with_false_or_missing_markers(self):
        backend = self.kv.attention_backend
        with patch.object(self.kv,"create_request") as reserve:
            for field,value in (
                ("phase_separated_native_b2",False),("phase_separated_native_b2",None),
                ("phase_separated_native_b2_2k",False),("phase_separated_native_b2_2k",None),
                ("phase_separated_native_b4",True),
            ):
                with self.subTest(field=field,value=value),patch.object(backend,field,value,create=True):
                    with self.assertRaisesRegex(ValueError,"identity and phase markers disagree"):
                        self.create(None)
            with patch.object(backend,"name","ordinary_legacy"):
                with self.assertRaisesRegex(ValueError,"identity and phase markers disagree"):
                    self.create(None)
            reserve.assert_not_called()
        self.assertEqual(self.kv.page_pool.allocated_pages,0)

    def test_strict_provider_geometry_page_budget_and_configured_limits(self):
        b=self.bind()
        for opts in (dict(max_active=1),dict(max_batch_size=1),dict(prefill_chunk_tokens=2047),
                     dict(prefill_chunk_tokens=2050)):
            with self.subTest(opts=opts),self.assertRaisesRegex(ValueError,"full Prefill"):
                self.create(b,**opts)
        for f,v in (("max_work_item_tokens",2047),("max_work_item_requests",1)):
            with patch.object(self.model,f,v),self.assertRaisesRegex(ValueError,"full Prefill"):
                self.create(b)
        with patch.object(self.kv.page_pool,"reserved_free_pages",1):
            with self.assertRaisesRegex(KVUnsupportedError,"258 usable"):
                self.create(b)
        with patch.object(self.kv,"page_size",32):
            with self.assertRaisesRegex(ValueError,"exact separated phase"):
                self.create(b)
        s=self.create(b,max_context_tokens=4096)
        self.assertEqual(s.max_context_tokens,2051)
        with self.assertRaisesRegex(ValueError,"full Prefill cap"):
            s.submit(1,range(2049),SamplingConfig(top_k=1,max_new_tokens=1))
        with self.assertRaisesRegex(ValueError,"context"):
            s.submit(1,range(2048),SamplingConfig(top_k=1,max_new_tokens=4))
        s.max_batch_size=3
        with self.assertRaisesRegex(ValueError,"limits changed"):
            s.admit()
        self.assertEqual(self.kv.page_pool.allocated_pages,0)
        self.assertEqual(s.requests,{})
        s.close()

    def test_registered_duck_adapter_real_pages_strict_ticks_and_serial_route(self):
        original=self.executor.kv_cache
        dense=[]
        records=[]
        s=self.create(self.bind())
        self.addCleanup(s.close)
        def row(q,k,v,**kwargs):
            dense.append(k.shape[-2])
            return (q.clone(),)
        def work(executor,runtime,ids,tokens,positions):
            states=executor.kv_cache.states
            sizes=tuple(map(len,tokens))
            phase="prefill" if all(state.sequence_length==0 for state in states) else "decode"
            self.kv.append(states,0,tensor(sum(sizes),8),tensor(sum(sizes),8),sizes)
            out=self.kv.attend(states,0,tensor(sum(sizes),32),sizes,query_positions=positions,phase=phase)
            records.append((tuple(ids),sizes,out.provider_metrics["provider"],
                            out.provider_metrics.get("native_tick"),
                            out.provider_metrics.get("attention_operator_calls")))
            return {i:(torch.tensor([3.,2.,1.]),torch.tensor([i+10,i+20,i+30])) for i in ids}
        saved={
            "layer_streaming.attention.paged.dispatcher.detected_architecture":"sm86",
            "layer_streaming.attention.paged.native_flash_sdpa.NativeFlashSDPADecodeBackend.admit_stream":None,
            "layer_streaming.attention.paged.native_flash_sdpa.native_flash_op":row,
            "torch.cuda.get_device_capability":(8,6),
        }
        for target,val in saved.items():
            self.stack.enter_context(patch(target,return_value=val))
        self.stack.enter_context(patch("layer_streaming.attention.paged.reference.F.scaled_dot_product_attention",
                                       side_effect=lambda q,*a,**k:torch.zeros_like(q)))
        self.stack.enter_context(patch("layer_streaming.attention.paged.native_flash_sdpa_b2.native_varlen_flash_op",
                                       side_effect=AssertionError("unexpected fallback provider")))
        self.stack.enter_context(patch("layer_streaming.batch_scheduler.run_batch_work_item",side_effect=work))
        s.submit(1,range(15),SamplingConfig(top_k=1,max_new_tokens=3))
        s.submit(2,range(16),SamplingConfig(top_k=1,max_new_tokens=3))
        self.assertEqual([s.step(),s.step(),s.step()], [{1:11},{2:12},{1:11,2:12}])
        self.assertEqual(records,
            [((1,),(15,),PREFILL,None,None),((2,),(16,),PREFILL,None,None),((1,2),(1,1),NAME,PAIR_TICK,2)])
        self.assertEqual(dense,[16,17])
        s.cancel(2)
        self.assertEqual(s.step(),{1:11})
        self.assertEqual(records[-1],((1,),(1,),NAME,"planned_native_singleton",1))
        self.assertEqual(dense,[16,17,17])
        self.assertEqual(self.kv.dispatcher.routing_summary()["reference_fallback_calls"],0)
        self.assertEqual(self.kv.page_pool.allocated_pages,0)
        self.assertIs(self.executor.kv_cache,original)


if __name__=="__main__":
    unittest.main()
