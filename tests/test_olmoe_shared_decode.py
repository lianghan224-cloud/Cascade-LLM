"""Synthetic OLMoE, CPU weights/torch paging and substituted CUDA Flash/stream.

Runs unchanged model executor, router, ExpertScheduler, shared batch scheduling
and work-item mapping. Not the stock checkpoint or a hardware qualification.
"""
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import OlmoeForCausalLM

from layer_streaming import ExecutionPolicy
from layer_streaming.batch_schedule_compat import bind_trusted_batch_schedule, registered_batch_capability
from layer_streaming.batch_scheduler import ContinuousBatchScheduler
from layer_streaming.chat import SamplingConfig
from layer_streaming.moe.hf_runtime import StreamingOlmoeSparseMoeBlock
from layer_streaming.moe.olmoe_engine import OlmoeAttentionExecutor, OlmoeStreamingEngine, _borrow_phased_manager, plan_olmoe_streaming
from layer_streaming.moe.runtime import ExpertScheduler
from tests.test_moe_adapter import tiny_olmoe_config
from tests.test_olmoe_public_batch import CPUExpertTransfer, FakeEvent, FakeStream
from tests.test_phased_compact_mha import cpu_manager, NATIVE


class Resident(dict):
    device = torch.device("cpu")


class CPUSharedDecode(unittest.TestCase):
    def test_late_join_pair_shares_weight_waves_natural_rows_match_solo(self):
        torch.manual_seed(393)
        config = tiny_olmoe_config(hidden_size=2048, num_hidden_layers=1, num_attention_heads=16,
                                   num_key_value_heads=16, vocab_size=99)
        reference = OlmoeForCausalLM(config).to(torch.bfloat16).eval()
        weights = Resident(reference.state_dict())
        side, plan, _ = plan_olmoe_streaming(config, ExecutionPolicy(vocab_chunk_bytes=4096),
            max_batch_tokens=64, max_context_tokens=64, expert_cache_bytes=0, pinned_budget_bytes=1<<30,
            gpu_budget_bytes=1<<30)
        p = ((2, 4, 6, 9, 10, 14, 17, 22, 25, 27, 29, 32, 36, 40, 41, 43), (3, 6, 11, 42))
        results = []
        for targets in ((1,), (2,), (1,2)):
            events, dense_loads, routes = [], [], []
            with torch.inference_mode(), ExitStack() as stack:
                mgr = stack.enter_context(cpu_manager())
                stream = FakeStream()
                stack.enter_context(patch.object(torch.cuda,"current_stream",return_value=stream))
                stack.enter_context(patch.object(torch.cuda,"stream",side_effect=lambda s:nullcontext()))
                stack.enter_context(patch.object(torch.cuda,"Event",side_effect=FakeEvent))
                stack.enter_context(patch.object(torch.cuda,"get_device_capability",return_value=(8,6)))
                stack.enter_context(patch("layer_streaming.attention.paged.dispatcher.detected_architecture",return_value="sm86"))
                stack.enter_context(patch("layer_streaming.attention.paged.native_flash_sdpa.NativeFlashSDPADecodeBackend.admit_stream"))
                sdpa = torch.nn.functional.scaled_dot_product_attention
                def dense_single(q,k,v,**kw):
                    return (sdpa(q,k,v,dropout_p=kw["dropout_p"],is_causal=kw["is_causal"],scale=kw["scale"]),)
                stack.enter_context(patch("layer_streaming.attention.paged.native_flash_sdpa.native_flash_op",
                                          return_value=dense_single))
                original_attend = mgr.attend
                def capture(*args,**kwargs):
                    value = original_attend(*args,**kwargs)
                    routes.append((tuple(s.request_id for s in args[0]), value.provider_metrics))
                    return value
                stack.enter_context(patch.object(mgr,"attend",side_effect=capture))

                def observe(logits):
                    state_ids = tuple(s.request_id for s in executor.kv_cache.states)
                    events.append((state_ids,logits[0].float().clone()))
                executor = stack.enter_context(OlmoeAttentionExecutor(config,weights,kv_cache=mgr,top_k=10,
                                                                    requestwise_linear=True,logits_observer=observe))
                engine = object.__new__(OlmoeStreamingEngine)
                engine.closed = False
                engine.device = weights.device
                engine.executor = executor
                engine.stack = ExitStack()
                engine._phased_manager = mgr
                engine.stack.enter_context(_borrow_phased_manager(mgr,engine))
                engine.max_work_item_requests = 2
                engine.max_work_item_tokens = 64
                engine.resident = weights
                class Runtime:
                    def run_units(self, ex, state, units):
                        for unit in units:
                            dense_loads.append((tuple(r.request_id for r in ex.kv_cache.states), unit.unit_id))
                            state = ex(unit,weights,state)
                        return state
                engine.runtime = Runtime()
                engine.attention_units = (tuple(plan.units),)
                transfer = CPUExpertTransfer(side.execution_plan, weights, max(
                    u.transfer_bytes for u in side.execution_plan.units if u.operation=="expert"), stream)
                engine.expert_transfer = transfer
                scheduler = ExpertScheduler(transfer,lambda key:side.expert_unit(key.layer_id,key.expert_id))
                rx = []
                def diag(layer,kind,val):
                    if kind=="expert_ids":
                        rx.append((tuple(s.request_id for s in executor.kv_cache.states), val.clone()))
                engine.blocks = (StreamingOlmoeSparseMoeBlock(SimpleNamespace(weight=weights[side.router_names_by_layer[0]]),
                    side.moe_config,0,scheduler,host_bridge=SimpleNamespace(copy=lambda t:tuple(t.flatten().tolist())),
                    diagnostic_callback=diag),)
                cap = registered_batch_capability(mgr)
                binding = bind_trusted_batch_schedule(mgr,executor,engine,capability=cap)
                sched = ContinuousBatchScheduler(mgr,executor,engine,max_active=2,max_batch_size=2,
                    prefill_chunk_tokens=64,max_context_tokens=64,schedule_binding=binding)
                stack.callback(sched.close)
                def submit(x):
                    sched.submit(x,p[x-1],SamplingConfig(top_k=1,max_new_tokens=5))
                submit(targets[0])
                sched.step()
                sched.step()
                if len(targets)==2:
                    submit(targets[1])
                loads_by_tick=[]
                while sched.active or sched.queued:
                    before=len(transfer.loads)
                    sched.step()
                    keys=transfer.loads[before:]
                    self.assertEqual(len(keys),len(set(keys)))  # one expert transfer, not one per request
                    loads_by_tick.append(keys)
                self.assertEqual(mgr.page_pool.allocated_pages,0)
                self.assertEqual(len(mgr.request_table),0)
                self.assertTrue(transfer.residency.quiescent())
                self.assertEqual(transfer._tickets,{})
                self.assertEqual(len(dense_loads),len(events)*len(plan.units))
                self.assertEqual(len(rx),len(events))
                rows={x:[] for x in targets}; experts={x:[] for x in targets}
                for (ids,logits),(router_ids,expert_ids) in zip(events,rx,strict=True):
                    self.assertEqual(ids,router_ids)
                    if len(ids)>1:
                        self.assertEqual(expert_ids.shape,(len(ids),config.num_experts_per_tok))
                    for j,x in enumerate(ids):
                        rows[x].append(logits[j]); experts[x].append(expert_ids[j] if len(ids)>1 else expert_ids[-1])
                results.append((rows,experts))
                if len(targets)==2:
                    pair=[r for ids,r in routes if len(ids)==2]
                    self.assertTrue(pair)
                    self.assertTrue(all(r["provider"]==NATIVE and r["attention_operator_calls"]==2
                                        and r["actual_attention_provider"]=="native_flash_sdpa_decode_mha" for r in pair))
            self.assertTrue(engine.closed)
            self.assertTrue(transfer.closed)
        together, router = results[-1]
        for i,(solo, experts) in enumerate(results[:-1],1):
            self.assertEqual(len(solo[i]),len(together[i]))
            for a,b,e,f in zip(solo[i],together[i],experts[i],router[i],strict=True):
                self.assertTrue(torch.equal(a,b))  # all raw model outputs, not just greedy/Top-K
                self.assertTrue(torch.equal(torch.argsort(a,descending=True,stable=True)[:10],
                                            torch.argsort(b,descending=True,stable=True)[:10]))
                self.assertTrue(torch.equal(e,f))
