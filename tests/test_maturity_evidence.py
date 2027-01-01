"""Offline evidence contracts only. No live device identity or timing is issued here."""
from copy import deepcopy
import unittest

import torch

from tools.d3_capture import diagnostic_profiler, physical_witness
from tools.release_d2_routes import (
    PREFILL, SDPA, SDPA_OP, VARLEN_OP, validate_routes, validate_sdpa_operands,
)
from tools.practical_score import check_practical_reference
from tools import practical_bench as bench
from tests.test_paired_timings import burst


def fixtures():
    # The CUDA-looking *parser* fields are intentionally synthetic, as in test_release_d2.
    ids = [1, 2, 3]
    owners = ["x", "y", "z"]
    calls, events = [], []
    op = "aten::_scaled_dot_product_flash_attention"
    for tick, phase in enumerate(("prefill", "decode"), 1):
        p = PREFILL if phase == "prefill" else SDPA
        lengths = [3, 2, 5]
        pos = [list(range(n)) for n in lengths] if tick == 1 else [[n] for n in lengths]
        calls.append(dict(tick=tick, phase=phase, owners=owners, request_ids=ids,
                          active=[[name, i, i, tick] for i, name in enumerate(owners, 1)],
                          gens=[[i, tick] for i in ids], positions=pos, ids=deepcopy(pos)))
        label = "configured_prefill" if tick == 1 else "native_decode"
        binding = [SDPA,p,label,False,"cuda_event",p,p,phase,3,"requestwise_gather_sdpa",SDPA_OP,1,3]
        for layer in range(2):
            operands, leaves = [], []
            for rid, positions in zip(ids, pos):
                q, s = len(positions), positions[-1]+1
                shape = [[1, 6, n, 16] for n in (q,s,s)]
                operands.append(dict(layer=layer, owners=[rid], leaf="gather", qkv=shape))
                leaves.append(dict(layer=layer, op=op, shapes=deepcopy(shape), sdpa_input=deepcopy(shape)))
            events.append(dict(tick=tick, layer=layer, completion_fence_id=f"unit-{tick}-{layer}",
                               binding=binding.copy(), ops={op:3}, cuda_event_observed=True,
                               event_class="torch.cuda.streams.Event", status="completed", fallback=False,
                               unresolved_error=False, engine_invoked=True, route_result="engine_returned",
                               execution_path="paged_dispatcher", request_ids=ids, engine=p,
                               dispatcher_backend=p, dispatcher_selected=p, operands=operands, leaf_events=leaves,
                               workload="full_prefill" if tick == 1 else "decode"))
    return calls, events


class Evidence(unittest.TestCase):
    def test_scratch_span_check_keeps_tail_alias_and_stable_route_accounting(self):
        from layer_streaming.kv.slot_mapping import validate_disjoint_pools
        from layer_streaming.kv import PagedKVRuntime
        arena=torch.zeros(48)
        key,value,*reads=arena.split(8)
        validate_disjoint_pools(key,value,*reads)
        for overlapped in (key[-1:],value[1::2],arena[7:9]):
            with self.assertRaisesRegex(ValueError,"overlap"):
                validate_disjoint_pools(key,value,*reads,overlapped)
        with PagedKVRuntime(layer_count=1,num_query_heads=4,num_kv_heads=2,head_dim=8,
                            page_count=8,page_size=16,device="cpu",allow_reference=True) as runtime:
            route=runtime.dispatcher
            for reason in ("z",None,"a",None):
                route.last_decision=dict(requested="reference_paged_exact",workload="decode",
                    is_reference=True,attention_backend="fixture",fallback_reason=reason)
                route._record_decision()
            report=route.routing_summary()
            self.assertEqual(report["total_calls"],4)
            self.assertEqual(report["reference_fallback_calls"],2)
            self.assertEqual([(r["fallback_reason"],r["count"]) for r in report["decisions"]],
                             [(None,2),("a",1),("z",1)])
            self.assertEqual(route.routing_summary(),report)

    def test_equivalent_name_cannot_enable_unimplemented_projection_bias(self):
        from types import SimpleNamespace
        from transformers import LlamaConfig
        from layer_streaming.llama31 import Llama31DecodeExecutor
        for flag in ("attention_bias", "mlp_bias"):
            config = LlamaConfig(hidden_size=32, num_attention_heads=4, num_key_value_heads=2,
                                 num_hidden_layers=2, vocab_size=32, intermediate_size=64, **{flag:True})
            config.model_type = "claimed_dense"
            with self.assertRaisesRegex(ValueError, "bias"):
                Llama31DecodeExecutor(config, None, kv_cache=SimpleNamespace())

    def test_no_page_copy_without_store_bounds(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from layer_streaming.kv.kernel_backend import TorchPagedKVKernelBackend
        backend = TorchPagedKVKernelBackend()
        for fields in ({}, {"page_size":3}, {"page_count":4}, {"page_count":True,"page_size":3},
                       {"page_count":4,"page_size":3.0}):
            store = SimpleNamespace(**fields, copy_page=Mock())
            with self.assertRaisesRegex(ValueError, "actual store"):
                backend.copy_pages(store, (0,), (1,), (1,))
            store.copy_page.assert_not_called()
        store = SimpleNamespace(page_count=4, page_size=3, copy_page=Mock())
        backend.copy_pages(store, (0,), (3,), (3,))
        store.copy_page.assert_called_once_with(0, 3, 3)

    def test_explicit_six_head_n3_prefill_and_decode_receipts(self):
        calls, events = fixtures()
        proof = validate_sdpa_operands(calls, events, 2, (6,2,16))
        for phase in ("prefill", "decode"):
            self.assertEqual(proof[phase], dict(physical_width=1, operator_calls=6, max_scheduled_requests=3))
        with self.assertRaises(ValueError):
            validate_routes(calls, events, 2)
        with self.assertRaises(ValueError):
            validate_routes(calls, events, 2, provider=bench.OLD)
        with self.assertRaises(ValueError):
            validate_sdpa_operands(calls, events[:-1], 2, (6,2,16))

    def test_unbound_and_spliced_dispatch_refused(self):
        for mutate in (
            lambda e: e["binding"].__setitem__(slice(9,None), [None]*4),
            lambda e: e["binding"].__setitem__(slice(11,None), [3,1]),
            lambda e: e["binding"].__setitem__(11, True),
            lambda e: e["binding"].__setitem__(3, 0),
            lambda e: e.update(layer=False),
            lambda e: e["operands"].reverse(),
            lambda e: e["operands"][0]["qkv"][1].__setitem__(2, 99),
            lambda e: e["leaf_events"][0].pop("sdpa_input"),
            lambda e: e["leaf_events"][0]["shapes"][0].__setitem__(0, True),
            lambda e: e["leaf_events"][0].update(layer=1),
            lambda e: e["leaf_events"][0].update(op=VARLEN_OP),
            lambda e: e.update(ops={VARLEN_OP:3}),
            lambda e: e.update(fallback=True),
            lambda e: e.update(completion_fence_id="unit-1-1"),
        ):
            for idx in (0,2):
                with self.subTest(idx=idx, mutation=mutate.__code__.co_firstlineno):
                    calls, events = fixtures()
                    mutate(events[idx])
                    with self.assertRaises(ValueError):
                        validate_sdpa_operands(calls, events, 2, (6,2,16))

    def test_cpu_service_worker_collects_without_initializing_kineto(self):
        from concurrent.futures import ThreadPoolExecutor
        import torch
        def trace():
            x = torch.randn(1,2,7,8)
            with diagnostic_profiler("cpu") as prof:
                with torch.autograd.profiler.record_function("cascade.d3.layer.0"):
                    torch.nn.functional.scaled_dot_product_attention(x,x,x,is_causal=True)
                    torch.nn.functional.linear(x,torch.ones(8,8))
            return type(prof).__module__,[(e.name,e.cpu_parent.name if e.cpu_parent else None)
                                          for e in prof.function_events]
        with ThreadPoolExecutor(max_workers=1) as pool:
            module,events = pool.submit(trace).result(timeout=10)
        self.assertEqual(module,"torch.autograd.profiler_legacy")
        self.assertIn(("aten::scaled_dot_product_attention","cascade.d3.layer.0"),events)
        self.assertIn("aten::mm",[k for k,_ in events])

    def test_real_host_profiler_keeps_sdpa_parent_shapes(self):
        # A strided last axis forces a CPU math execution. This exercises the
        # same host dispatcher observation used inside a single D2 layer.
        q = torch.ones(1,4,1,32,dtype=torch.bfloat16)[...,::2]
        k = torch.ones(1,4,5,32,dtype=q.dtype)[...,::2]
        with diagnostic_profiler("cuda") as profiler:
            with torch.autograd.profiler.record_function("cascade.d3.layer.1"):
                torch.nn.functional.scaled_dot_product_attention(q,k,k)
        leaves = [item for e in profiler.function_events
                  if (item := physical_witness(e, profiler.function_events, {})) is not None]
        self.assertEqual(len(leaves), 1)
        self.assertEqual(leaves[0]["op"], "aten::_scaled_dot_product_attention_math")
        self.assertEqual(leaves[0]["shapes"], [[1,4,1,16], [1,4,5,16], [1,4,5,16]])
        self.assertEqual(leaves[0]["sdpa_input"], leaves[0]["shapes"])

    def test_legacy_hf_not_a_practical_reference(self):
        with self.assertRaisesRegex(ValueError, "wrong practical HF"):
            check_practical_reference({"identity":{"source":{}, "argv_schema":"native_varlen_ragged_v1"}})

    def test_timing_profile_and_populated_prefill_cannot_be_swapped(self):
        ident = dict(layer_count=1, requests=[dict(input_ids=[2,3])])
        for route in (bench.NEW, bench.OLD):
            trial = burst(route, 1)
            bench.validate_trial(trial, ident, route)
            trial["observed_work"]["sdpa_physical_width"] = 3
            with self.assertRaises(ValueError):
                bench.validate_trial(trial, ident, route)
            trial["observed_work"]["sdpa_physical_width"] = 1
            other = burst(bench.NEW if route == bench.OLD else bench.OLD, 1)
            trial["route_counter"]["rows"][0][9:13] = other["route_counter"]["rows"][0][9:13]
            with self.assertRaises(ValueError):
                bench.validate_trial(trial, ident, route)
