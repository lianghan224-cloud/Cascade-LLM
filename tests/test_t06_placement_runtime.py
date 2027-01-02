"""Real Dense CPU math, byte arenas, producer and slot lifecycle.

CPU events only check program order. They cannot prove CUDA completion.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from layer_streaming import (BackendSelection, ExecutionPolicy, Llama31DecodeExecutor, LlamaModelAdapter,
                             PlacementMode, Qwen3DecodeExecutor, build_backend_phase_plan, run_batch_work_item)
from layer_streaming.attention.paged.dispatcher import PagedAttentionRegistry
from layer_streaming.batch_schedule import WorkItemMeta
from layer_streaming.dense_compute import PACKED_LIVE_ROWS, capture_gemm_shapes
from layer_streaming.dense_fusion import fusion_scope
from layer_streaming.kv import PagedKVRuntime, RaggedBatchKVCache
from layer_streaming.kv.kernel_backend import TorchPagedKVKernelBackend
from layer_streaming.kv_policy import KVPolicy
from layer_streaming.mixed_runtime import (MixedDtypeRuntime, MixedResidentDeviceArena,
                                           _QUARANTINED_WEIGHT_RUNTIMES)
from layer_streaming.multi_dtype_store import MultiDtypeWeightStore
from layer_streaming.placement import build_rank_transformer_placement
from layer_streaming.providers.base import PagedProviderBundle
from layer_streaming.qwen3 import Qwen3ModelAdapter
from tests.test_t05_tiny import _CPUGather, model


class CPUEvent:
    def __init__(self):
        self.producer = None

    def record(self, stream):
        self.producer = stream
        stream.actions.append(("record", self))

    def synchronize(self):
        if self.producer is None:
            raise AssertionError("unrecorded event")

    def query(self):
        return self.producer is not None


class CPUStream:
    def __init__(self):
        self.actions = []

    def wait_event(self, event):
        event.synchronize()
        self.actions.append(("wait", event))

    def synchronize(self):
        self.actions.append(("sync", None))


def _aligned_bytes(size):
    # Host allocations may be 64-byte aligned. Match the plan's required
    # absolute 256-byte address without weakening the real projection guard.
    raw = torch.empty(size + 255, dtype=torch.uint8)
    return raw.narrow(0, (-raw.data_ptr()) % 256, size)


def _cpu_storage(store):
    """Unpinned CPU substitutes for the allocations only."""
    for name, region in store.plan.regions.items():
        store.regions[name] = NS(base_tensor=torch.zeros(region.bytes//2, dtype=torch.bfloat16),
                                 bytes=region.bytes)
    store.staging_slots = [torch.zeros(store.plan.slot_bytes, dtype=torch.uint8) for _ in range(2)]
    store._executor = ThreadPoolExecutor(max_workers=2)


@contextmanager
def cpu_runtime(plan, weights, prefix, depth):
    # Keep production constructors CUDA-only. Exercise the real load routines,
    # two staging workers, bounded pipeline, serial path and consumer ledger.
    with ExitStack() as stack:
        with patch.object(MultiDtypeWeightStore, "_allocate", _cpu_storage):
            store = stack.enter_context(MultiDtypeWeightStore(plan))
        for name, spec in plan.weights.items():
            if spec.alias_of is None:
                store.view(name).copy_(weights[name])
        store.load_generation = 7
        placement = build_rank_transformer_placement(plan, prefix)
        resident = MixedResidentDeviceArena.__new__(MixedResidentDeviceArena)
        resident.plan, resident.store, resident.transformer_placement = plan, store, placement
        resident.device = torch.device("cpu")
        resident.arena = _aligned_bytes(placement.resident_arena_bytes)
        resident._load_on_stream(plan.resident + placement.resident_tensors, CPUStream())
        stack.enter_context(resident)
        r = MixedDtypeRuntime.__new__(MixedDtypeRuntime)
        r.plan, r.device, r.store, r.resident = plan, resident.device, store, resident
        r.slot_count, r.prefetch_depth, r.source_timeout_seconds, r.profile = 2, depth, 5, False
        r.transfer_slots = [_aligned_bytes(plan.slot_bytes) for _ in range(2)]
        r.workspace_slots = [torch.empty(plan.workspace_bytes, dtype=torch.uint8) for _ in range(2)]
        r.ready_events = [CPUEvent() for _ in plan.units]
        r.free_events = [CPUEvent() for _ in plan.units]
        r.coordinator, r.copy_stream, r.compute_stream = CPUStream(), CPUStream(), CPUStream()
        r.start_event, r.resident_done_event = CPUEvent(), CPUEvent() if prefix else None
        r._dequant_events, r._resident_compute_events = {}, {}
        r.transformer_placement = placement
        r.resident_units = tuple(u for u in plan.units if u.layer_id < prefix)
        r.streamed_units = tuple(u for u in plan.units if u.layer_id >= prefix)
        stack.enter_context(patch.object(torch.cuda, "device", lambda _:nullcontext()))
        stack.enter_context(patch.object(torch.cuda, "stream", lambda _:nullcontext()))
        r._start_pipeline()
        stack.enter_context(r)
        yield r


def make_plan(cls, cfg):
    adapter = LlamaModelAdapter() if cls is Llama31DecodeExecutor else Qwen3ModelAdapter()
    return adapter.build_execution_plan(cfg, ExecutionPolicy(
        vocab_chunk_bytes=4096, embedding_mode=PlacementMode.RESIDENT,
        lm_head_mode=PlacementMode.RESIDENT, linear_backend="bf16_linear"))


class PlacementExecution(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def _run(self, cls, cfg, plan, weights, prefix, depth, names, *, requestwise=False):
        backend, registry = _CPUGather(True), PagedAttentionRegistry()
        registry.register(PagedProviderBundle(backend.name, backend, TorchPagedKVKernelBackend()))
        evidence, logits, trace = [], [], []
        with cpu_runtime(plan, weights, prefix, depth) as rt, torch.inference_mode(), \
                fusion_scope(names), PagedKVRuntime(
                    layer_count=2, num_query_heads=4, num_kv_heads=2, head_dim=8, page_count=12,
                    page_size=16, dtype=torch.bfloat16, device="cpu", allow_reference=True,
                    provider_registry=registry, policy=KVPolicy(attention_backend=backend.name),
                    prefill_backend=backend.name) as kv, \
                cls(cfg, rt.resident, kv_cache=kv, requestwise_linear=requestwise,
                    dense_compute_mode=None if requestwise else PACKED_LIVE_ROWS,
                    top_k=3, logits_observer=logits.append) as ex:
            rt.enable_transfer_capture(True, sink=evidence.append)
            rt.configure_backend_phase_plan(build_backend_phase_plan(
                plan, BackendSelection("bf16_linear","bf16_linear"), device="cpu",
                prefill_m_values=(1,32), prefill_m_limit=32, decode_widths=(1,2),
                requestwise_linear=requestwise))
            receipt = rt.resident.load_receipt
            self.assertEqual(receipt["commands"], len(plan.resident)+7*prefix)
            self.assertEqual(receipt["transformer_commands"], 7*prefix)
            self.assertEqual(receipt["transformer_bytes"], rt.transformer_placement.resident_weight_bytes)
            self.assertEqual(receipt["arena_bytes"], rt.resident.nbytes)
            self.assertEqual(receipt["store_generation"], 7)
            self.assertEqual(rt.stats["device_transfer_slots_bytes"], 2*plan.slot_bytes)
            states = {i:kv.create_request(32,request_id=i) for i in (7,31)}

            def check_operand(key, x, w, y):
                # Read while the slot is still owned. Never retain a borrowed weight view.
                self.assertTrue(torch.equal(w.view(torch.uint8), weights[key].view(torch.uint8)))
                self.assertEqual(w.stride(), weights[key].stride())
                trace.append((key, tuple(x.shape), y.clone()))

            ex.linear_trace_callback = check_operand
            for tick, (phase, owners, lengths) in enumerate((
                    ("prefill",(7,31),(15,17)), ("decode",(31,7),(1,1)))):
                cache = ex.kv_cache = RaggedBatchKVCache(kv, [states[i] for i in owners])
                cache.use_sdpa_projection, cache.output_request_indices = True, (0,1)
                meta = cache.work_item_meta = WorkItemMeta.capture(phase, cache.states, lengths)
                positions = [range(a,a+n) for a,n in zip(meta.starts,lengths)]
                ids = [[(i+p)%64 for p in pp] for i,pp in zip(owners,positions)]
                shapes = []
                with capture_gemm_shapes(shapes.append):
                    run_batch_work_item(ex, rt, owners, ids, positions)
                self.assertEqual(len(shapes), (2*(4 if names else 7)+1)*(2 if requestwise else 1))
                self.assertEqual(rt.last_profile["phase_backend"], "bf16_linear")
                self.assertEqual(rt.last_profile["backend_phase"], phase)
                actual = sorted((s["m"],s["n"],s["k"]) for s in shapes if s["layer"] is not None)
                reported = sorted((s["m"],s["n"],s["k"]) for s in rt.last_profile["physical_linear_shapes"]
                                  for _ in range(s["calls"]))
                self.assertEqual(reported,actual)
                self.assertEqual(len(trace), (tick+1)*14)
                row = evidence[-1]
                self.assertEqual(row["phase"], phase)
                self.assertEqual(row["store_generation"], 7)
                self.assertEqual(row["request_ids"], owners)
                self.assertEqual(row["commands"], len(rt.streamed_units))
                self.assertEqual(row["payload_bytes"], sum(u.transfer_bytes for u in rt.streamed_units))
                self.assertEqual(rt.last_profile["staging_copy_count"], len(rt.streamed_units))
                self.assertEqual(row["resident_units"], tuple(u.unit_id for u in rt.resident_units))
                if prefix:
                    self.assertEqual(row["resident_completion"], dict(device="cpu", event_complete=True,
                        ordered_by="last_streamed_event" if rt.streamed_units else "resident_event"))
                all_entries = row.get("resident_entries", []) + row["entries"]
                self.assertEqual([e["unit"] for e in all_entries], [u.unit_id for u in plan.units])
                for e,u in zip(all_entries,plan.units):
                    uses = ([((rid,),n) for rid,n in zip(owners,lengths)] if requestwise else [(owners,sum(lengths))])
                    self.assertEqual(e["consumers"], {t.weight_name:uses for t in u.tensors})
                    for shard,t in zip(e["shards"],u.tensors,strict=True):
                        offset = (rt.resident._placements[t.weight_name].device_offset
                                  if u.layer_id < prefix else t.device_offset)
                        self.assertEqual(shard,(t.weight_name,t.storage_region,t.host_offset,t.storage_bytes,offset))
                self.assertEqual(rt.transfer_stats()["owned_transfer_slots_live"], 0)
                self.assertEqual(rt.coordinator.actions[-2:], [
                    ("wait", rt.free_events[len(rt.streamed_units)-1] if rt.streamed_units else rt.resident_done_event),
                    ("sync", None)])
                if rt.streamed_units:
                    self.assertEqual({e["slot"] for e in row["entries"]}, {0,1} if depth else {0})
                    self.assertIn(("wait", rt.free_events[0]), rt.copy_stream.actions)
                    self.assertIn(("wait", rt.ready_events[0]), rt.compute_stream.actions)
                else:
                    self.assertEqual(rt.pipeline._job_counter, 0)
            self.assertEqual(len(evidence), 2)
            self.assertEqual(rt.transfer_stats()["cumulative_completed_copy_commands"], 2*len(rt.streamed_units))
            for state in states.values():
                kv.release(state)
        return logits, trace

    def test_same_shape_projection_bytes_and_logits(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(612)
            for cls in (Llama31DecodeExecutor, Qwen3DecodeExecutor):
                cfg, weights = model(cls)
                plan = make_plan(cls, cfg)
                for names in ((), ("qkv","gate_up")):
                    ref, steps = self._run(cls,cfg,plan,weights,0,2,names)
                    for n,d in ((0,0),(1,0),(1,2),(2,0),(2,2)):
                        with self.subTest(model=cls.__name__,prefix=n,depth=d,fused=bool(names)):
                            actual, trace = self._run(cls,cfg,plan,weights,n,d,names)
                            for x,y in zip(actual,ref,strict=True):
                                self.assertTrue(torch.equal(x.view(torch.uint8), y.view(torch.uint8)))
                            for x,y in zip(trace,steps,strict=True):
                                self.assertEqual(x[:2],y[:2])
                                self.assertTrue(torch.equal(x[2].view(torch.uint8),y[2].view(torch.uint8)))

    def test_requestwise_control_matches_prefetched_prefix(self):
        cls = Llama31DecodeExecutor
        cfg, weights = model(cls)
        p = make_plan(cls,cfg)
        a, _ = self._run(cls,cfg,p,weights,0,0,(),requestwise=True)
        b, _ = self._run(cls,cfg,p,weights,1,2,(),requestwise=True)
        for x,y in zip(a,b,strict=True):
            self.assertTrue(torch.equal(x.view(torch.uint8), y.view(torch.uint8)))

    def test_stale_reordered_and_wrong_slot_fail(self):
        cfg, weights = model(Llama31DecodeExecutor)
        p = make_plan(Llama31DecodeExecutor,cfg)
        with cpu_runtime(p,weights,1,2) as rt:
            for seq in ((replace(p.units[0]),),p.units[::-1],(p.units[0],p.units[0])):
                with self.assertRaisesRegex(ValueError,"unique planned"):
                    rt.run_units(None,None,units=seq)
            old = rt.streamed_units
            rt.streamed_units = old[::-1]
            with self.assertRaisesRegex(RuntimeError,"placement changed"):
                rt.run(None,None)
            rt.streamed_units = old
            q,k,v = (t.weight_name for t in p.units[0].tensors)
            rt.resident.views[k] = rt.resident.views[v]
            with self.assertRaisesRegex(ValueError,"arena offset"):
                rt.resident.raw_views(p.units[0])
            rt.store.load_generation += 1
            with self.assertRaisesRegex(RuntimeError,"weight store changed"):
                rt.run(None,None)
            self.assertEqual(rt.transfer_stats()["completed_work_items"],0)

    def test_drain_failure_or_generation_change_cannot_publish_a_work_item(self):
        cfg, weights = model(Llama31DecodeExecutor)
        p = make_plan(Llama31DecodeExecutor,cfg)
        for fault in ("generation", "completion"):
            with self.subTest(fault=fault), cpu_runtime(p,weights,2,2) as rt:
                rt.enable_transfer_capture(True)
                if fault == "completion":
                    rt.resident_done_event.query = lambda:False
                def consume(unit, views, state):
                    if fault == "generation" and unit is rt.resident_units[-1]:
                        rt.store.load_generation += 1
                    return state
                with self.assertRaisesRegex(RuntimeError, "weight store changed|unproved resident"):
                    rt.run(consume,None)
                self.assertIsNone(rt.transfer_stats()["last_work_item"])
                self.assertTrue(rt.transfer_stats()["failed_or_quarantined"])

    def test_failed_load_keeps_storage_until_the_last_copy_retires(self):
        cfg, weights = model(Llama31DecodeExecutor)
        p = make_plan(Llama31DecodeExecutor,cfg)
        with cpu_runtime(p,weights,1,0) as rt:
            arena = rt.resident
            entries = p.resident + arena.transformer_placement.resident_tensors
            stream = CPUStream()
            bad = (*entries[:-1], replace(entries[-1], host_offset=0))
            with self.assertRaisesRegex(ValueError, "resident source"):
                arena._load_on_stream(bad,stream)
            self.assertEqual(stream.actions,[("sync",None)])
            with patch.object(stream, "synchronize", side_effect=RuntimeError("unknown completion")):
                with self.assertRaisesRegex(RuntimeError, "quarantined"):
                    arena._load_on_stream(entries,stream)
                self.assertIs(_QUARANTINED_WEIGHT_RUNTIMES[id(arena)][1], arena.arena)
                with self.assertRaises(RuntimeError):
                    arena.close()
                self.assertIsNotNone(arena.arena)
            arena.close()
            self.assertNotIn(id(arena), _QUARANTINED_WEIGHT_RUNTIMES)

    def test_consumer_exception_isolated_until_close(self):
        cfg, weights = model(Llama31DecodeExecutor)
        p = make_plan(Llama31DecodeExecutor,cfg)
        for prefix, depth, fail_layer in ((1,0,0),(1,0,1),(1,2,1),(2,2,1)):
            with self.subTest(prefix=prefix,depth=depth,layer=fail_layer), cpu_runtime(p,weights,prefix,depth) as rt:
                def fail(unit, views, state):
                    if unit.layer_id == fail_layer:
                        raise RuntimeError("injected cancellation")
                    return state
                with self.assertRaisesRegex(RuntimeError,"injected cancellation"):
                    rt.run(fail,None)
                with self.assertRaisesRegex(RuntimeError,"quarantined"):
                    rt.run(fail,None)
                self.assertEqual(rt.transfer_stats()["completed_work_items"],0)
                self.assertTrue(rt.transfer_stats()["failed_or_quarantined"])
            self.assertTrue(rt._closed)
            self.assertFalse(rt.transfer_slots)
            self.assertFalse(rt.store.regions)
