"""CPU projection tests. A simulated launch exercises cooperative tile ownership only."""
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import torch
import torch.nn.functional as F

from layer_streaming import Llama31DecodeExecutor, Qwen3DecodeExecutor, run_batch_work_item
from layer_streaming.attention.paged.dispatcher import PagedAttentionRegistry
from layer_streaming.batch_schedule import WorkItemMeta
from layer_streaming.dense_compute import capture_gemm_shapes, PACKED_LIVE_ROWS
from layer_streaming.dense_fusion import fusion_scope, NAMES
from layer_streaming.final_fusion import project_head, selected_input
from layer_streaming.kv import PagedKVRuntime, RaggedBatchKVCache
from layer_streaming.kv.kernel_backend import TorchPagedKVKernelBackend
from layer_streaming.kv_policy import KVPolicy
from layer_streaming.llama31 import MATRIX_ORDER, _rms_norm
from layer_streaming.mixed_runtime import _physical_linear_guard
from layer_streaming.projection_fusion import adjacent_weight, fused_projection
from layer_streaming.providers.base import PagedProviderBundle
from tests.test_practical_compute import executor, streamed_runtime
from tests.test_t05_tiny import model, _CPUGather


def slot(matrices):
    """Build a test transfer slot before measuring. Respect nonzero base offsets."""
    storage = torch.empty(8+sum(w.numel() for w in matrices), dtype=torch.bfloat16)
    offset, result = 8, []
    for w in matrices:
        t = storage.narrow(0, offset, w.numel()).view_as(w)
        t.copy_(w)
        result.append(t)
        offset += w.numel()
    return tuple(result)


class ProjectionUnit(TestCase):
    def test_grouped_shapes_one_linear_shared_storage_and_failure(self):
        x = torch.randn(1, 7, 16).bfloat16()
        for name, widths in (("qkv", (16,8,8)), ("gate_up",(24,24))):
            with self.subTest(name=name), fusion_scope((name,), (events := []).append):
                weights = slot([torch.randn(n,16) for n in widths])
                expected = [F.linear(x,w) for w in weights]
                with patch.object(F, "linear", wraps=F.linear) as leaf, \
                        patch.object(torch, "cat", side_effect=AssertionError("weight copy")):
                    outputs = fused_projection(name, x, weights, layer=1)
                leaf.assert_called_once()
                merged = leaf.call_args.args[1]
                self.assertEqual(merged.shape, (sum(widths), 16))
                self.assertEqual(merged.data_ptr(), weights[0].data_ptr())
                self.assertEqual(len({t.untyped_storage().data_ptr() for t in outputs}), 1)
                for actual, ref in zip(outputs, expected, strict=True):
                    torch.testing.assert_close(actual, ref, atol=0, rtol=0)
                self.assertEqual(events[0]["detail"]["weight_copy_bytes"], 0)
                self.assertEqual(events[0]["detail"]["storage_offsets"], tuple(w.storage_offset() for w in weights))
                with patch.object(F, "linear", side_effect=RuntimeError("rejected")) as op, self.assertRaises(RuntimeError):
                    fused_projection(name, x, weights, layer=1)
                op.assert_called_once()
                self.assertEqual(len(events), 1)
                with patch.object(F, "linear", side_effect=AssertionError("silent fallback")):
                    for bad in (weights[::-1], weights[:1]+weights[:1]+weights[2:],
                                (*weights[:-1], weights[-1].clone()), (*weights[:-1], weights[-1].float())):
                        with self.assertRaises(ValueError):
                            fused_projection(name, x, bad, layer=1)

    def test_reinterpretation_does_not_discard_view_semantics(self):
        x=torch.ones(1,1,16,dtype=torch.bfloat16)
        a,b=torch.ones(16,16,dtype=x.dtype).chunk(2)
        odd=torch.frombuffer(bytearray(513),dtype=x.dtype,count=256,offset=1).reshape(16,16)
        with fusion_scope(("gate_up",)), patch.object(F,"linear",side_effect=AssertionError("invalid view launched")):
            for pair in ((a,torch._neg_view(b)),(torch._neg_view(a),b),odd.chunk(2)):
                with self.assertRaises(ValueError):
                    fused_projection("gate_up",x,pair,layer=0)

    def test_bound_physical_shape_and_no_reordered_contract(self):
        names = ("q", "k", "v")
        x = torch.ones(1, 3, 8, dtype=torch.bfloat16)
        w = slot([torch.randn(n,8) for n in (8,4,4)])
        table = {k:NS(logical_shape=t.shape, compute_dtype="bfloat16", role="attention_"+k)
                 for k,t in zip(names,w)}
        shapes = {}
        guard = _physical_linear_guard(NS(weights=table), table, "decode", (3,), shapes)
        guard.grouped(names, x, w, adjacent_weight(w))
        self.assertEqual(shapes, {(3,16,8):1})
        for keys, weights, matrix in ((names, w, adjacent_weight(w).clone()),
                                      (names, w[::-1], adjacent_weight(w)),
                                      (names, w, torch._neg_view(adjacent_weight(w))),
                                      (("q","v","k"), w, adjacent_weight(w)),
                                      (("q","k","k"), w, adjacent_weight(w))):
            with self.assertRaises(ValueError):
                guard.grouped(keys, x, weights, matrix)
        self.assertEqual(shapes, {(3,16,8):1})

    def test_scope_and_granularity_fail_closed(self):
        ex = executor((0,2))
        ids = torch.arange(6)[None]
        with fusion_scope(["qkv"]):
            with self.assertRaisesRegex(ValueError, "packed_live_rows"):
                ex.begin(ids, output_positions=(2,5))
            ex.dense_compute_mode, ex.requestwise_linear = PACKED_LIVE_ROWS, False
            state = ex.begin(ids, output_positions=(2,5))
            with self.assertRaisesRegex(ValueError, "grouped"):
                ex(NS(operation="q_proj", layer_index=0), {}, state)
        with self.assertRaisesRegex(ValueError, "scope changed"):
            ex.finish(state)

    @patch.object(torch.cuda, "current_stream", return_value=object())
    @patch.object(torch.cuda, "stream", side_effect=lambda _: nullcontext())
    def test_final_norm_once_per_step_partial_tile_and_empty_selection(self, *_):
        for selected, positions in (((),()), ((0,2),(2,5))):
            ex = executor(selected)
            ex.dense_compute_mode, ex.requestwise_linear = PACKED_LIVE_ROWS, False
            ids = torch.arange(6)[None]
            reference = ex.finish(ex.begin(ids, output_positions=positions)).logits
            for streamed in (False, True):
                events, logits = [], []
                ex.logits_observer = logits.append
                ex.vocab_runtime = streamed_runtime(ex.resident["lm_head.weight"]) if streamed else None
                with self.subTest(selected=selected, streamed=streamed), fusion_scope(["final_head"], events.append), \
                        patch.object(F, "linear", wraps=F.linear) as leaf:
                    ex.finish(ex.begin(ids, output_positions=positions))
                if not selected:
                    leaf.assert_not_called()
                    self.assertEqual(events, [])
                    self.assertEqual(logits[0].shape, (1,0,13))
                    if streamed:
                        self.assertIsNone(ex.vocab_runtime.last_profile)
                    continue
                self.assertTrue(torch.equal(logits[0], reference))
                tiles = [(0,6),(6,12),(12,13)] if streamed else [(0,13)]
                self.assertEqual([e["operation"] for e in events], ["gather_rms"]+["linear"]*len(tiles))
                self.assertEqual([(e["detail"]["vocab_start"], e["detail"]["vocab_end"]) for e in events[1:]], tiles)
                self.assertEqual(leaf.call_count, len(tiles))
                self.assertEqual(len({call.args[0].data_ptr() for call in leaf.call_args_list}), 1)
                if streamed:
                    self.assertEqual(ex.vocab_runtime.last_profile["h2d_bytes"], 13*8*2)
                    self.assertEqual(ex.vocab_runtime.last_profile["chunk_count"], 7)


class CooperativeRouting(TestCase):
    """No CUDA evidence. Simulate only the device decision and single launch on CPU."""

    @patch.object(torch.cuda, "current_stream", return_value=object())
    @patch.object(torch.cuda, "stream", side_effect=lambda _: nullcontext())
    @patch("layer_streaming.final_fusion._cooperative_device", return_value=True)
    def test_resident_and_streamed_real_loop_with_cpu_launch_double(self, *_):
        for streamed in (False, True):
            for positions in ((2,5), None):
                ex = executor((0,2))
                ex.dense_compute_mode, ex.requestwise_linear = PACKED_LIVE_ROWS, False
                ex.return_full_logits = positions is None
                ids = torch.arange(6)[None]
                ref = ex.finish(ex.begin(ids, output_positions=positions)).logits
                if streamed:
                    ex.vocab_runtime = streamed_runtime(ex.resident["lm_head.weight"])
                events, logits, traces, shapes, tiles, launches = [], [], [], [], [], []
                ex.trace_callback = lambda stage, layer, x: traces.append((stage, x.clone(), len(launches)))
                ex.logits_observer = logits.append
                ex._diagnostic_head_projection = tiles.append

                def cpu_launch(hidden, index, scale, epsilon, out, w):
                    x = hidden if index is None else hidden.index_select(1, index)
                    out.copy_(_rms_norm(x, scale, epsilon))
                    launches.append(out)
                    return out[0] @ w.t()

                with self.subTest(streamed=streamed, positions=positions), fusion_scope(["final_head"], events.append), \
                        capture_gemm_shapes(shapes.append), patch.object(F, "linear", wraps=F.linear) as linear, \
                        patch("layer_streaming.fused_head_kernel.launch", side_effect=cpu_launch) as launch, \
                        patch("layer_streaming.fusion_math.selected_rms", side_effect=AssertionError("extra norm")):
                    ex.finish(ex.begin(ids, output_positions=positions))
                launch.assert_called_once()
                self.assertEqual(linear.call_count, 2 if streamed else 0)
                self.assertEqual([e["operation"] for e in events], ["norm_projection"]+["linear"]*linear.call_count)
                self.assertEqual([s.get("implementation") for s in shapes], ["cooperative"]+[None]*linear.call_count)
                self.assertEqual([s["vocab_start"] for s in shapes], [0,6,12] if streamed else [0])
                self.assertEqual([t["backend"] for t in tiles],
                                 ["cooperative"]+["torch_linear_packed_live_rows"]*linear.call_count)
                self.assertEqual(events[0]["detail"]["workspace_bytes"], launches[0].numel()*2)
                self.assertEqual(len(events[0]["inputs"]), 3 if positions is None else 4)
                for call in linear.call_args_list:
                    self.assertEqual(call.args[0].data_ptr(), launches[0].data_ptr())
                seen = [(x,n) for stage,x,n in traces if stage == "final_norm"]
                self.assertEqual(len(seen), 1)
                self.assertEqual(seen[0][1], 1)
                self.assertTrue(torch.equal(seen[0][0], launches[0]))
                self.assertTrue(torch.equal(logits[0], ref))
                if streamed:
                    self.assertEqual(ex.vocab_runtime.last_profile["h2d_bytes"], 13*8*2)
                    self.assertEqual(ex.vocab_runtime.last_profile["lm_head_backend"], "cooperative_first_tile")

    @patch("layer_streaming.final_fusion._cooperative_device", return_value=True)
    def test_claim_rejects_gaps_alias_swaps_and_retries_after_failure(self, _):
        h = torch.ones(1,3,8,dtype=torch.bfloat16)
        w = torch.ones(4,8,dtype=h.dtype)
        with fusion_scope(["final_head"], (events := []).append), \
                patch("layer_streaming.fused_head_kernel.launch", side_effect=RuntimeError("submission")) as launch, \
                patch.object(F, "linear", side_effect=AssertionError("silent fallback")):
            rows, _, work = selected_input(h, None, w[0], 1e-6, (1,2), (), 13)
            for x, start, storage, bound in ((rows[0],4,"streamed",work), (rows[0].clone(),0,"streamed",work),
                                            (rows[0],0,"resident",work), (rows[0],0,"streamed",None)):
                with self.assertRaises(ValueError):
                    project_head(x, w, storage=storage, start=start, work=bound)
            launch.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "submission"):
                project_head(rows[0], w, storage="streamed", start=0, work=work)
            with self.assertRaises(ValueError):
                project_head(rows[0], w, storage="streamed", start=0, work=work)
            with self.assertRaises(RuntimeError):
                work.verify()
            launch.assert_called_once()
            self.assertEqual(events, [])

    def test_changed_selection_fails_before_any_projection(self):
        ex = executor((0,2))
        ex.dense_compute_mode, ex.requestwise_linear = PACKED_LIVE_ROWS, False
        with fusion_scope(["final_head"]), patch.object(F, "linear", side_effect=AssertionError("wrong rows")):
            state = ex.begin(torch.arange(6)[None], output_positions=(2,5))
            state.output_positions[0] = 1
            with self.assertRaises(ValueError):
                ex.finish(state)
            state.output_positions = torch.tensor([2,5])
            with self.assertRaises(ValueError):
                ex.finish(state)

    def test_selection_owns_version_and_only_one_finish_in_inference_mode(self):
        ex = executor((0,2))
        ex.dense_compute_mode, ex.requestwise_linear = PACKED_LIVE_ROWS, False
        with fusion_scope(["final_head"]), torch.inference_mode():
            positions = torch.tensor([2,4,5,6])[::2]
            state = ex.begin(torch.arange(6)[None], output_positions=positions)
            self.assertTrue(state.output_positions.is_contiguous())
            self.assertNotEqual(positions.data_ptr(), state.output_positions.data_ptr())
            state.output_positions[0] = 2
            with self.assertRaisesRegex(ValueError, "changed scheduled"):
                ex.finish(state)
            state = ex.begin(torch.arange(6)[None], output_positions=positions)
            ex.finish(state)
            with self.assertRaisesRegex(ValueError, "already consumed"):
                ex.finish(state)


class _GroupedRuntime:
    device = torch.device("cpu")

    def __init__(self, ex, weights):
        self.units = []
        for layer in range(ex.config.num_hidden_layers):
            for group, members in (("qkv", MATRIX_ORDER[:3]), ("o_proj", ("o_proj",)),
                                   ("gate_up", MATRIX_ORDER[4:6]), ("down_proj", ("down_proj",))):
                keys = [ex._matrix_key(layer, op) for op in members]
                self.units.append((NS(layer_index=layer, operation=group), dict(zip(keys,slot([weights[k] for k in keys])))))

    def run(self, executor, state):
        for unit, weights in self.units:
            state = executor(unit, weights, state)
        return state


class TinyProjectionIntegration(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def run_arm(self, cls, cfg, weights, names):
        events, results, rotary_calls = [], [], []

        def cpu_append(cache, layer, q, k, v, rotary, positions):
            # Explicit test-only bridge to the CPU rotary oracle and real page writer.
            from layer_streaming.kv.rope_kv import cpu_rotary
            cos, sin = rotary(v, positions)
            qo, ko = cpu_rotary(q[0].transpose(0,1), k[0].transpose(0,1), cos, sin)
            qo, ko = (t.transpose(0,1)[None] for t in (qo,ko))
            cache.append_only(layer, ko, v)
            rotary_calls.append(layer)
            return qo, ko

        bridge = (patch("layer_streaming.kv.rope_kv.append_rotary", cpu_append)
                  if "rope_kv" in names else nullcontext())
        backend, registry = _CPUGather(True), PagedAttentionRegistry()
        registry.register(PagedProviderBundle(backend.name, backend, TorchPagedKVKernelBackend()))
        with fusion_scope(names, events.append), bridge, PagedKVRuntime(
                layer_count=2, num_query_heads=4, num_kv_heads=2, head_dim=8, page_count=12, page_size=16,
                dtype=torch.bfloat16, device="cpu", allow_reference=True, provider_registry=registry,
                policy=KVPolicy(attention_backend=backend.name), prefill_backend=backend.name) as kv, \
                cls(cfg, weights, kv_cache=kv, dense_compute_mode=PACKED_LIVE_ROWS, top_k=3) as ex:
            runtime = _GroupedRuntime(ex, weights)
            states = {i:kv.create_request(32,request_id=i) for i in (7,31,2)}
            for phase, owners, lens, selected in (("prefill",(7,31,2),(15,16,17),()),
                                                 ("prefill",(31,2,7),(1,1,1),(0,2)),
                                                 ("decode",(7,31),(1,1),(0,1))):
                events.clear()
                cache = ex.kv_cache = RaggedBatchKVCache(kv,[states[i] for i in owners])
                cache.use_sdpa_projection, cache.output_request_indices = True, selected
                meta = cache.work_item_meta = WorkItemMeta.capture(phase, cache.states, lens)
                pp = [range(a,a+n) for a,n in zip(meta.starts,lens)]
                tokens = [[(i+p)%64 for p in row] for i,row in zip(owners,pp)]
                logits, receipts, consumed, traces = [], [], [], {}
                ex.logits_observer = logits.append
                ex.set_weight_consumer_observer(lambda k,ids,n: consumed.append((k,ids,n)))
                ex.linear_trace_callback = lambda k,x,w,y: traces.update({k:y.clone()})
                with capture_gemm_shapes(receipts.append), patch.object(F,"linear",wraps=F.linear) as actual:
                    run_batch_work_item(ex, runtime, owners, tokens, pp)
                self.assertEqual([r["weight_shape"] for r in receipts],
                                 [tuple(c.args[1].shape) for c in actual.call_args_list])
                self.assertEqual(len(receipts), 2*(7-2*("qkv" in names)-("gate_up" in names))+bool(selected))
                expected = [(ex._matrix_key(layer,op),owners,sum(lens)) for layer in range(2) for op in MATRIX_ORDER]
                self.assertEqual(consumed, expected)
                self.assertEqual(list(traces), [c[0] for c in expected])
                for name in ("qkv","gate_up","silu_mul","residual_rms","final_head"):
                    count = {"residual_rms":3, "final_head":2*bool(selected)}.get(name,2)
                    self.assertEqual(sum(e["name"]==name for e in events), count if name in names else 0)
                results.append(logits[0].clone())
            self.assertEqual(rotary_calls, [0,1]*3 if "rope_kv" in names else [])
            for state in states.values():
                kv.release(state)
            self.assertEqual(kv.page_pool.allocated_pages, 0)
        return torch.cat(results, dim=1)

    def check_arms(self, modes):
        for cls in (Llama31DecodeExecutor, Qwen3DecodeExecutor):
            with torch.random.fork_rng(devices=[]), torch.inference_mode():
                torch.random.default_generator.manual_seed(619)
                cfg, weights = model(cls)
                reference = self.run_arm(cls,cfg,weights,())
                for names in modes:
                    with self.subTest(model=cls.__name__, names=names):
                        actual = self.run_arm(cls,cfg,weights,names)
                        torch.testing.assert_close(actual,reference,atol=.02,rtol=.015)

    def test_individual_and_combined(self):
        choices = tuple(k for k in NAMES if k != "rope_kv")
        self.check_arms([(k,) for k in choices] + [choices])

    def test_all_six_with_explicit_cpu_rotary_oracle(self):
        self.check_arms([NAMES])
