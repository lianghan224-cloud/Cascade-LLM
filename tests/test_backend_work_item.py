"""CPU end-to-end witnesses for phase provenance and physical GEMM qualification."""
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import torch

from layer_streaming import BackendSelection, ExecutionPolicy, LlamaModelAdapter, build_backend_phase_plan
from layer_streaming.attention.paged.routing import classify_paged_workload
from layer_streaming.batch_schedule import WorkItemMeta
from layer_streaming.kv.api import RequestKVCacheV1
from layer_streaming.kv.ragged_api import RaggedBatchKVCache
from layer_streaming.mixed_runtime import MixedDtypeRuntime
from tests.test_plan import tiny_config


def make_plan(**kw):
    ep = LlamaModelAdapter().build_execution_plan(tiny_config(), ExecutionPolicy(vocab_chunk_bytes=4096))
    opts = dict(prefill_m_values=(1, 8), decode_widths=(1, 2, 4), prefill_m_limit=8)
    opts.update(kw)
    return build_backend_phase_plan(ep, BackendSelection("bf16_linear", "bf16_linear"), **opts)


def state(i, n):
    return NS(request_id=i, sequence_length=n, pending_append=None, version=3)


class BackendWorkItemTest(TestCase):
    def test_one_token_prompt_and_decode_widths_share_phase_not_m(self):
        plan = make_plan()
        for phase, starts in (("prefill", (0,)), ("decode", (2,)), ("decode", (2, 4)),
                              ("decode", (2, 3, 4, 5))):
            with self.subTest(phase=phase, starts=starts):
                states = tuple(state(i, n) for i, n in enumerate(starts))
                q = (1,) * len(states)
                meta = WorkItemMeta.capture(phase, states, q, tuple((n,) for n in starts))
                cache = RaggedBatchKVCache(NS(), states)
                cache.work_item_meta = meta
                cache.set_work_item(q)
                got = MixedDtypeRuntime._work_for_state(NS(kv_cache=cache), NS(hidden_states=torch.ones(1, sum(q), 4)))
                workload = classify_paged_workload(NS(host_query_lengths=q, host_sequence_lengths=meta.sequence_lengths), got.phase)
                self.assertEqual(workload.capability_phase, phase)
                self.assertEqual(plan.check_item(got, False), (len(starts),))

    def test_stale_generation_reordered_rows_and_wrong_positions_refused(self):
        r = (state(4, 7), state(5, 8))
        meta = WorkItemMeta.capture("decode", r, (1, 1), ((7,), (8,)))
        for rows in (r[::-1], (state(4, 7), r[1])):
            with self.assertRaisesRegex(ValueError, "stale"):
                meta.check_live(rows)
        r[0].version += 1
        with self.assertRaisesRegex(ValueError, "stale"): meta.check_live(r)
        for wrong in (((8,), (7,)), ((7,),), ((7,), (True,))):
            with self.assertRaisesRegex(ValueError, "position"):
                meta.check_positions(wrong)
        with self.assertRaisesRegex(ValueError, "nonempty history"):
            WorkItemMeta.capture("decode", (state(1, 0),), (1,))

    def test_width_shape_and_packing_are_separately_gated(self):
        row, packed = make_plan(requestwise_linear=True), make_plan()
        for width in (2, 4):
            states = tuple(state(i, 7) for i in range(width))
            meta = WorkItemMeta.capture("decode", states, (1,) * width)
            self.assertEqual(row.check_item(meta, True), (1,) * width)
            self.assertEqual(packed.check_item(meta, False), (width,))
            with self.assertRaisesRegex(ValueError, "packing"):
                row.check_item(meta, False)
        b3 = WorkItemMeta.capture("decode", tuple(state(i, 4) for i in range(3)), (1,1,1))
        with self.assertRaisesRegex(ValueError, "width 3"): row.check_item(b3, True)
        with self.assertRaisesRegex(ValueError, "M"):
            row.check_item(WorkItemMeta.capture("prefill", (state(4, 0),), (9,)), False)
        prefix = WorkItemMeta.capture("prefill", (state(4, 0),), (5,))
        self.assertEqual(row.check_item(prefix, False), (5,))
        with patch("layer_streaming.backend_capability.capability_for_backend",
                   return_value=NS(unsupported_reason=lambda *a, **k: "not at M5")):
            with self.assertRaisesRegex(ValueError, "not at M5"):
                row.check_item(prefix, False)

    def test_suffix_one_token_does_not_use_decode_and_appends_correctly(self):
        from unittest.mock import Mock
        r = state(1, 4)
        rt = Mock()
        rt.num_query_heads = rt.num_kv_heads = rt.head_dim = 1
        cache = RaggedBatchKVCache(rt, (r,))
        meta = WorkItemMeta.capture("prefill", (r,), (1,), ((4,),))
        cache.work_item_meta = meta
        cache.set_work_item((1,))
        x = torch.ones(1,1,1,1)
        cache.append_only(0,x,x)
        rt.attend.return_value = NS(output=torch.ones(1,1,1))
        cache.attend(0,x,position_ids=torch.tensor([[4]]))
        self.assertEqual(rt.attend.call_args.kwargs["phase"], "prefill")
        self.assertEqual(classify_paged_workload(NS(host_query_lengths=(1,),host_sequence_lengths=(5,)),
                                                 rt.attend.call_args.kwargs["phase"]).value, "short_suffix")

    def test_missing_packed_metadata_refuses_not_shape_inference(self):
        cache = RaggedBatchKVCache(NS(), (state(0, 4),state(1, 3)))
        cache.set_work_item((1,1))
        with self.assertRaisesRegex(ValueError, "scheduled work item"):
            MixedDtypeRuntime._work_for_state(NS(kv_cache=cache), NS(hidden_states=torch.ones(1,2,4)))

    def test_real_tiny_dense_scheduler_splits_mixed_and_b3_matches_hf_greedy(self):
        """Real CPU BF16 projected weights and paged attention, no fake GPU."""
        from transformers import LlamaConfig, LlamaForCausalLM
        from layer_streaming import Llama31DecodeExecutor
        from layer_streaming.batch_scheduler import ContinuousBatchScheduler
        from layer_streaming.chat import SamplingConfig
        from layer_streaming.kv import PagedKVRuntime
        from layer_streaming.mixed_runtime import _physical_linear_guard

        torch.manual_seed(23)
        cfg = LlamaConfig(hidden_size=16, intermediate_size=32, num_attention_heads=4, num_key_value_heads=2,
                          num_hidden_layers=1, vocab_size=32, max_position_embeddings=64)
        ref = LlamaForCausalLM(cfg).to(torch.bfloat16).eval()
        class Weights(dict):
            device = torch.device("cpu")
        weights = Weights(ref.state_dict())
        ep = LlamaModelAdapter().build_execution_plan(cfg, ExecutionPolicy(vocab_chunk_bytes=4096))
        for rowwise in (False, True):
            steps = []
            sc = build_backend_phase_plan(ep, BackendSelection("bf16_linear","bf16_linear"), prefill_m_values=(1,8),
                                          prefill_m_limit=8, decode_widths=(1,2,4), requestwise_linear=rowwise)
            class CPURuntime:
                device = torch.device("cpu")
                backend_phase_plan = sc
                def run(self, ex, s):
                    meta = MixedDtypeRuntime._work_for_state(ex, s)
                    shapes = {}
                    ex.set_linear_contract(_physical_linear_guard(ep, sc.backends_for_phase(meta.phase),
                                            meta.phase, sc.check_item(meta, rowwise), shapes))
                    try:
                        for unit in ep.units:
                            s = ex(unit, weights, s)
                    finally:
                        ex.set_linear_contract(None)
                    steps.append((meta, shapes))
                    return s
            with PagedKVRuntime(layer_count=1, num_query_heads=4, num_kv_heads=2, head_dim=4,
                                page_count=32,page_size=16,dtype=torch.bfloat16,device="cpu",
                                allow_reference=True) as kv, torch.inference_mode():
                ex = Llama31DecodeExecutor(cfg,weights,kv_cache=kv,top_k=3,requestwise_linear=rowwise)
                sched = ContinuousBatchScheduler(kv,ex,CPURuntime(),max_active=4,max_batch_size=4,
                                                prefill_chunk_tokens=2)
                prompts = ((1,), (2,3,4), (5,))
                histories = {i:list(p) for i,p in enumerate(prompts)}
                for i,p in enumerate(prompts):
                    sched.submit(i,p,SamplingConfig(top_k=1,max_new_tokens=3))
                while sched.active or sched.queued:
                    out = sched.step()
                    for i,tok in out.items():
                        if tok is None: continue
                        predicted = int(ref(torch.tensor([histories[i]])).logits[0,-1].argmax())
                        self.assertEqual(tok, predicted)
                        histories[i].append(tok)
                first_steps = list(steps)
                # Actual width four: a new equal-prompt wave after the ragged B3 cohort.
                steps.clear()
                for i in range(10,14):
                    sched.submit(i,(1,),SamplingConfig(top_k=1,max_new_tokens=2))
                while sched.active or sched.queued:
                    sched.step()
                full = [(m, sh) for m, sh in steps if m.phase == "decode" and m.width == 4]
                self.assertEqual(len(full),1)
                self.assertEqual({m for m,n,k in full[0][1]}, {1 if rowwise else 4})
                self.assertEqual(sum(full[0][1].values()), 7 * (4 if rowwise else 1))
                steps = first_steps
                sched.close()
                self.assertEqual(kv.page_pool.allocated_pages,0)
                self.assertEqual([len(histories[i])-len(p) for i,p in enumerate(prompts)], [3,3,3])
                self.assertTrue(any(meta.phase=="prefill" and 2 in meta.starts and 1 in meta.query_lengths
                                    for meta,_ in steps))
                batched = [(meta,shapes) for meta,shapes in steps if meta.width==2 and meta.phase=="decode"]
                self.assertTrue(batched)
                for meta,shapes in batched:
                    self.assertEqual({m for m,n,k in shapes}, {1 if rowwise else 2})
                    self.assertEqual(sum(shapes.values()),7 * (2 if rowwise else 1))
                self.assertNotIn(3,[m.width for m,_ in steps if m.phase=="decode"])

    def test_physical_kernel_shape_rejects_wrong_n_k_m_and_dtype(self):
        from layer_streaming.mixed_runtime import _physical_linear_guard
        ep = LlamaModelAdapter().build_execution_plan(tiny_config(), ExecutionPolicy(vocab_chunk_bytes=4096))
        sc = make_plan()
        name = next(iter(sc.decode_backends))
        n,k = ep.weights[name].logical_shape
        shapes = {}
        guard = _physical_linear_guard(ep,sc.decode_backends,"decode",(2,),shapes)
        act = torch.ones(1,2,k,dtype=torch.bfloat16)
        w = torch.ones(n,k,dtype=torch.bfloat16)
        guard(name,act,w)
        for x,weight in ((act[:,:1],w),(act[:,:,:-1],w),(act,w[:-1]),(act.float(),w)):
            with self.assertRaisesRegex(ValueError,"GEMM shape"):
                guard(name,x,weight)
        self.assertEqual(shapes,{(2,n,k):1})

    def test_registered_provider_swap_and_mutable_map_rejected(self):
        sc = make_plan()
        sc.check_registration()
        with self.assertRaises(TypeError): sc.decode_backends["w"] = "bad"
        from layer_streaming.backends import default_backend_registry
        lookup = default_backend_registry()
        lookup["bf16_linear"] = object()
        with patch("layer_streaming.backend_capability.default_backend_registry", return_value=lookup):
            with self.assertRaisesRegex(ValueError, "provider changed"): sc.check_registration()

    def test_reject_different_plan_same_weight_names_and_offline_device(self):
        sc = make_plan()
        other = LlamaModelAdapter().build_execution_plan(tiny_config(), ExecutionPolicy(vocab_chunk_bytes=4096))
        self.assertEqual(set(sc._weights), set(make_plan()._weights))
        sc.check_runtime(sc._owner_plan, "cpu")
        with self.assertRaisesRegex(ValueError, "another execution plan"):
            sc.check_runtime(other, "cpu")
        # The offline plan must fail before the CUDA runtime is queried.
        with self.assertRaisesRegex(ValueError, "no validated CUDA device"):
            sc.check_runtime(sc._owner_plan, "cuda:0")
