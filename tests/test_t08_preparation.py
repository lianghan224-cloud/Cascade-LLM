"""Projection budgets use scheduler and KV limits, never allocate giant matrices."""
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import torch

from layer_streaming.grouped_projection import WORKSPACE_PER_STREAM
from layer_streaming.pipeline_rank import plan_pipeline_rank, plan_recorded_rank
from layer_streaming.projection_budget import prepare
from tests.test_t08_rank_budget import geometry, options


def preparation(width, pages, *, final=True, fusions=(), vocab=97, intermediate=191, **overrides):
    g = NS(vocab_size=vocab, hidden_size=96, num_attention_heads=3, num_key_value_heads=1,
           head_dim=32, intermediate_size=intermediate)
    plan = NS(geometry=g, vocab=NS(stream_lm_head=True, chunk_rows=8),slot_bytes=32*96*2)
    args = dict(final=final, fusions=fusions, max_batch_size=width, page_count=pages, page_size=16,
                max_context_tokens=512, decode_input_bmm=True, decode_head_bmm=True, decode_o_lt=True,
                decode_down_warp=True, logical_graph=True)
    return prepare(plan, **dict(args,**overrides))


class PreparationTest(TestCase):
    def test_cut_down_cost_tracks_reachable_live_owners(self):
        from tools.t08_controls import CONSUMER_POLICY, MATH_POLICY
        from layer_streaming.projection_budget import _cut_down_bound, _PLAN_RESERVE
        g = NS(hidden_size=96, intermediate_size=192)
        def bound(b=4,c=3,w=4,l=16,p=4):
            return _cut_down_bound(b,c,1,w,l,p,g)
        self.assertEqual(bound(),7)
        self.assertEqual(bound(w=2),3)
        for l in (1,2,3,4,8,16):
            for pages in range(1,24):
                for b in (2,3,4,8):
                    # Reserve pages for each independent request including one output.
                    naive = max((width+cuts for width in range(2,b+1) for cuts in range(1,width)
                                 if (width-cuts)*(1+1//l)+cuts*(1+2//l) <= pages), default=0)
                    self.assertEqual(bound(b=b,w=b,l=l,p=pages),naive)
        for limits in (dict(w=1),dict(c=2),dict(p=1),dict(b=1)):
            self.assertEqual(bound(**limits),0)
        with self.assertRaises(ValueError):
            bound(w=None)
        with self.assertRaises(ValueError):
            bound(c=2**31+1,p=2**31)
        local = NS(geometry=g)
        def make(version):
            return prepare(local, final=False, fusions=(), max_batch_size=4, page_count=3,
                           page_size=16, max_context_tokens=3, prefill_chunk_tokens=1,
                           max_work_item_tokens=3, decode_input_bmm=False, decode_head_bmm=False,
                           decode_o_lt=False, decode_down_warp=True, logical_graph=True, math_policy=version)
        new, old = make(MATH_POLICY), make(CONSUMER_POLICY)
        self.assertNotIn("down_queries",old.as_dict())
        self.assertEqual(new.as_dict()["down_queries"],5)
        self.assertGreaterEqual(new.host_reserve_bytes-old.host_reserve_bytes,5*_PLAN_RESERVE)
        self.assertEqual(new.workspace_bytes,old.workspace_bytes)
        g.intermediate_size += 1
        self.assertEqual(bound(),0)

    def test_cut_down_origins_and_page_intersections(self):
        from itertools import product
        from layer_streaming.projection_budget import _cut_down_bound, down_origins
        for k,n in ((192,96),(193,96),(194,100),(192,97),(196,102)):
            g = NS(hidden_size=n,intermediate_size=k)
            q = next(i for i in range(1,9) if (i*n)%8 == (i*k)%8 == 0)
            for length in (1,2,3,4,7,8,9):
                self.assertEqual(down_origins(n,k,(length,1)),length%q==0)
                self.assertTrue(down_origins(n,k,(q,length)))
            for pages,size,c,chunk,work in product(range(1,13),(1,2,5,16),(2,3,5,9,12),(2,4,8),(2,7,12,20)):
                # Independently bill each complete/cut owner, including its output.
                expected = 0
                for width in (2,3,4):
                    live = (q,)*(width-1)+(1,)
                    if max(live)>chunk or sum(live)>work:
                        continue
                    for cuts in product((0,1),repeat=width):
                        if not 0<sum(cuts)<width:
                            continue
                        prompt = [x+y for x,y in zip(live,cuts,strict=True)]
                        if max(prompt)<c and sum(1+x//size for x in prompt)<=pages:
                            expected = max(expected,width+sum(cuts))
                self.assertEqual(_cut_down_bound(4,c,chunk,work,size,pages,g,origins=True),expected)

    def test_input_owners_need_no_decode_or_hidden_padding(self):
        from tools.t08_controls import MATH_POLICY, SHARED_POLICY
        base = dict(decode_down_warp=False,logical_graph=False,decode_head_bmm=False,
                    decode_o_lt=False,math_policy=MATH_POLICY,max_work_item_tokens=3,
                    prefill_chunk_tokens=1,max_context_tokens=2,page_size=1)
        def plan(**kw):
            return preparation(8,7,**dict(base,**kw))
        current = plan()
        self.assertEqual((current.max_decode,current.input_owners,current.streams),(0,3,3))
        self.assertEqual(current.workspace_bytes,3*WORKSPACE_PER_STREAM)
        self.assertEqual(plan(max_work_item_tokens=2).input_owners,2)
        self.assertEqual(plan(max_context_tokens=3,logical_qkv=True).streams,7)
        for extra in (dict(math_policy=SHARED_POLICY),dict(max_work_item_tokens=1),
                      dict(max_context_tokens=1),dict(fusions=("qkv",)),dict(decode_input_bmm=False)):
            self.assertNotIn("input_owners",plan(**extra).as_dict())
            self.assertEqual(plan(**extra).streams,0)

    def test_mixed_head_limits_count_actual_reachable_selections(self):
        from tools.t08_controls import ENDPOINT_POLICY, MATH_POLICY
        def bound(width, work, pages, version=MATH_POLICY, size=16, vocab=104, chunk=2, ctx=3):
            return preparation(width,pages,vocab=vocab,logical_head=True,math_policy=version,
                               page_size=size,max_work_item_tokens=work,prefill_chunk_tokens=chunk,
                               max_context_tokens=ctx)
        for width in (2,5):
            old = bound(width,width+1,width,version=ENDPOINT_POLICY)
            current = bound(width,width+1,width)
            self.assertEqual(current.mixed_owners,width)
            self.assertEqual(current.head_extra_layouts,3)
            self.assertEqual(current.head_queries,width+1)
            self.assertEqual(old.mixed_owners,0)
            self.assertNotIn("mixed_owners",old.as_dict())
            self.assertGreater(current.host_reserve_bytes,old.host_reserve_bytes)
            self.assertEqual(current.workspace_bytes,old.workspace_bytes)
        self.assertEqual(bound(4,5,5,size=1).mixed_owners,2)
        self.assertEqual(bound(4,5,4,size=1).mixed_owners,0)
        for invalid in (dict(vocab=105),dict(ctx=2),dict(chunk=1)):
            self.assertEqual(bound(4,6,5,**invalid).mixed_owners,0)
        self.assertEqual(bound(2,2,2).mixed_owners,0)
        self.assertEqual(bound(4,5,1).mixed_owners,0)
        from tools.t08_controls import MIXED_POLICY
        from layer_streaming.projection_budget import _PLAN_RESERVE, _shape_count
        for pages in (3,7,9,12,31):
            for work in (3,5,6,15,30):
                for size in (1,2,3,16):
                    naive = max(t for t in range(9) if sum(range(1,t+1)) <= work
                                and sum(1+j//size for j in range(1,t+1)) <= pages)
                    self.assertEqual(_shape_count(8,work,size,pages),naive)
        old = bound(5,10,8,version=MIXED_POLICY,chunk=5,ctx=6)
        current = bound(5,10,8,chunk=5,ctx=6)
        self.assertNotIn("mixed_checks",old.as_dict())
        self.assertEqual(current.mixed_checks,4)
        self.assertEqual(current.host_reserve_bytes-old.host_reserve_bytes,3*_PLAN_RESERVE)
        self.assertEqual(current.opaque_bytes,old.opaque_bytes)

    def test_fragment_queries_are_plans_not_new_submissions(self):
        for width in (2, 5, 17):
            old = preparation(width, width, vocab=29, logical_head=True)
            current = preparation(width, width, vocab=29, logical_head=True, fragment_head=True)
            self.assertTrue(current.fragment_head)
            self.assertEqual(current.head_queries, 3*width + 1)
            self.assertEqual(current.as_dict()["head_extra_layouts"], 5)
            self.assertEqual(old.as_dict()["head_extra_layouts"], 3)
            self.assertNotIn("vector_head", current.as_dict())
            self.assertNotIn("fragment_head", old.as_dict())
            self.assertNotIn("vector_params_bytes", old.as_dict())
            self.assertEqual(current.opaque_bytes - old.opaque_bytes, 2*64 + 2*width*8)
            self.assertEqual(current.host_reserve_bytes - old.host_reserve_bytes,
                             2*64 + 2*width*(8 + 8192))
            self.assertEqual(current.workspace_bytes, old.workspace_bytes)
            self.assertEqual(current.layout_count, old.layout_count)
        for n in (1, 2):
            # One owner, or insufficient pages for two two-token prompts.
            args = dict(vocab=29, page_size=1, logical_head=True, fragment_head=True)
            single = preparation(2, n, **args)
            self.assertFalse(single.logical_head or single.fragment_head)
            self.assertNotIn("head_queries", single.as_dict())

    def test_vector_capture_reuses_the_domain_and_never_reserves_scratch(self):
        args = dict(vocab=29, decode_head_bmm=False, fusions=("final_head",), vector_head=True)
        single = preparation(1, 2, **args)
        self.assertFalse(single.multi)
        self.assertTrue(single.vector_head)
        self.assertEqual((single.streams, single.workspace_bytes, single.head_queries), (1, 0, 1))
        self.assertEqual((single.operations, single.layout_count, single.heuristic_count), (0, 0, 0))
        self.assertEqual(single.as_dict()["vector_params_bytes"], 72)
        self.assertEqual(single.opaque_bytes, 184 + 3*64 + 64 + 2*96 + 8 + 72)
        self.assertEqual(single.host_reserve_bytes, single.opaque_bytes + 16384 + 3*8192)
        for width in (2, 9):
            normal = preparation(width, width, **dict(args, vector_head=False))
            vector = preparation(width, width, **args)
            self.assertEqual(vector.workspace_bytes, width*WORKSPACE_PER_STREAM)
            self.assertEqual(normal.opaque_bytes, vector.opaque_bytes)
            self.assertEqual(vector.host_reserve_bytes - normal.host_reserve_bytes, 8192)
            self.assertNotIn("logical_head", vector.as_dict())
        for extra in (dict(max_context_tokens=2), dict(page_size=1)):
            unavailable = preparation(5, 1, **args, **extra)
            self.assertEqual(unavailable.max_decode, 0)
            self.assertEqual(unavailable.streams, 0)
            self.assertNotIn("vector_head", unavailable.as_dict())

    def test_contrast_cost_only_for_aligned_geometry(self):
        from tools.t08_controls import FRAGMENT_POLICY, PARTIAL_INPUT_POLICY, VARLEN_POLICY, MATH_POLICY
        kwargs = dict(vocab=104,decode_head_bmm=False,fusions=("final_head",),vector_head=True)
        live = preparation(1, 2, math_policy=MATH_POLICY, **kwargs)
        self.assertEqual(live.head_queries, 2)
        self.assertEqual(live.opaque_bytes, 184 + 3*64 + 64 + 2*96 + 8 + 72 + 4*8)
        self.assertEqual(live.workspace_bytes, 0)
        for version in (FRAGMENT_POLICY,PARTIAL_INPUT_POLICY,VARLEN_POLICY):
            legacy = preparation(1,2, math_policy=version,**kwargs)
            self.assertEqual(legacy.head_queries,1)
            self.assertEqual(live.host_reserve_bytes-legacy.host_reserve_bytes,8192+4*8)
            self.assertEqual(legacy.workspace_bytes,0)
        self.assertEqual(preparation(1,2,**dict(kwargs,vocab=105)).head_queries,1)
        self.assertEqual(preparation(1,2,max_context_tokens=2,**kwargs).head_queries,0)
        with self.assertRaises(ValueError):
            preparation(1,2,math_policy="?",**kwargs)

    def test_internal_head_policy_is_closed(self):
        args = dict(vocab=29, decode_head_bmm=False, fusions=("final_head",), vector_head=True)
        for incompatible in (dict(logical_graph=False), dict(final=False), dict(fusions=()),
                             dict(decode_down_warp=False), dict(decode_head_bmm=True),
                             dict(logical_head=True), dict(fragment_head=True), dict(vector_head=1)):
            with self.assertRaises(ValueError):
                preparation(7, 7, **dict(args, **incompatible))
        for fragment in (0, 1, True, None):
            with self.assertRaises(ValueError):
                preparation(7, 7, fragment_head=fragment)

    def test_partial_input_preparation_is_mutually_exclusive_and_reused(self):
        for width in (1, 2, 11):
            with self.subTest(width=width):
                common = dict(vocab=29, decode_down_warp=False, logical_graph=False)
                old = preparation(width, width, **common)
                partial = preparation(width, width, logical_qkv=True, **common)
                self.assertNotIn("logical_qkv", old.as_dict())
                self.assertIs(partial.as_dict()["logical_qkv"], True)
                self.assertEqual(partial.streams, width)
                self.assertEqual(partial.workspace_bytes, width * WORKSPACE_PER_STREAM)
                self.assertEqual(old.workspace_bytes, 0)
                self.assertEqual(old.layout_count, partial.layout_count)
                self.assertEqual(old.check_count, partial.check_count)
                self.assertEqual(partial.head_queries, 0)
                overlap = preparation(width, width, vocab=29, logical_head=True)
                reuse = preparation(width, width, vocab=29, logical_head=True, logical_qkv=True)
                self.assertEqual(reuse.workspace_bytes, partial.workspace_bytes)
                self.assertEqual(reuse.head_queries, overlap.head_queries)
                if width == 1:
                    self.assertEqual(partial.opaque_bytes, 184 + 5*64 + 64 + 2*96)
                    self.assertEqual(partial.host_reserve_bytes, partial.opaque_bytes + 16384 + 3*8192)
                else:
                    self.assertEqual(reuse.host_reserve_bytes, overlap.host_reserve_bytes + 8192)
                    base = preparation(width, width)
                    graph = preparation(width, width, logical_qkv=True)
                    self.assertEqual(graph.host_reserve_bytes, base.host_reserve_bytes + 2*64 + 8192)
        for wrong in (dict(decode_input_bmm=False), dict(fusions=("gate_up",)), dict(max_context_tokens=2),
                      dict(logical_head=True, fragment_head=True), dict(logical_qkv=1)):
            with self.assertRaises(ValueError):
                preparation(3, 3, **dict(dict(logical_qkv=True), **wrong))

    def test_partial_input_requires_a_reachable_ticket(self):
        from tools.t08_controls import FRAGMENT_POLICY, MATH_POLICY
        cfg = geometry("llama8")
        topology = (("cuda:0", cfg["num_hidden_layers"]),)
        opts = dict(options(), fusions=(), decode_input_bmm=True, max_context_tokens=3,
                    max_work_item_tokens=3, prefill_chunk_tokens=3, max_batch_size=1, page_count=1)
        with patch.object(torch.cuda, "device", side_effect=AssertionError):
            # Every limit permits the full two-row prompt, but a valid ticket
            # can still take a single row and leave a one-row suffix.
            for mode in ("requestwise", "bucketed_sdpa"):
                active = plan_pipeline_rank(cfg, topology, 0, **dict(opts, attention_mode=mode))
                self.assertEqual(active.math_policy, MATH_POLICY)
                self.assertTrue(active.preparation.logical_qkv)
                self.assertEqual(active.preparation.workspace_bytes, WORKSPACE_PER_STREAM)
            for changes in (dict(max_context_tokens=2, max_work_item_tokens=2, prefill_chunk_tokens=2),
                            dict(fusions=("gate_up",)), dict(decode_input_bmm=False, decode_head_bmm=True)):
                inactive = plan_pipeline_rank(cfg, topology, 0, **dict(opts, **changes))
                self.assertEqual(inactive.preparation.streams, 0)
                self.assertNotIn("logical_qkv", inactive.preparation.as_dict())
            previous = plan_recorded_rank(cfg, topology, 0, math_policy=FRAGMENT_POLICY, **opts)
            self.assertNotIn("logical_qkv", previous.preparation.as_dict())
            self.assertEqual(previous.preparation.workspace_bytes, 0)
            self.assertEqual(active.budget.gpu_total_bytes - previous.budget.gpu_total_bytes, WORKSPACE_PER_STREAM)

    def test_endpoint_selection_has_no_decode_precondition(self):
        from tools.t08_controls import MATH_POLICY, VECTOR_POLICY
        args = dict(logical_head=True,math_policy=MATH_POLICY,prefill_chunk_tokens=1,
                    max_work_item_tokens=2,max_context_tokens=2)
        short = preparation(2,2,**args)
        prev = preparation(2,2,**dict(args,math_policy=VECTOR_POLICY))
        self.assertEqual((short.logical_head,short.max_decode,short.check_count),(True,0,0))
        self.assertFalse(prev.logical_head)
        self.assertEqual((short.head_queries,short.head_extra_layouts),(2,0))
        self.assertEqual(short.workspace_bytes, prev.workspace_bytes)
        self.assertEqual(short.host_reserve_bytes-prev.host_reserve_bytes, 2*(8192+8))
        self.assertFalse(preparation(3,3,page_size=1,**args).logical_head)
        self.assertFalse(preparation(3,3,**dict(args,max_work_item_tokens=1)).logical_head)
        long = preparation(4,5,**dict(args,max_context_tokens=8,prefill_chunk_tokens=2,
                                       max_work_item_tokens=8))
        self.assertEqual((long.head_queries,long.head_extra_layouts),(5,3))
        for change in (dict(max_work_item_tokens=True),dict(prefill_chunk_tokens=0),dict(vocab=2**31)):
            with self.assertRaises(ValueError):
                preparation(2,2,**dict(args,**change))

    def test_fragment_head_remains_read_only(self):
        from dataclasses import replace
        from tools.t08_controls import FRAGMENT_POLICY, MATH_POLICY
        from layer_streaming.pipeline_rank import PipelineRankEngine
        cfg = geometry("llama8")
        ranks = (("cuda:0", cfg["num_hidden_layers"]),)
        opts = dict(options(), fusions=(), decode_output_bmm=True, decode_down_warp=True,
                    decode_head_bmm=True, decode_input_bmm=True)
        prior = plan_recorded_rank(cfg, ranks, 0, math_policy=FRAGMENT_POLICY, **opts)
        new = plan_pipeline_rank(cfg, ranks, 0, **opts)
        self.assertTrue(prior.preparation.logical_head and prior.preparation.fragment_head)
        self.assertFalse(prior.preparation.logical_qkv)
        self.assertTrue(new.preparation.logical_head and new.preparation.logical_qkv)
        self.assertFalse(new.preparation.fragment_head)
        self.assertNotIn("fragment_head", new.preparation.as_dict())
        self.assertEqual(new.preparation.workspace_bytes, prior.preparation.workspace_bytes)
        with patch.object(torch.cuda, "device", side_effect=AssertionError):
            for version in (FRAGMENT_POLICY, MATH_POLICY):
                altered = replace(prior, backend_plan=NS(plan_only=False), headers_validated=True,
                                  math_policy=version)
                with self.assertRaisesRegex(ValueError, "historical projection"):
                    PipelineRankEngine(None, altered)

    def test_algebraic_limits_before_setup(self):
        max_rows = 4 * 65535
        with patch.object(torch.cuda,"device",side_effect=AssertionError), \
                patch("layer_streaming.input_bmm._Library",side_effect=AssertionError):
            self.assertEqual(preparation(max_rows,max_rows).max_decode,max_rows)
            with self.assertRaisesRegex(ValueError,"Down warp"):
                preparation(max_rows+1,max_rows+1)
            self.assertEqual(preparation(max_rows+1,max_rows).max_decode,max_rows)
            self.assertGreater(preparation(max_rows+1,max_rows+1,decode_down_warp=False,
                                           logical_graph=False).max_decode,max_rows)
            for single in (preparation(max_rows+1,1),preparation(1,100)):
                self.assertFalse(single.multi)
                self.assertEqual((single.layout_count,single.host_reserve_bytes,single.workspace_bytes),(0,0,0))
            short = preparation(3,8,max_context_tokens=2)
            self.assertFalse(short.multi)
            self.assertEqual(short.workspace_bytes,3*WORKSPACE_PER_STREAM)

    def test_physical_layouts_and_algorithm_domains(self):
        normal = preparation(7,5)
        self.assertEqual(normal.head_widths,(32,1))
        self.assertEqual(normal.operations,5+2+1)
        self.assertEqual(normal.layout_count,3*(5+2+1)*4)
        self.assertEqual(normal.heuristic_count,3+2+1)
        self.assertEqual(normal.workspace_bytes,5*WORKSPACE_PER_STREAM)
        self.assertGreater(normal.host_reserve_bytes,normal.opaque_bytes)
        self.assertGreater(normal.opaque_bytes,normal.layout_count*64)
        for vocab in (32,64):
            self.assertEqual(preparation(7,5,vocab=vocab).head_widths,(32,))
        middle = preparation(5,12,final=False,fusions=("qkv","gate_up"))
        self.assertEqual(middle.operations,2+1)
        self.assertEqual(middle.head_widths,())
        self.assertEqual(middle.heuristic_count,3+1)
        self.assertLess(middle.host_reserve_bytes,normal.host_reserve_bytes)

    def test_direct_budget_bound_and_history(self):
        cfg = geometry("qwen8")
        topology = (( "cuda:0",cfg["num_hidden_layers"]),)
        args = dict(options(),fusions=(),decode_input_bmm=True,decode_output_bmm=True,
                    decode_down_warp=True,decode_o_lt=True,decode_head_bmm=True)

        def plan(**edits):
            return plan_pipeline_rank(cfg,topology,0,**dict(args,**edits))

        baseline = plan_recorded_rank(cfg,topology,0,**args)
        active = plan()
        prep = active.preparation
        self.assertIsNone(baseline.preparation)
        self.assertEqual(active.budget.gpu_total_bytes - baseline.budget.gpu_total_bytes,
                         args["max_batch_size"] * WORKSPACE_PER_STREAM)
        budget = active.budget
        host = budget.host_total_bytes + prep.host_reserve_bytes
        self.assertEqual(plan(gpu_free_bytes=budget.gpu_total_bytes,host_budget_bytes=host).budget, budget)
        with self.assertRaisesRegex(ValueError,"free memory"):
            plan(gpu_free_bytes=budget.gpu_total_bytes-1)
        with self.assertRaisesRegex(ValueError,"host budget"):
            plan(host_budget_bytes=host-1)
        self.assertEqual(plan(page_count=1).preparation.streams, 1)
        self.assertEqual(plan(page_count=1, decode_input_bmm=False).preparation.streams, 0)

    def test_read_old_abi_never_enables_a_new_launch(self):
        from tools.t08_controls import MATH_POLICY, PREVIOUS_MATH_POLICY
        cfg = geometry("qwen8")
        ranks = (("cuda:0",cfg["num_hidden_layers"]),)
        opts = dict(options(),fusions=(),decode_output_bmm=True,decode_down_warp=True,decode_head_bmm=True)
        old = plan_recorded_rank(cfg,ranks,0,math_policy=PREVIOUS_MATH_POLICY,**opts)
        self.assertEqual(old.math_policy, PREVIOUS_MATH_POLICY)
        self.assertGreater(old.preparation.streams, 1)
        self.assertTrue(old.backend_plan.plan_only)
        self.assertNotIn("logical_head", old.preparation.as_dict())
        self.assertEqual(plan_pipeline_rank(cfg,ranks,0,**opts).math_policy, MATH_POLICY)
        for tag in (True, "", MATH_POLICY, "future"):
            with self.assertRaisesRegex(ValueError, "historical math policy"):
                plan_recorded_rank(cfg,ranks,0,math_policy=tag,**opts)
        with self.assertRaisesRegex(ValueError, "historical math policy"):
            plan_pipeline_rank(cfg,ranks,0,prior_policy=PREVIOUS_MATH_POLICY,**opts)
