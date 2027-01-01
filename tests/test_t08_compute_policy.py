"""Shared compute contract and the two separate sources of logical Head shape."""
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest import TestCase
import torch

from tools.t08_controls import ComputePolicy, DIAGNOSTIC_FLAGS, MATH_POLICY, POLICY_GROUPS, ordinary_receipt
from tools.t08_plan import check_policies, controls, enrolled_flags, ordinary_controls
from tools.t08_worker import _layout, _rank_options
from layer_streaming.dense_compute import PACKED_LIVE_ROWS, grouped_projection
from layer_streaming.grouped_projection import GroupedProjection
from layer_streaming.pipeline_window import Admission, Ticket
from layer_streaming.batch_schedule import WorkItemMeta


class ComputeContract(TestCase):
    def test_sparse_input_and_closed_generations(self):
        self.assertEqual(len(DIAGNOSTIC_FLAGS), 9)
        self.assertEqual(ComputePolicy().stamp(), {})
        self.assertEqual(ComputePolicy.parse({}), ComputePolicy())
        self.assertEqual(ComputePolicy(decode_output_bmm=True).stamp(), dict(math_policy=MATH_POLICY))
        opt = {}
        for group in POLICY_GROUPS:
            opt.update(dict.fromkeys(group, False))
            self.assertEqual(enrolled_flags(opt), set(opt))
            check_policies(opt, opt, legacy=False)
            for key in opt:
                with self.assertRaises(ValueError):
                    check_policies(dict(opt, **{key:0}), opt, legacy=False)
        for key in DIAGNOSTIC_FLAGS:
            with self.assertRaises(ValueError):
                enrolled_flags({k:v for k,v in opt.items() if k != key})
            for bad in (0, 1, None, "false", [], 0.):
                with self.subTest(k=key,bad=bad), self.assertRaises(ValueError):
                    ComputePolicy.parse({key:bad})

    def test_provenance_is_never_an_option_or_a_budget(self):
        for key in ("math_policy", "preparation", "prior_policy", "prior_math_policy", "selected_math_policy",
                    "logical_qkv", "logical_head", "vector_head", "fragment_head", "head_queries",
                    "head_lookups", "vector_lookups", "k_stride", "k_tile", "alignment_floor",
                    "head_plan", "vector_plan", "alignment_query", "stage_plan", "stage_lookups",
                    "down_plan", "down_queries", "prompt_queries", "reduction_chain", "down_cap_bytes",
                    "shape_ids", "reduction_caps",
                    "projection_host_bytes", "projection_workspace_bytes"):
            for val in (False, None, MATH_POLICY, {}):
                bad = {key:val}
                for op in (ComputePolicy.parse, ordinary_receipt):
                    with self.assertRaises(ValueError):
                        op(bad)
                with self.assertRaises(ValueError):
                    check_policies(bad, {}, legacy=True)
                for actual in (bad, dict(options=bad), dict(rank_options=[{}, bad])):
                    job = dict(layer_counts=[2,3], **actual)
                    with self.assertRaises(ValueError):
                        ordinary_controls(job)
                    with self.assertRaises(ValueError):
                        _rank_options(job, 0)
        for flag in DIAGNOSTIC_FLAGS:
            for op in (ordinary_controls, lambda work:_rank_options(work,0)):
                with self.assertRaises(ValueError):
                    op({flag:True})

    def test_result_has_no_reader_override_or_preparation(self):
        from tools.t08_controls import PREVIOUS_MATH_POLICY, policy_receipt
        for version in (MATH_POLICY, PREVIOUS_MATH_POLICY, None):
            record = {} if version is None else dict(math_policy=version)
            policy_receipt(dict(record, note="other observation"), active=True)
            for value in (None, version, False, "future", {}, []):
                for key in ("preparation", "prior_policy", "prior_math_policy", "selected_math_policy",
                            "logical_qkv", "logical_head", "vector_head", "fragment_head"):
                    with self.subTest(key=key,version=version), self.assertRaises(ValueError):
                        policy_receipt({**record,key:value}, active=True)
                with self.assertRaises(ValueError):
                    policy_receipt(dict(record,prior_policy=value), active=True, opening=True)
        for value in (None, False, [], "future"):
            with self.assertRaises(ValueError):
                policy_receipt(dict(math_policy=value), active=True)

    def test_preparation_fields_remain_scoped(self):
        from tools.t08_controls import PREPARATION_FIELDS, policy_receipt
        from tests.test_t08_preparation import preparation
        head = preparation(3,3,logical_head=True,fragment_head=True)
        vector = preparation(1,1,vector_head=True,fusions=("final_head",),decode_head_bmm=False)
        qkv = preparation(1,1,logical_qkv=True)
        mixed = preparation(3,3,logical_head=True,vocab=112,intermediate=192,math_policy=MATH_POLICY,
                            max_work_item_tokens=5,prefill_chunk_tokens=3)
        prefill = preparation(2,2,math_policy=MATH_POLICY,fusions=("final_head",),vocab=24,
                              decode_head_bmm=False,max_work_item_tokens=5,prefill_chunk_tokens=3)
        fields = set().union(*(p.as_dict() for p in (head,vector,qkv,mixed,prefill)))
        self.assertEqual(fields, PREPARATION_FIELDS)
        for key in (*PREPARATION_FIELDS,"logical_graph","partition","interior_owners","interior_rms",
                    "recipe_sha256","endpoint_check","shared_checks","recipe_source"):
            for value in ({}, False):
                bad = {key:value}
                for job in (bad, dict(options=bad), dict(rank_options=[bad],layer_counts=[1])):
                    for op in (ordinary_controls, lambda work:_rank_options(work,0)):
                        with self.subTest(key=key), self.assertRaises(ValueError):
                            op(job)
                for opened in (False,True):
                    with self.assertRaises(ValueError):
                        policy_receipt(dict(math_policy=MATH_POLICY,**bad),active=True,opening=opened)

    def test_timing_is_only_a_boolean_work_field(self):
        for fun in (ordinary_controls, lambda work:_rank_options(work,0)):
            for timing in (False, True):
                fun(dict(timing=timing))
                with self.assertRaises(ValueError):
                    fun(dict(options=dict(timing=timing)))
            for timing in (0, 1, None, 0.0, {}, [], "false"):
                with self.assertRaises(ValueError):
                    fun(dict(timing=timing))

    def test_worker_device_labels_are_an_ordered_sequence(self):
        valid = dict(device="cuda", layer_counts=[2, 1, 4])
        self.assertEqual(_layout(dict(valid, devices=("B","A","C"))), (("B",2),("A",1),("C",4)))
        for labels in ("ABC", ["A","B"], ["A","B","A"], ["A","B","C","D"],
                       ["A", True, "B"], [1,2,3], ["A","","B"], [["A"],"B","C"]):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                _layout(dict(valid, devices=labels))
        for bad in (None, (), [1,True], "21", {2:3}):
            with self.assertRaises(ValueError):
                _layout(dict(valid,layer_counts=bad))

    def test_policy_reconstructed_from_execution_not_stage_echo(self):
        opt = controls("D", [], 2, 0, 512)
        opt.update({k:True for k in DIAGNOSTIC_FLAGS if k!="requestwise_suffix_flash"})
        policy = ComputePolicy.parse(_rank_options(dict(device="cuda",options=opt),0))
        execution = NS(nested_decode=True, lower_right_prefill=True, requestwise_suffix_flash=False)
        spec = NS(**policy.flags(), capability=NS(execution=execution))
        self.assertEqual(ComputePolicy.from_rank(spec),policy)
        execution.lower_right_prefill=False
        self.assertNotEqual(ComputePolicy.from_rank(spec),policy)
        for override in (dict(device="cpu"),dict(timing=0),dict(packed=1),dict(sm="sm75"),
                         dict(fusions=["final_head"]),dict(attention="requestwise")):
            kw = dict(device="cuda",timing=False,packed=True,attention="bucketed_sdpa",fusions=[],sm="sm89")
            with self.assertRaises(ValueError):
                policy.validate(**dict(kw,**override))


class LogicalGeometry(TestCase):
    def make(self, *, lengths=(5, 7), prompts=(5, 7), starts=(0, 0)):
        ids = (11, 3)[:len(lengths)]
        meta = WorkItemMeta("prefill",ids,starts,lengths,((1, 0),(2, 0))[:len(ids)])
        admission = {i:Admission(i,1,n+4,n) for i,n in zip(ids,prompts,strict=True)}
        ticket = Ticket.create(2,3,meta,admission,True)
        cache = NS(work_item_meta=meta,_pipeline_ticket=ticket,_pipeline_prompts=prompts)
        spec = NS(math_policy=MATH_POLICY,decode_down_warp=True,decode_head_bmm=True,decode_output_bmm=True,
                  fusions=(),preparation=NS(streams=3),plan=NS(geometry=NS(hidden_size=24, intermediate_size=31)))
        handle = object.__new__(GroupedProjection)
        handle.capacity=3
        binding = NS(spec=spec,grouped_projection=handle)
        return NS(_pipeline_binding=binding,kv_cache=cache,dense_compute_mode=PACKED_LIVE_ROWS)

    def test_live_ticket_not_projected_row_count(self):
        for diagnostic in (True,False):
            ex = self.make()
            cache = ex.kv_cache
            if not diagnostic:
                cache._pipeline_ticket = replace(cache._pipeline_ticket, head_rows=(4,11))
            result = grouped_projection(ex,"down_proj")
            self.assertIs(result[0],ex._pipeline_binding.grouped_projection)
            self.assertEqual(result[1],(5,7))
            self.assertIsNone(grouped_projection(ex,"lm_head"))
        for ex in (self.make(prompts=(5,10)),self.make(starts=(2,3),prompts=(7,10))):
            self.assertIsNone(grouped_projection(ex,"down_proj"))
        ex = self.make(lengths=(1,1),prompts=(1,1))
        self.assertEqual(grouped_projection(ex,"down_proj")[1],(1,1))

    def test_partial_down_has_one_actual_and_at_most_one_nominal_query_per_owner(self):
        for starts,prompts,cost in (((0,0),(5,10),3), ((2,0),(7,7),3)):
            ex = self.make(starts=starts,prompts=prompts)
            spec = ex._pipeline_binding.spec
            spec.plan.geometry.intermediate_size = 32
            with self.assertRaisesRegex(ValueError,"budget"):
                grouped_projection(ex,"down_proj")
            spec.preparation.down_queries = cost
            with self.assertRaisesRegex(ValueError,"budget"):
                grouped_projection(ex,"down_proj")
            spec.preparation.down_cap_bytes = 12*cost
            self.assertEqual(grouped_projection(ex,"down_proj")[1:], ((5,7),prompts))
            self.assertIsNone(grouped_projection(ex,"lm_head",head_counts=(5,7)))
            spec.preparation.down_queries = cost-1
            with self.assertRaisesRegex(ValueError,"budget"):
                grouped_projection(ex,"down_proj")
            ex.kv_cache._pipeline_prompts = (5,7)
            with self.assertRaisesRegex(ValueError,"geometry"):
                grouped_projection(ex,"down_proj")

        odd = self.make(lengths=(8,5), prompts=(8,9))
        spec = odd._pipeline_binding.spec
        spec.preparation.down_queries, spec.preparation.down_cap_bytes = 3,36
        self.assertEqual(grouped_projection(odd,"down_proj")[1:], ((8,5),(8,9)))
        all_cut = self.make(starts=(2,3),prompts=(7,10))
        all_cut._pipeline_binding.spec.plan.geometry.intermediate_size = 32
        self.assertIsNone(grouped_projection(all_cut,"down_proj"))

    def test_decode_uses_the_bound_vector_partition(self):
        ex = self.make()
        m = WorkItemMeta("decode",(11,3),(5,7),(1,1),((1,0),(2,0)))
        admissions = {i:Admission(i,1,n+4,n) for i,n in zip(m.request_ids,m.starts,strict=True)}
        ex.kv_cache.work_item_meta = m
        ex.kv_cache._pipeline_ticket = Ticket.create(4,5,m,admissions,False)
        ex._pipeline_binding.spec.preparation.max_decode = 2
        self.assertEqual(grouped_projection(ex,"down_proj")[1], (1,1))
        self.assertIsNone(grouped_projection(ex,"lm_head",head_counts=(1,1)))
        ex._pipeline_binding.spec.preparation.max_decode = 1
        with self.assertRaises(ValueError):
            grouped_projection(ex,"down_proj")
        ex._pipeline_binding.spec.preparation.max_decode = 2
        ex.kv_cache._pipeline_ticket = replace(ex.kv_cache._pipeline_ticket,valid_rows=(0,))
        with self.assertRaises(ValueError):
            grouped_projection(ex,"down_proj")

    def test_graph_plan_cannot_silently_fall_back(self):
        for bad in (None, object(), torch.device("cpu")):
            ex = self.make()
            ex._pipeline_binding.grouped_projection = bad
            with self.assertRaises(ValueError):
                grouped_projection(ex, "down_proj")
        ex = self.make()
        cache = ex.kv_cache
        cache._pipeline_ticket = replace(cache._pipeline_ticket, ids=(3,11))
        with self.assertRaises(ValueError):
            grouped_projection(ex,"down_proj")

    def test_head_requires_bound_geometry_and_full_tile(self):
        def collect(ex, counts=(5,7)):
            return grouped_projection(ex,"lm_head",head_counts=counts)
        ex = self.make()
        policy = ex._pipeline_binding.spec
        plan = NS(geometry=NS(vocab_size=41, hidden_size=16),
                  vocab=NS(stream_lm_head=False, chunk_rows=8), slot_bytes=16*2*48)
        policy.plan = plan
        with self.assertRaisesRegex(ValueError, "budget"):
            collect(ex)
        policy.preparation.logical_head = True
        self.assertEqual(collect(ex)[1], (5,7))
        plan.vocab.stream_lm_head = True
        self.assertEqual(collect(ex)[1], (5,7))
        plan.slot_bytes = 16*2*40
        self.assertIsNone(collect(ex))
        for lengths, prompts, starts, selected in (((5,7),(5,12),(0,0),1),
                ((5,7),(7,10),(2,3),2), ((1,1),(5,8),(0,0),0), ((1,7),(1,8),(0,0),1)):
            ex = self.make(lengths=lengths, prompts=prompts, starts=starts)
            ex._pipeline_binding.spec = policy
            self.assertIsNone(collect(ex,lengths))  # split vocabulary
            plan.slot_bytes = 16*2*48
            self.assertIsNone(collect(ex,lengths))  # v4 archived cuts never dispatch live
            ticket = ex.kv_cache._pipeline_ticket
            ex.kv_cache._pipeline_ticket = replace(ticket,head_rows=ticket.valid_rows)
            self.assertIsNone(collect(ex,(1,)*selected))
            plan.slot_bytes = 16*2*40
        ex = self.make(lengths=(1,7),prompts=(1,7))
        ex._pipeline_binding.spec = policy
        self.assertIsNone(collect(ex, (1,7)))  # unaligned word pitch
        for disabled in ("decode_down_warp", "decode_head_bmm"):
            ex = self.make()
            setattr(ex._pipeline_binding.spec, disabled, False)
            self.assertIsNone(collect(ex))

    def test_complete_mixed_owner_selection_needs_one_full_vocabulary_tile(self):
        for lengths in ((1,7),(7,1)):
            ex = self.make(lengths=lengths,prompts=lengths)
            spec = ex._pipeline_binding.spec
            spec.plan = NS(geometry=NS(vocab_size=40,hidden_size=16),vocab=NS(stream_lm_head=False))
            spec.preparation.logical_head = True
            spec.preparation.mixed_owners = 2
            spec.preparation.mixed_checks = 1
            with self.assertRaisesRegex(ValueError,"workspace"):
                grouped_projection(ex,"lm_head",head_counts=lengths)
            spec.preparation.mixed_checks = 2
            for counts in (lengths,(1,1)):
                self.assertEqual(grouped_projection(ex,"lm_head",head_counts=counts)[1],lengths)
                with self.assertRaises(ValueError):
                    grouped_projection(ex,"lm_head",head_counts=(1,2))
                spec.preparation.mixed_owners = 1
                with self.assertRaisesRegex(ValueError,"workspace"):
                    grouped_projection(ex,"lm_head",head_counts=counts)
                spec.preparation.mixed_owners = 2
                ticket = ex.kv_cache._pipeline_ticket
                ex.kv_cache._pipeline_ticket = replace(ticket,head_rows=ticket.valid_rows)
            spec.plan.geometry.vocab_size += 1
            self.assertIsNone(grouped_projection(ex,"lm_head",head_counts=(1,1)))

    def test_identical_endpoint_sets_require_the_entire_ticket(self):
        for diagnostic in (False,True):
            ex = self.make(lengths=(1,1),prompts=(1,1))
            spec = ex._pipeline_binding.spec
            spec.plan = NS(geometry=NS(vocab_size=41,hidden_size=16),vocab=NS(stream_lm_head=False))
            spec.preparation.logical_head = True
            spec.preparation.max_decode = 0
            cache = ex.kv_cache
            if not diagnostic:
                cache._pipeline_ticket = replace(cache._pipeline_ticket,head_rows=(0,1))
            self.assertEqual(grouped_projection(ex,"lm_head",head_counts=(1,1))[1],(1,1))
            for counts in ((True,1), (2,1), [1,1],(1,)):
                with self.assertRaises(ValueError):
                    grouped_projection(ex,"lm_head",head_counts=counts)
            for kwargs in (dict(prompts=(1,2)),dict(prompts=(2,2)),
                           dict(prompts=(3,2),starts=(2,1))):
                cut = self.make(lengths=(1,1),**kwargs)
                cut._pipeline_binding.spec = spec
                self.assertIsNone(grouped_projection(cut,"lm_head",head_counts=(1,1)))
            cache._pipeline_ticket = replace(cache._pipeline_ticket,head_rows=(1,0))
            with self.assertRaises(ValueError):
                grouped_projection(ex,"lm_head",head_counts=(1,1))

    def test_input_slices_require_the_original_prompt_and_no_other_policy(self):
        for lengths, prompts, starts in (((5,7),(5,12),(0,0)), ((5,7),(7,10),(2,3)),
                                         ((1,1),(5,8),(0,0)), ((1,7),(1,8),(0,0)),
                                         ((3,),(7,),(4,)), ((1,),(7,),(0,))):
            ex = self.make(lengths=lengths, prompts=prompts, starts=starts)
            spec = ex._pipeline_binding.spec
            spec.decode_output_bmm = spec.decode_down_warp = False
            for op in ("q_proj", "k_proj", "v_proj", "gate_up", "lm_head"):
                self.assertIsNone(grouped_projection(ex, op))
            spec.decode_input_bmm = True
            with self.assertRaisesRegex(ValueError, "prompt"):
                grouped_projection(ex,"k_proj")
            spec.preparation.logical_qkv = True
            for op in ("q_proj", "k_proj", "v_proj"):
                self.assertEqual(grouped_projection(ex, op), (ex._pipeline_binding.grouped_projection,
                                                               lengths, prompts))
            for op in ("gate_proj", "up_proj", "qkv", "down_proj"):
                self.assertIsNone(grouped_projection(ex, op))
            spec.fusions = ("gate_up",)
            self.assertIsNone(grouped_projection(ex, "k_proj"))
            spec.fusions = ()
            for bad in ((), list(prompts), (True,)*len(lengths), lengths, (2**31,)*len(lengths)):
                ex.kv_cache._pipeline_prompts = bad
                with self.assertRaises(ValueError):
                    grouped_projection(ex, "q_proj")
        ex = self.make(lengths=(1,), prompts=(1,), starts=(0,))
        ex._pipeline_binding.spec.decode_input_bmm = True
        self.assertIsNone(grouped_projection(ex, "q_proj"))

    def test_complete_input_group_needs_actual_owners_and_a_live_budget(self):
        for lengths in ((5,7),(1,1),(2,1),(1,17)):
            ex = self.make(lengths=lengths, prompts=lengths)
            spec = ex._pipeline_binding.spec
            spec.decode_input_bmm = True
            for op in ("q_proj","k_proj","v_proj","gate_proj","up_proj"):
                spec.preparation.input_owners = 1
                with self.assertRaisesRegex(ValueError, "complete input"):
                    grouped_projection(ex,op)
                spec.preparation.input_owners = 2
                self.assertEqual(grouped_projection(ex,op),
                                 (ex._pipeline_binding.grouped_projection, lengths))
                spec.fusions = ("qkv",)
                self.assertIsNone(grouped_projection(ex,op))
                spec.fusions = ()
            ex.kv_cache._pipeline_prompts = (lengths[0]+1,lengths[1])
            with self.assertRaisesRegex(ValueError,"complete input"):
                grouped_projection(ex,"up_proj")

    def test_diagnostic_head_does_not_consume_selected_endpoints(self):
        ex = self.make()
        cache = ex.kv_cache
        t = cache._pipeline_ticket
        with self.assertRaisesRegex(ValueError, "unbound full-row"):
            grouped_projection(ex,"lm_head",head_counts=(1,1))
        cache._pipeline_ticket = replace(t, head_rows=t.valid_rows)
        self.assertIsNone(grouped_projection(ex,"lm_head",head_counts=(1,1)))
        with self.assertRaisesRegex(ValueError, "ordinary"):
            grouped_projection(ex,"lm_head",head_counts=(5,7))
        cache._pipeline_ticket = replace(t, head_rows=t.head_rows[::-1])
        with self.assertRaisesRegex(ValueError, "unbound full-row"):
            grouped_projection(ex,"lm_head",head_counts=(5,7))
