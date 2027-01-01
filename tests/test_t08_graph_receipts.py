"""Invented metadata. These controls are not execution or numerical evidence."""
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest import TestCase

from layer_streaming.grouped_projection import WORKSPACE_PER_STREAM
from tools.t08_controls import FRAGMENT_POLICY, MATH_POLICY, PREVIOUS_MATH_POLICY
from tools.t08_physical import _full_prompts, _graph_streams, _head_stream, _math_receipts, _projection_impl
from tests.test_t08_preparation import preparation


def fixture():
    prep = preparation(4,4)
    stage = NS(device=NS(type="cuda"), math_policy=MATH_POLICY, preparation=prep, decode_down_warp=True,
               decode_output_bmm=True, decode_input_bmm=False, decode_o_lt=False, gate_row_tiles=False,
               options=dict(dense_compute_mode="packed_live_rows",projection_workspace_bytes=prep.workspace_bytes,
                            projection_host_bytes=prep.host_reserve_bytes),
               plan=NS(geometry=NS(hidden_size=10,intermediate_size=15)))
    desc = dict(input_shape=[1,5,15], input_stride=[75,15,1], input_offset=0, output_shape=[1,5,10],
                output_stride=[50,10,1], weight_shape=[10,15], weight_stride=[15,1], weight_offset=2,
                launches=1, library_version="12.1.3.1", capability=[8,9], capture_stream=14, launch_stream=15,
                nodes=[0,2,0], edges=[[1,2]], roots=2, kernels=2, workspace_bytes=256, branches=[
                    dict(start=0,count=3,stream=16,algorithm=[1,0,1,0,0,0,0],workspace_bytes=0,
                         alignment=[4,16,16,16]),
                    dict(start=3,count=2,stream=17,algorithm=[4,1,2,1,0,0,0],workspace_bytes=192,
                         alignment=[4,2,4,4])])
    return stage,desc


def project(stage,graph,**extras):
    return _projection_impl(stage,"prefill","down_proj",5,10,15,
                            dict(implementation="logical_graph",logical_graph=graph,**extras), lengths=(3,2),full_prompts=True)


class GraphReceipts(TestCase):
    def test_cut_down_graph_and_the_unlaunched_prompt_are_bound_separately(self):
        from dataclasses import replace
        from tools.t08_controls import CONSUMER_POLICY, CUT_DOWN_POLICY
        from tools.t08_physical import _down_decision
        stage, graph = fixture()
        stage.plan.geometry = NS(hidden_size=256,intermediate_size=768)
        stage.preparation = replace(stage.preparation, down_queries=4)
        stage.math_policy = CUT_DOWN_POLICY
        job = dict(phase="prefill",ids=[0,1],lengths=[3,2],prompts=[3,7],starts=[0,1])
        graph.update(input_shape=[1,5,768],input_stride=[3840,768,1],output_shape=[1,5,256],
                     output_stride=[1280,256,1],weight_shape=[256,768],weight_stride=[768,1],weight_offset=0)
        live = []
        for i,branch in enumerate(graph["branches"]):
            branch.update(recipe_sha256=str(i)*64,alignment=[16]*4,workspace_bytes=0 if i else 32,
                          algorithm=[21,11,1,0,0,0,20] if i else [4,1,2,1,0,0,0])
            info = deepcopy(branch)
            del info["stream"]
            live.append(dict(info,check_status=0,check_state=0,heuristic_status=0,heuristic_state=0,
                             heuristic_count=1,numerical_flags=0x20202))
        full = dict(deepcopy(live[1]),count=7)
        del full["recipe_sha256"]
        plan = dict(actual=live,prompt_queries=[full],eligible=True,reason="compatible",
                    weight_offset=0,planned_workspace_bytes=256)
        row = dict(implementation="logical_graph",logical_graph=graph,down_plan=plan)
        def run(r=row,j=job):
            return _down_decision(stage,j,r,(3,2),5,256,768)
        self.assertIs(run(),graph)
        for change in (dict(starts=[0,6]),dict(prompts=[4,7]),dict(lengths=[2,3]),dict(phase="decode")):
            with self.assertRaises(ValueError):
                run(j=dict(job,**change))
        for change in (dict(start=1),dict(count=2),dict(check_status=15),dict(alignment=[8]*4),
                       dict(heuristic_state=False),dict(recipe_sha256="1"*64)):
            with self.assertRaises(ValueError):
                run(dict(row,down_plan=dict(plan,prompt_queries=[dict(full,**change)])))
        for change in (dict(recipe_sha256="0"*64),dict(algorithm=[20,11,1,0,0,0,20]),dict(workspace_bytes=1)):
            copy = deepcopy(row)
            copy["logical_graph"]["branches"][1].update(change)
            with self.assertRaises(ValueError):
                run(copy)
        for change in (dict(vector_plan={}),dict(head_plan={}),dict(projection_stream=0)):
            with self.assertRaises(ValueError):
                run(dict(row,**change))
        stage.math_policy = CONSUMER_POLICY
        with self.assertRaises(ValueError):
            run()
        stage.math_policy = CUT_DOWN_POLICY
        for edit,reason in ((dict(algorithm=[21,11,1,0,0,0,0]),"incomplete_stage"),
                            (dict(algorithm=[20,11,1,0,0,0,20]),"config"),
                            (dict(algorithm=[21,11,2,1,0,0,20]),"split_k"),
                            (dict(workspace_bytes=1),"workspace"),(dict(numerical_flags=0x20201),"math")):
            veto = dict(plan,eligible=False,reason=reason,prompt_queries=[dict(full,**edit)])
            with self.assertRaises(ValueError):
                run(dict(row,down_plan=veto))
            linear = dict(implementation="linear",down_plan=veto)
            self.assertEqual(run(linear),dict(weight_offset=0))
            with self.assertRaises(ValueError):
                run(dict(linear,logical_graph=graph))

        stage.math_policy = MATH_POLICY
        stage.preparation = replace(stage.preparation, down_cap_bytes=48)
        with self.assertRaises((ValueError,KeyError)):
            run()
        for info in [*live,full]:
            info.update(shape_ids=[0,0],reduction_caps=[1,7])
        self.assertIs(run(),graph)
        for mode,elem in ((2,4),(4,2)):
            # Five nominal splits, only four physical partial-result planes.
            live[1].update(algorithm=[6,15,5,mode,0,0,17],workspace_bytes=2*256*4*elem)
            full.update(algorithm=list(live[1]["algorithm"]),workspace_bytes=7*256*4*elem)
            chain = dict(nodes=[2,3],grids=[[4,1,4],[8,1,1]])
            branch = graph["branches"][1]
            branch.update(algorithm=list(live[1]["algorithm"]),workspace_bytes=live[1]["workspace_bytes"],
                          reduction_chain=chain)
            plan["planned_workspace_bytes"] = 256 + branch["workspace_bytes"]
            graph.update(workspace_bytes=plan["planned_workspace_bytes"],nodes=[2,0,0,0],
                         edges=[[0,1],[2,3]],kernels=3)
            self.assertIs(run(),graph)
            for wrong in (dict(nodes=[0,1]), dict(nodes=[2,1]), dict(nodes=[3,2]),dict(nodes=[2,2]),
                          dict(grids=[[4,1,5],[8,1,1]]),dict(grids=[[4,1,4],[8,1,2]]),
                          dict(grids=[[2**31,1,4],[8,1,1]]),dict(grids=[[4,65536,4],[8,1,1]]),
                          dict(grids=[[4,1,4],[2**31,1,1]]),dict(grids=[[4,1,4],[8,65536,1]]),
                          dict(grids=[[4,1,4],[8,True,1]]),dict(extra=0)):
                branch["reduction_chain"] = dict(chain,**wrong)
                with self.assertRaises(ValueError):
                    run()
            branch["reduction_chain"] = chain
            for wrong in (dict(reduction_caps=[0,7]),dict(reduction_caps=[True,7]),
                          dict(reduction_caps=[1,1]),dict(reduction_caps=[1,8]),
                          dict(workspace_bytes=full["workspace_bytes"]-1),
                          dict(shape_ids=[1,0]),dict(shape_ids=[0,65536])):
                with self.assertRaises(ValueError):
                    run(dict(row, down_plan=dict(plan,prompt_queries=[dict(full,**wrong)])))
            # Even an internally consistent aggregate cannot trade two lanes.
            graph["branches"][0]["reduction_chain"] = deepcopy(chain)
            with self.assertRaises(ValueError):
                run()
            del graph["branches"][0]["reduction_chain"]
            self.assertIs(run(),graph)

    def test_full_input_graph_is_not_an_output_policy(self):
        from tools.t08_physical import _logical_graph
        from tools.t08_controls import SHARED_POLICY
        stage,graph = fixture()
        stage.preparation = preparation(4,4,math_policy=MATH_POLICY,max_work_item_tokens=7,
                                        prefill_chunk_tokens=5,decode_down_warp=False,logical_graph=False)
        graph["weight_offset"] = 128
        for branch in graph["branches"]:
            branch["alignment"][0] = 16
        stage.decode_down_warp = stage.decode_output_bmm = False
        stage.fusions = ()
        stage.decode_input_bmm = True
        stage.plan = NS(geometry=NS(hidden_size=15,intermediate_size=10,num_attention_heads=2,
                                    num_key_value_heads=1,head_dim=5))
        row = dict(implementation="logical_graph",logical_graph=graph)
        def run(op, lengths=(3,2)):
            return _logical_graph(stage,lengths,5,10,15,row,input_op=op)
        for op in ("gate_proj","up_proj","q_proj"):
            self.assertEqual(run(op),graph)
        for op in ("k_proj","v_proj","down_proj","o_proj","gate_up"):
            with self.assertRaises(ValueError):
                run(op)
        with self.assertRaises(ValueError):
            run("up_proj",(2,3))
        graph["weight_offset"] = 1
        for branch in graph["branches"]:
            branch["alignment"][0] = 2
        with self.assertRaises(ValueError):
            run("up_proj")
        graph["weight_offset"] = 128
        for branch in graph["branches"]:
            branch["alignment"][0] = 16
        stage.math_policy = SHARED_POLICY
        with self.assertRaises(ValueError):
            run("up_proj")
        stage.math_policy = MATH_POLICY
        stage.fusions = ("qkv",)
        with self.assertRaises(ValueError):
            run("up_proj")

    def test_mixed_generations_keep_their_own_eligibility(self):
        from tools.t08_controls import MATH_POLICY, OWNER_INPUT_POLICY, RMS_POLICY
        from tools.t08_physical import _mixed_decision
        selected = dict(count=2,alignment=[16]*4,numerical_flags=0x20202,workspace_bytes=0,
                        algorithm=[3,5,1,0,0,0,10])
        one = dict(selected,count=1,numerical_flags=0x20201)
        many = dict(selected,count=7,algorithm=[2,6,1,0,1,0,19])
        checks = [dict(count=count,check_status=0,check_state=0,workspace_bytes=0) for count in (7,1)]

        def run(ver, k, stamps):
            return _mixed_decision([one,many],selected,stamps,version=ver,k=k)

        for version in (OWNER_INPUT_POLICY,RMS_POLICY):
            self.assertEqual(run(version,384,[]),"different_recipe")
            with self.assertRaises(ValueError):
                run(version,384,checks)
        from tools.t08_controls import REDUCTION_POLICY
        for k in (8,24,32):
            self.assertEqual(run(REDUCTION_POLICY,k,[]),"different_recipe")
            self.assertEqual(run(MATH_POLICY,k,checks),"compatible")
            self.assertEqual(run(MATH_POLICY,k,[dict(checks[0],check_status=15,check_state=None,
                                                    workspace_bytes=None)]),"shape_unsupported")
            with self.assertRaises(ValueError):
                run(REDUCTION_POLICY,k,checks)
            with self.assertRaises(ValueError):
                run(MATH_POLICY,k,[])
        self.assertEqual(run(MATH_POLICY,64,[]),"different_recipe")
        self.assertEqual(run(MATH_POLICY,384,checks),"compatible")
        self.assertEqual(run(MATH_POLICY,320,[]),"different_recipe")
        with self.assertRaises(ValueError):
            run(MATH_POLICY,320,checks)
        with self.assertRaises(ValueError):
            run(MATH_POLICY,384,checks[:1])
        self.assertEqual(run(MATH_POLICY,384,[dict(checks[0],workspace_bytes=8)]),"shared_workspace")

    def test_mixed_endpoint_replay_binds_actual_selection_and_plan(self):
        from tools.t08_physical import _mixed_decision, _head_query
        from tools.t08_controls import ENDPOINT_POLICY, MIXED_POLICY
        sel = dict(start=0,count=2,alignment=[16]*4,workspace_bytes=0,algorithm=[1,0,1,0,0,0,0],
                   numerical_flags=0x20202,recipe_sha256="a"*64,heuristic_status=0,heuristic_count=1,
                   heuristic_state=0,check_status=0,check_state=0)
        head = dict(sel,count=1,numerical_flags=0x20201,recipe_sha256="b"*64)
        long = dict(sel,start=1)
        checks = dict(check_status=0,check_state=0,workspace_bytes=0)
        branches = [head,long]
        self.assertEqual(_mixed_decision(branches,sel,checks),"compatible")
        self.assertEqual(_mixed_decision(branches,sel,dict(checks,workspace_bytes=512)),"endpoint_workspace")
        miss = dict(check_status=15,check_state=None,workspace_bytes=None)
        self.assertEqual(_mixed_decision(branches,sel,miss),"shape_unsupported")
        for bad in (None, dict(miss,check_state=0),dict(miss,workspace_bytes=0),
                    dict(checks,workspace_bytes=False),dict(checks,selection=True)):
            with self.assertRaises(ValueError):
                _mixed_decision(branches,sel,bad)
        for digest in (0,True,"a"*62,"G"*64):
            with self.assertRaises(ValueError):
                _head_query(dict(head,recipe_sha256=digest),0,104,96,0,1,recipe=True)
        self.assertEqual(_mixed_decision(branches,dict(sel,recipe_sha256="c"*64),None),"different_recipe")

        stage, graph = fixture()
        stage.math_policy = MIXED_POLICY
        stage.fusions,stage.decode_head_bmm = (),True
        stage.preparation = preparation(2,2,vocab=104,logical_head=True,math_policy=MIXED_POLICY,
                                        max_context_tokens=3,max_work_item_tokens=3,prefill_chunk_tokens=2)
        stage.plan = NS(geometry=NS(hidden_size=96,vocab_size=104),aliases=(),
                        resident=[NS(weight_name="head",device_offset=0)],
                        vocab=NS(stream_lm_head=False,lm_head_name="head"))
        for lengths in ((1,1),(1,2)):
            m = sum(lengths)
            desc = dict(input_shape=[m,96],input_stride=[96,1],input_offset=0,weight_shape=[104,96],
                        weight_stride=[96,1],weight_offset=0,output_shape=[m,104],output_stride=[104,1],
                        capability=[8,9],library_version="12.1.3.1")
            actual = [dict(start=i,count=q,stream=16+i,algorithm=item["algorithm"],
                           workspace_bytes=0,alignment=[16]*4)
                      for i,(q,item) in enumerate(zip(lengths,branches,strict=True))]
            graph.update(**desc,workspace_bytes=0,branches=actual)
            plan = dict(desc,branches=branches,selected=sel,planned_workspace_bytes=0,eligible=True,
                        reason="compatible",endpoint_check=checks)
            row = dict(head_plan=plan,implementation="logical_graph",logical_graph=graph,projection_stream=15)
            def check(data):
                _projection_impl(stage,"prefill","lm_head",m,104,96,data,lengths=lengths,full_prompts=True,
                                 paired=(1,2))
            check(row)
            stage.math_policy = ENDPOINT_POLICY
            with self.assertRaises(ValueError):
                check(row)
            stage.math_policy = MIXED_POLICY
            for bad in (dict(plan,endpoint_check=None),dict(plan,selected=None),
                        dict(plan,selected=dict(sel,recipe_sha256="d"*64))):
                with self.assertRaises(ValueError):
                    check(dict(row,head_plan=bad))
            rejected = dict(plan,endpoint_check=miss,eligible=False,reason="shape_unsupported")
            check(dict(implementation="linear",head_plan=rejected,projection_stream=15))
            with self.assertRaises(ValueError):
                check(dict(row,head_plan=rejected))

            # Opaque representations may differ even across equal queries.
            # v10 requires the submitted object to match the selected source.
            stage.math_policy = MATH_POLICY
            stage.preparation = preparation(2,2,vocab=104,logical_head=True,math_policy=MATH_POLICY,
                                            max_context_tokens=3,max_work_item_tokens=3,prefill_chunk_tokens=2)
            sequence = [dict(count=v,**checks) for v in (2,1)]
            updated = dict(plan, selected=dict(sel,recipe_sha256="d"*64), shared_checks=sequence)
            del updated["endpoint_check"]
            records = [dict(a,recipe_source=src,recipe_sha256=witness*64)
                       for a,src,witness in zip(actual,("owner","selected"),("b","d"),strict=True)]
            shared = dict(row,head_plan=updated,logical_graph=dict(graph,branches=records))
            check(shared)
            # A nominal descriptor may vary the output tile and stage count.
            # The dispatched record must always use the selected descriptor.
            from tools.t08_controls import SHARED_POLICY
            nominal = [head,dict(long,algorithm=[1,2,1,0,0,0,3])]
            tiled = dict(shared,head_plan=dict(updated,branches=nominal))
            check(tiled)
            copied = [records[0],dict(records[1],algorithm=nominal[1]["algorithm"])]
            with self.assertRaises(ValueError):
                check(dict(tiled,logical_graph=dict(graph,branches=copied)))
            stage.math_policy = SHARED_POLICY
            check(shared)
            with self.assertRaises(ValueError):
                check(tiled)
            stage.math_policy = MATH_POLICY
            for invalid in ([], sequence[:1], sequence[::-1], [sequence[0],dict(count=True,**checks)],
                            [dict(count=2,**miss),sequence[1]], [sequence[0],dict(count=1,**miss)]):
                with self.assertRaises(ValueError):
                    check(dict(shared,head_plan=dict(updated,shared_checks=invalid)))
            for invalid in (dict(recipe_source="owner"),dict(recipe_sha256=long["recipe_sha256"])):
                changed = [records[0],dict(records[1],**invalid)]
                with self.assertRaises(ValueError):
                    check(dict(shared,logical_graph=dict(graph,branches=changed)))
            for change,reason in ((miss,"shape_unsupported"), (dict(checks,workspace_bytes=16),"shared_workspace")):
                transition = dict(updated, shared_checks=[dict(count=2,**change)], eligible=False, reason=reason)
                check(dict(implementation="linear",head_plan=transition,projection_stream=15))
            stage.math_policy = MIXED_POLICY

    def test_coincident_selection_rejects_extra_queries_and_partial_tickets(self):
        from tools.t08_controls import VECTOR_POLICY
        stage,graph = fixture()
        stage.fusions,stage.decode_head_bmm = (),True
        stage.preparation = preparation(2,2,vocab=10,logical_head=True,math_policy=MATH_POLICY,
                                        max_context_tokens=2,max_work_item_tokens=2,prefill_chunk_tokens=1)
        stage.plan = NS(geometry=NS(hidden_size=15,vocab_size=10),aliases=(),
                        resident=[NS(weight_name="head",device_offset=4)],
                        vocab=NS(stream_lm_head=False,lm_head_name="head"))
        graph.update(input_shape=[2,15],input_stride=[15,1],output_shape=[2,10],output_stride=[10,1])
        branches = graph["branches"]
        branches[0].update(count=1)
        branches[1].update(start=1,count=1)
        branches[1]["algorithm"][2:4] = [1,0]
        plan = {k:graph[k] for k in ("input_shape","input_stride","input_offset","output_shape","output_stride",
                                     "weight_shape","weight_stride","weight_offset","capability","library_version")}
        choices = [dict({k:v for k,v in branch.items() if k!="stream"}, numerical_flags=0x20201,
                        heuristic_status=0, heuristic_count=1, heuristic_state=0, check_status=0,
                        check_state=0) for branch in deepcopy(branches)]
        plan.update(branches=choices,selected=None,planned_workspace_bytes=256,eligible=True,reason="compatible")
        row = dict(head_plan=plan,implementation="logical_graph",logical_graph=graph,projection_stream=15)
        def check(data,complete=True):
            _projection_impl(stage,"prefill","lm_head",2,10,15,data,lengths=(1,1),full_prompts=complete)
        check(row)
        check({},False)
        with self.assertRaises(ValueError):
            check(row,False)
        for wrong in ({},dict(row,head_plan=dict(plan,selected=dict(choices[0],count=2))),
                      dict(row,logical_graph=dict(graph,launch_stream=14)),
                      dict(row,head_plan=dict(plan,branches=[choices[0]]))):
            with self.assertRaises(ValueError):
                check(wrong)
        changed=deepcopy(plan)
        changed["branches"][1]["numerical_flags"]=0x20202
        with self.assertRaises(ValueError):
            check(dict(row,head_plan=changed))
        changed.update(eligible=False,reason="different_math")
        check(dict(head_plan=changed,implementation="linear",projection_stream=15))
        stage.math_policy = VECTOR_POLICY
        check({})
        with self.assertRaises(ValueError):
            check(row)

    def test_streamed_head_geometry(self):
        from contextlib import nullcontext
        from unittest.mock import Mock
        from layer_streaming.grouped_projection import GroupedProjection
        from layer_streaming.mixed_vocab import MixedVocabStreamingRuntime as Runtime
        import torch
        runtime = NS(_closed=False, plan=NS(geometry=NS(vocab_size=17, hidden_size=3)),
                     head_staging_slots=(), device_slots=(), runtime=NS(vocab_transfer=Mock(return_value=nullcontext())),
                     _lm_head_topk=Mock())
        handle = object.__new__(GroupedProjection)
        def call(arg, counts=(3,1), phase="prefill"):
            return Runtime.lm_head_topk(runtime, torch.empty(1,sum(counts),3), packed_rows=True,
                                       projection_geometry=tuple((n,n) for n in counts),
                                       projection_phase=phase, head_graph=arg)
        complete = (handle,(3,2),17)
        cut = (handle,(3,1),(9,4),1,17)
        call(complete,complete[1])
        self.assertIs(runtime._lm_head_topk.call_args.args[-1],complete)
        for wrong in ((handle,(3,1),17),complete,cut,(*cut[:3],0,17),(*cut[:3],2,17),
                      (*cut[:-1],18),(*cut[:-1],17.0),cut[:4], (),
                      (handle,(3,True),(9,4),1,17),(*cut[:2],(2,4),1,17),(*cut[:3],False,17),
                      (*cut[:3],3,17),(*cut[:2],(9,),1,17),(*cut[:2],(9,False),1,17)):
            with self.assertRaises(ValueError):
                call(wrong)
        with self.assertRaises(ValueError):
            call(complete,complete[1],phase="decode")
        self.assertEqual(runtime.runtime.vocab_transfer.call_count,1)

    def test_head_selection_and_receipt(self):
        stage, graph = fixture()
        old = preparation(4,4,vocab=10)
        prep = preparation(4,4,vocab=10,logical_head=True)
        self.assertNotIn("logical_head", old.as_dict())
        self.assertFalse(preparation(4,1,logical_head=True).logical_head)
        self.assertFalse(preparation(4,4,max_context_tokens=2,logical_head=True).logical_head)
        self.assertFalse(preparation(4,3,page_size=1,logical_head=True).logical_head)
        self.assertEqual(prep.as_dict()["head_queries"], 5)
        self.assertEqual(prep.opaque_bytes - old.opaque_bytes, 3*64 + 64 + 2*96 + 5*8)
        self.assertEqual(prep.workspace_bytes, old.workspace_bytes)
        self.assertGreater(prep.host_reserve_bytes, old.host_reserve_bytes)
        for changes in (dict(logical_head=1), dict(final=False), dict(logical_graph=False),
                        dict(fusions=("final_head",)), dict(decode_down_warp=False), dict(decode_head_bmm=False)):
            with self.assertRaises(ValueError):
                preparation(4,4,**dict({"logical_head": True}, **changes))

        stage.preparation, stage.decode_head_bmm, stage.fusions = prep, True, ()
        stage.plan = NS(geometry=NS(hidden_size=15, vocab_size=10), aliases=(),
                        resident=[NS(weight_name="head",device_offset=4)],
                        vocab=NS(stream_lm_head=False, lm_head_name="head"))
        graph.update(input_shape=[5,15], input_stride=[15,1], output_shape=[5,10], output_stride=[10,1],
                     launch_stream=0)
        graph["branches"][1]["algorithm"][2:4] = [1,0]
        plan = {k:graph[k] for k in ("input_shape","input_stride","input_offset","output_shape","output_stride",
                                     "weight_shape","weight_stride","weight_offset","capability","library_version")}
        choices = [dict({k:v for k,v in branch.items() if k!="stream"}, numerical_flags=0x20201,
                        heuristic_status=0, heuristic_count=1, heuristic_state=0, check_status=0,
                        check_state=0) for branch in deepcopy(graph["branches"])]
        plan.update(branches=choices, selected=dict(deepcopy(choices[0]), count=2),
                    planned_workspace_bytes=256, eligible=True, reason="compatible")
        row = dict(head_plan=plan, implementation="logical_graph", logical_graph=graph, projection_stream=0)

        def verify(data, **kw):
            kwargs = dict(lengths=(3,2), full_prompts=True)
            kwargs.update(kw)
            _projection_impl(stage,"prefill","lm_head",5,10,15,data,**kwargs)

        verify(row)
        lanes = {0:15,1:14,2:16,3:17}
        _head_stream(row,lanes,(12,15),streamed=False)
        with self.assertRaises(ValueError):
            _head_stream(row,{},(12,15),streamed=True)
        with self.assertRaises(ValueError):
            _head_stream(dict(row, projection_stream=16),lanes,(12,15),streamed=False)
        stage.math_policy = PREVIOUS_MATH_POLICY
        verify({})
        with self.assertRaises(ValueError):
            verify(row)
        earlier, down = fixture()
        earlier.math_policy = PREVIOUS_MATH_POLICY
        self.assertEqual(project(earlier,down),down)
        stage.math_policy = MATH_POLICY
        for off in (dict(full_prompts=False),dict(cooperative=True),dict(lengths=(4,1))):
            with self.assertRaises(ValueError):
                verify(row,**off)
        for wrong in ({},dict(row,projection_stream=False),dict(row,projection_stream=33),
                      dict(row,head_plan=dict(plan,extra=0)),dict(row,implementation="linear"),
                      dict(row,head_plan=dict(plan,eligible=1)),dict(row,head_plan=dict(plan,weight_offset=0)),
                      dict(row,head_plan=dict(plan,planned_workspace_bytes=255))):
            with self.assertRaises(ValueError):
                verify(wrong)
        for wrong in (dict(count=True),dict(start=3),dict(numerical_flags=True),dict(numerical_flags=2**64),
                      dict(heuristic_count=0),dict(heuristic_status=False),dict(check_state=1),
                      dict(alignment=[16]*4),dict(algorithm=[1,0,1,0,2,0,1]),dict(extra=1)):
            with self.assertRaises(ValueError):
                verify(dict(row,head_plan=dict(plan,selected=dict(plan["selected"],**wrong))))
        for reason in ("branch_split_k","selected_split_k","unsupported_math","different_math"):
            decision = deepcopy(plan)
            if reason=="branch_split_k":
                decision["branches"][1]["algorithm"][2:4] = [2,1]
            elif reason=="selected_split_k":
                decision["selected"]["algorithm"][2:4] = [2,1]
            elif reason=="unsupported_math":
                decision["selected"]["numerical_flags"] = 2**32
            else:
                decision["branches"][1]["numerical_flags"] = 0x20202
            with self.assertRaises(ValueError):
                verify(dict(row,head_plan=decision))
            decision.update(eligible=False,reason=reason)
            linear = dict(implementation="linear", head_plan=decision, projection_stream=0)
            verify(linear)
            with self.assertRaises(ValueError):
                _head_stream(dict(linear,projection_stream=12),{},(12,15),streamed=False)
            with self.assertRaises(ValueError):
                verify(dict(linear,logical_graph=graph))
            with self.assertRaises(ValueError):
                verify(dict(linear,head_plan=dict(decision,reason="compatible")))
        different = deepcopy(graph)
        different["branches"][1]["algorithm"][0] += 1
        with self.assertRaises(ValueError):
            verify(dict(row,logical_graph=different))
        # A fragmented diagnostic can have no delivered ordinary endpoint.
        stage.preparation = preparation(4,4,vocab=10,logical_head=True,fragment_head=True)
        partial = deepcopy(row)
        plan = partial["head_plan"]
        plan.update(selected=None, selected_count=0, logical_lengths=[4,8],
                    cut=[dict(choices[0],count=i) for i in (3,2)],
                    full=[dict(choices[0],count=i) for i in (4,8)])
        for group in (plan,partial["logical_graph"]):
            for branch, length in zip(group["branches"],(4,8)):
                branch.update(logical=length,logical_workspace_bytes=branch["workspace_bytes"])
        def check_cut(data, delivered=0):
            verify(data, full_prompts=False, fragment=((4,8),delivered))
        with self.assertRaises(ValueError):
            check_cut(partial)
        stage.math_policy = FRAGMENT_POLICY
        check_cut(partial)
        for wrong in (dict(selected=choices[0]),dict(selected_count=False),dict(logical_lengths=[4,9]),
                      dict(cut=[]),dict(full=plan["cut"])):
            with self.assertRaises(ValueError):
                check_cut(dict(partial,head_plan=dict(plan,**wrong)))
        selected = dict(plan,selected_count=1,selected=dict(choices[0],count=1))
        check_cut(dict(partial,head_plan=selected),1)
        with self.assertRaises(ValueError):
            check_cut(dict(partial,head_plan=selected))
        unsupported = deepcopy(plan)
        unsupported.update(planned_workspace_bytes=None,eligible=False,reason="shape_unsupported")
        branch = unsupported["branches"][1]
        branch.update(check_status=15,check_state=None,workspace_bytes=None)
        linear = dict(implementation="linear",head_plan=unsupported,projection_stream=0)
        check_cut(linear)
        for key,val in (("check_status",13),("check_state",0),("workspace_bytes",0),("logical",2)):
            wrong = deepcopy(linear)
            wrong["head_plan"]["branches"][1][key] = val
            with self.assertRaises(ValueError):
                check_cut(wrong)
        stage.math_policy = MATH_POLICY
        stage.preparation = prep
        stage.plan.vocab.stream_lm_head = True
        with self.assertRaises(ValueError):
            verify(row)
        streamed = deepcopy(row)
        streamed["projection_stream"] = streamed["logical_graph"]["launch_stream"] = 15
        streamed["head_plan"]["selected"]["alignment"][0] = 16
        for block in (streamed["head_plan"],streamed["logical_graph"]):
            block["weight_offset"] = 0
            for part in block["branches"]:
                part["alignment"][0] = 16
        verify(streamed)
        _head_stream(streamed,{},(12,15),streamed=True)

    def test_policy_generation_and_exact_reserve(self):
        stage,_ = fixture()
        opened = dict(math_policy=MATH_POLICY,preparation=stage.preparation.as_dict())
        load = dict(math_policy=MATH_POLICY)
        _math_receipts(stage,opened,load)
        for row,receipt in (({},load),(opened,{}),(dict(opened,preparation={}),load),
                (opened,dict(load,preparation={})),(dict(opened,math_policy="older"),load)):
            with self.assertRaises(ValueError):
                _math_receipts(stage,row,receipt)
        for foreign in (None, MATH_POLICY, PREVIOUS_MATH_POLICY, False, {}):
            for rows in ((dict(opened,prior_policy=foreign),load),
                         (opened,dict(load,prior_policy=foreign)),
                         (dict(opened,prior_policy=foreign),dict(load,prior_policy=foreign))):
                with self.assertRaises(ValueError):
                    _math_receipts(stage,*rows)
        for key,v in opened["preparation"].items():
            if type(v) is int:
                swapped = deepcopy(opened)
                swapped["preparation"][key] = float(v)
                with self.subTest(key=key), self.assertRaises(ValueError):
                    _math_receipts(stage,swapped,load)
        stage.preparation=stage.math_policy=None
        _math_receipts(stage,{}, {})
        with self.assertRaises(ValueError):
            _math_receipts(stage,opened,load)

    def test_one_live_row_per_decode_owner(self):
        stage,graph = fixture()
        graph.update(input_shape=[1,2,15],input_stride=[30,15,1],output_shape=[1,2,10],
                     output_stride=[20,10,1])
        graph["branches"][0].update(count=1)
        graph["branches"][1].update(start=1,count=1)
        def replay(lengths, planned):
            return _projection_impl(stage,"decode","down_proj",2,10,15,planned,lengths=lengths)
        row = dict(implementation="logical_graph",logical_graph=graph)
        self.assertIs(replay((1,1),row),graph)
        for wrong in ((1,2),(2,),(0,2)):
            with self.assertRaises(ValueError):
                replay(wrong,row)
        for wrong in ({},dict(row,down_warp={}),dict(row,head_plan={})):
            with self.assertRaises(ValueError):
                replay((1,1),wrong)
        stage.math_policy = FRAGMENT_POLICY
        self.assertIs(replay((1,1),row),graph)
        stage.math_policy = PREVIOUS_MATH_POLICY
        with self.assertRaises(ValueError):
            replay((1,1),row)

    def test_qkv_receipts_bind_true_cut_count_and_caller_stream(self):
        from tools.t08_physical import _logical_graph
        stage, graph = fixture()
        stage.decode_down_warp = stage.decode_output_bmm = False
        stage.decode_input_bmm = True
        stage.fusions = ()
        stage.plan.geometry.hidden_size = 15
        stage.preparation = preparation(4,4,logical_qkv=True)
        for branch, original in zip(graph["branches"], (7,2), strict=True):
            branch.update(logical=original, logical_workspace_bytes=branch["workspace_bytes"],
                          heuristic_status=0, heuristic_count=1, heuristic_state=0,
                          check_status=0, check_state=0)
        direct = deepcopy(graph)
        for key in ("capture_stream", "nodes", "edges", "roots", "kernels"):
            del direct[key]
        direct.update(input_shape=[1,3,15], input_stride=[45,15,1], output_shape=[1,3,10],
                      output_stride=[30,10,1], workspace_bytes=0, matmul_status=0,
                      branches=[dict(direct["branches"][0],stream=15)])
        seen = {}
        for item, kind, rows, logical in ((graph, "logical_graph", (3,2), (7,2)),
                                          (direct, "logical_lt", (3,), (7,))):
            def replay(desc, **extra):
                return _logical_graph(stage, rows, sum(rows), 10, 15,
                                      dict(implementation=kind, **{kind:desc}, **extra), logical=logical)
            self.assertIs(replay(item), item)
            _graph_streams(item,seen,(12,15))
            with self.assertRaises(ValueError):
                _graph_streams(item,seen,(12,16))
            with self.assertRaises(ValueError):
                replay(item,head_plan={})
            stage.math_policy = FRAGMENT_POLICY
            with self.assertRaises(ValueError):
                replay(item)
            stage.math_policy = MATH_POLICY
            stage.fusions = ("gate_up",)
            with self.assertRaises(ValueError):
                replay(item)
            stage.fusions = ()
            for key, value in (("check_status",15), ("check_state",True), ("heuristic_count",0),
                               ("logical_workspace_bytes",-1), ("stream",14), ("logical",6),
                               ("algorithm",[]), ("alignment",[16]*4)):
                bad = deepcopy(item)
                bad["branches"][0][key] = value
                with self.subTest(kind=kind,key=key), self.assertRaises(ValueError):
                    replay(bad)
            for extra in (dict(input_offset=1),dict(matmul_status=15),dict(workspace_bytes=11)):
                with self.assertRaises(ValueError):
                    replay(dict(item,**extra))
            with self.assertRaises(ValueError):
                _projection_impl(stage,"prefill","k_proj",sum(rows),10,15,{kind:item},lengths=rows)

    def test_directed_chains_and_operands(self):
        stage, graph = fixture()
        self.assertEqual(project(stage,graph),graph)
        swizzle = deepcopy(graph)
        swizzle["branches"][0]["algorithm"][4] = 1
        self.assertEqual(project(stage,swizzle),swizzle)
        for bad in (dict(launches=True),dict(kernels=1),dict(weight_offset=1),dict(input_offset=2),
                    dict(nodes=[0,0,0]),dict(nodes=[0,2,1]),dict(nodes=[False,2,0]),dict(edges=[[2,2]]),
                    dict(edges=[[1,0],[1,2]]),dict(edges=[[0,2],[1,2]]),dict(edges=[[True,2]]),
                    dict(edges=[[2,4]]),dict(edges=[[0,2]]),dict(nodes=[0,0,0,0],edges=[[0,1],[1,0]]),
                    dict(input_stride=[75,16,1]),dict(output_shape=[1,4,10]),dict(workspace_bytes=False),
                    dict(capture_stream=15),dict(extra=None),dict(capability=[8,8])):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                project(stage,dict(graph,**bad))
        for bad in (dict(start=0),dict(count=True),dict(stream=14),dict(stream=16),dict(stream=2**64),
                    dict(algorithm=[1,0,1,3,0,0,0]),dict(algorithm=[1,0,1,1,0,0,2**31]),
                    dict(algorithm=[1,0,1,0,2,0,0]),dict(algorithm=[1,0,1,0,2**31-1,0,0]),
                    dict(algorithm=[True]*7),dict(workspace_bytes=WORKSPACE_PER_STREAM+1),
                    dict(alignment=[4,2,4,2]),dict(extra=0)):
            clone=deepcopy(graph)
            clone["branches"][1].update(bad)
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                project(stage,clone)
        with self.assertRaises(ValueError):
            project(stage,graph,down_warp={})
        with self.assertRaises(ValueError):
            _projection_impl(stage,"prefill","down_proj",5,10,15,{},lengths=(3,2),full_prompts=True)
        _projection_impl(stage,"prefill","down_proj",5,10,15,{},lengths=(5,))
        stage.math_policy=None
        with self.assertRaises(ValueError):
            project(stage,graph)
        _projection_impl(stage,"prefill","down_proj",5,10,15,{},lengths=(3,2))

    def test_launch_uses_weight_consumer_and_rank_lanes(self):
        _,graph=fixture()
        history={}
        _graph_streams(graph,history,(12,15))
        _graph_streams(graph,history,(12,15))
        for wrong in ((12,14),(14,15),(16,15)):
            with self.assertRaises(ValueError):
                _graph_streams(graph,history,wrong)
        for key in ("capture_stream","launch_stream"):
            with self.assertRaises(ValueError):
                _graph_streams(dict(graph,**{key:25}),history,None)
        graph["branches"][1]["stream"]=23
        with self.assertRaises(ValueError):
            _graph_streams(graph,history,None)

    def test_graph_requires_complete_prompts_even_for_full_diagnostic_rows(self):
        work = dict(phase="prefill", ids=[7,11], starts=[0,0], lengths=[3,2],
                    prompts=[3,2], head_rows=list(range(5)))
        self.assertTrue(_full_prompts(work))
        self.assertTrue(_full_prompts(dict(work,head_rows=[2,4])))
        self.assertTrue(_full_prompts(dict(work,lengths=[1,1],prompts=[1,1])))
        for change in (dict(phase="decode"), dict(prompts=[3,3]), dict(starts=[0,1],prompts=[3,3]),
                       dict(ids=[7]), dict(prompts=[3,9])):
            with self.subTest(change=change):
                self.assertFalse(_full_prompts(dict(work,**change)))
        stage, graph = fixture()
        row = dict(implementation="logical_graph",logical_graph=graph)
        with self.assertRaises(ValueError):
            _projection_impl(stage,"prefill","down_proj",5,10,15,row,lengths=(3,2))
        _projection_impl(stage,"prefill","down_proj",5,10,15,{},lengths=(3,2))
        with self.assertRaises(ValueError):
            _projection_impl(stage,"prefill","lm_head",5,10,15,row,lengths=(3,2))
        with self.assertRaises(ValueError):
            project(stage,graph,projection_stream=15)

    def test_unused_singleton_stride_and_address_bound(self):
        stage, desc = fixture()
        k = 2**29
        stage.plan.geometry.intermediate_size = k
        desc.update(input_shape=[1,5,k],input_stride=[5*k,k,1],weight_shape=[10,k],weight_stride=[k,1])
        desc["branches"][1]["alignment"][1] = 16
        def call():
            return _projection_impl(stage,"prefill","down_proj",5,10,k,
                                    dict(implementation="logical_graph",logical_graph=desc),lengths=(3,2),full_prompts=True)
        self.assertEqual(call(),desc)
        desc["weight_offset"] = 2**62+2
        with self.assertRaises(ValueError):
            call()
