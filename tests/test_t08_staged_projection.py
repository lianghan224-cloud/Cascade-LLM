"""A single cooperative launch after a bounded number of value-free observations."""
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

from layer_streaming.fused_head_kernel import identity
from layer_streaming.projection_budget import prepare
from layer_streaming.vector_layout import StageScope, _prefill, stage_reason
from tools.t08_controls import MATH_POLICY, STAGE_POLICY
from tools.t08_physical import _staged_projection


def budget(**changes):
    args = dict(final=True, fusions=("final_head",), max_batch_size=3, page_count=6, page_size=2,
                max_context_tokens=31, decode_input_bmm=False, decode_head_bmm=False, decode_o_lt=False,
                decode_down_warp=True, logical_graph=True, math_policy=MATH_POLICY,
                prefill_chunk_tokens=7, max_work_item_tokens=16)
    g = NS(intermediate_size=128,hidden_size=changes.pop("k",96), vocab_size=changes.pop("n",104))
    plan = NS(geometry=g,vocab=NS(stream_lm_head=changes.pop("streamed",False),chunk_rows=8),
              slot_bytes=changes.pop("slot",32*96*2))
    return prepare(plan, **dict(args,**changes))


def query(m):
    return dict(start=0,count=m,alignment=[16]*4,algorithm=[17,15,1,0,0,0,7],
                workspace_bytes=0,numerical_flags=0x20202,heuristic_status=0,heuristic_state=0,
                heuristic_count=1,check_status=0,check_state=0)


class StagedProjection(TestCase):
    def test_reservation(self):
        base = dict(math_policy=STAGE_POLICY)
        self.assertEqual(budget(**base).stage_lookups,0)
        full = budget(vector_head=True)
        self.assertEqual((full.stage_lookups,full.head_queries,full.vector_lookups),(7,7,2))
        self.assertEqual(full.workspace_bytes,budget(**base).workspace_bytes)
        from tools.t08_controls import CONSUMER_POLICY, CUT_DOWN_POLICY
        previous = budget(math_policy=CONSUMER_POLICY,vector_head=True)
        self.assertEqual(previous.opaque_bytes,budget(**base,vector_head=True).opaque_bytes)
        self.assertEqual(previous.host_reserve_bytes-budget(**base,vector_head=True).host_reserve_bytes,5*8192)
        # Three live owners, two cuts. The nominal descriptors are temporary,
        # while the five query receipts coexist. No additional CUDA scratch.
        self.assertEqual(full.down_queries,5)
        old = budget(math_policy=CUT_DOWN_POLICY,vector_head=True)
        extra = 2*(64+96)+5*8
        self.assertEqual(old.opaque_bytes-previous.opaque_bytes,extra)
        self.assertEqual(old.host_reserve_bytes-previous.host_reserve_bytes,5*8192+extra)
        self.assertEqual(full.down_cap_bytes,5*12)
        extra += 5*12
        self.assertEqual(full.opaque_bytes-previous.opaque_bytes,extra)
        self.assertEqual(full.host_reserve_bytes-previous.host_reserve_bytes,5*8192+extra)
        self.assertEqual(budget(streamed=True,slot=112*96*2).head_queries,7)
        for opts in (dict(final=False),dict(n=103),dict(k=104),dict(fusions=()),
                     dict(max_context_tokens=1),dict(streamed=True),dict(page_count=1,page_size=1)):
            self.assertNotIn("stage_lookups",budget(**opts).as_dict())
        self.assertEqual(budget(max_work_item_tokens=3).stage_lookups,3)
        self.assertEqual(budget(page_size=1,page_count=5).stage_lookups,5)
        self.assertEqual(budget(max_context_tokens=2).stage_lookups,2)
        one = budget(max_context_tokens=2,max_batch_size=1)
        self.assertEqual((one.stage_lookups,one.streams,one.workspace_bytes,one.max_decode),(1,1,0,0))
        for args in (dict(max_work_item_tokens=True),dict(prefill_chunk_tokens=0)):
            with self.assertRaises(ValueError):
                budget(**args)

    def test_interior_and_delivery_index_budget(self):
        from tools.t08_controls import MMA_POLICY
        for opts in (dict(max_context_tokens=2), dict(max_work_item_tokens=1),
                     dict(max_batch_size=1,prefill_chunk_tokens=1),dict(math_policy=MMA_POLICY),
                     dict(page_count=2,page_size=1),dict(streamed=True)):
            self.assertNotIn("selection_bytes", budget(**opts).as_dict())
        self.assertEqual(budget().selection_bytes,24)
        self.assertEqual(budget(prefill_chunk_tokens=1).selection_bytes,16)
        self.assertEqual(budget(page_count=4,page_size=1).selection_bytes,8)
        self.assertEqual(budget(max_work_item_tokens=2).selection_bytes,8)
        self.assertEqual(budget(page_count=3,page_size=2).selection_bytes,16)
        self.assertEqual(budget().workspace_bytes,budget(math_policy=MMA_POLICY).workspace_bytes)
        self.assertEqual(budget().check_count,budget(math_policy=MMA_POLICY).check_count)

    def test_disjoint_projection_scope(self):
        from layer_streaming.rms_layout import plan
        from dataclasses import replace
        scope = StageScope((19,17),(19,21),1,5)
        def order(k, rows):
            return plan("prefill",k,scope.lengths,(0,0),scope.prompts,(18,),head_rows=rows)
        full = tuple(range(36))
        for k, separate in ((192,False),(256,True)):
            rms = order(k,full)
            self.assertEqual(not rms.eligible,separate)
            bound = scope.for_output(36,rms)
            self.assertEqual(bound.shapes(36),(36,19,17,21))
            self.assertEqual(scope.shapes(36),())
            self.assertIs(scope.for_output(1,order(k,(18,))),scope)
            actual = bound.partition_fields(rms.eligible)["partition"]
            self.assertEqual((actual["selection_bytes"],actual["separate"]),(8,separate))
            self.assertTrue(actual["interior_rms"]["eligible"])
            over = replace(scope,prompts=(19,full[-1]+2))
            self.assertIs(over.for_output(36,rms),over)
            with self.assertRaises(ValueError):
                bound.shapes(1)
            with self.assertRaises(ValueError):
                bound.for_output(36,rms)
            with self.assertRaises(ValueError):
                scope.for_output(36,replace(rms,active=rms.active+1))
            self.assertIs(scope.for_output(36,replace(rms,reason="owner_order")),scope)
        self.assertEqual(identity(partitioned=True)["symbols"],["partitioned_mma_head"])
        for args in (dict(vector=True),dict(staged=True,ordered=True)):
            with self.assertRaises(ValueError):
                identity(partitioned=True,**args)
        with self.assertRaises(ValueError):
            identity(partitioned=1)

    def test_participating_intervals_keep_full_origins(self):
        from layer_streaming.rms_layout import plan, interior_intervals
        def scope(q,p,s,ends,k=256):
            order = plan("prefill",k,q,s,p,ends,head_rows=tuple(range(sum(q))))
            old = StageScope(q,p,len(ends),2*len(q)+1)
            return order, old, old.for_output(sum(q),order,starts=s)

        # An owner outside the interior needs no long prompt descriptor.
        order, old, new = scope((1,16),(1024,16),(1023,0),(0,16))
        self.assertEqual(order.reason,"owner_order")
        self.assertEqual(old.for_output(17,order).shapes(17),())
        self.assertEqual(new.shapes(17),(17,16))
        part = new.partition_fields(order.eligible)["partition"]
        self.assertEqual((part["interior_owners"],part["count"],part["separate"]),(1,2,True))
        self.assertEqual(tuple(interior_intervals(new.lengths,new.starts,new.prompts)),((1,16,0,16),))
        with self.assertRaises(ValueError):
            old.for_output(17,None,starts=(1023,0))
        for starts in ((1023,), (1022,0), (1023,True), (1024,0)):
            with self.assertRaises(ValueError):
                old.for_output(17,order,starts=starts)

        # Excluding one owner must not hide a second conflict or displace
        # the origin, original prompt width or start of a surviving owner.
        for q,p,s,end in [((1,15),(1,15),(0,0),(0,15)),
                          ((1,9),(1,11),(0,2),(0,9)),
                          ((1,1,16),(17,11,16),(16,0,0),(0,17))]:
            _, old, new = scope(q,p,s,end)
            self.assertIs(old,new)

        # Incomplete single-token owners still participate. One query
        # per distinct count, including the still-live single-row shape.
        order, old, new = scope((1,2,1),(1,2,3),(0,0,0),(0,2))
        self.assertEqual(new.shapes(4),(4,2,1,3))
        self.assertEqual(new.partition_fields(order.eligible)["partition"]["interior_owners"],2)
        self.assertIs(old.for_output(2,order,starts=(0,0,0)),old)

    def test_captured_sm89_attributes(self):
        from tools.t08_physical import _observation
        peak = dict(nodes=1,edges=0,status=0,kind=0,grid=[2**31-1,65535,65535],
                    block=[8,2,64],shared=101376)
        for control in (peak, dict(peak,shared=0,block=[512,1,1],static_shared=101376)):
            self.assertEqual(_observation(control,static=True),control)
        for delta in (dict(grid=[2**31,1,1]),dict(grid=[1,65536,1]),dict(grid=[1,1,65536]),
                      dict(block=[1,1,65]),dict(block=[16,2,64]),dict(shared=101377),
                      dict(shared=0,block=[512,1,1],static_shared=101377),
                      dict(shared=0,block=[512,1,1])):
            with self.assertRaises(ValueError):
                _observation(dict(peak,**delta),static=True)

    def test_physical_storage_limits(self):
        self.assertEqual(StageScope((3,5,2),(4,9,7),0,7).shapes(10),(10,3,5,2,4,9,7))
        self.assertEqual(StageScope((1,1),(1,2),2,2).shapes(2),(2,1))
        self.assertEqual(StageScope((2,),(3,),0,1).shapes(2),())
        for m in (2,4):
            self.assertEqual(StageScope((1,2,1),(1,2,3),2,7).shapes(m),())
        for opts in (((1,2),(2,1),0,3),((1,2),(1,2),0,2),((1,2),(1,2),True,3)):
            with self.assertRaises(ValueError):
                StageScope(*opts).shapes(3)
        for alg, why in (([11,15,1,0,1,0,16],"incomplete_stage"),([0,7,1,0,1,0,32],"incomplete_stage"),
                         ([0,7,2,1,0,0,7],"split_k")):
            self.assertEqual(stage_reason(96,dict(query(1),algorithm=alg)),why)
        self.assertEqual(stage_reason(96,dict(query(1),workspace_bytes=1)),"workspace")
        self.assertEqual(stage_reason(96,dict(query(1),numerical_flags=0x20201)),"math")
        self.assertIsNone(stage_reason(96,query(1)))
        self.assertEqual(identity(ordered=True,staged=True)["symbols"],["logical_staged_mma_head"])
        for delta in (dict(vector=True,ordered=True),dict(ordered=False),dict(ordered=1)):
            with self.assertRaises(ValueError):
                identity(staged=True,**delta)

    def test_observations_and_replay(self):
        class Buffer:
            shape = (104,96)
            def __init__(self,size):
                self.size = size
            def __len__(self):
                return self.size
            def data_ptr(self):
                return 256
            def element_size(self):
                return 2
            def storage_offset(self):
                return 0
            def stride(self):
                return (96,1)
            def __getitem__(self, item):
                return (item[-1] if type(item) is tuple else item).stop

        seen = dict(nodes=1,edges=0,status=0,kind=0,grid=[3,1,1],block=[128,1,1],shared=4096)
        rec, fail = [], None
        def prepare_one(stack,norm,weight,scores,widths,*,receipts):
            m, = widths
            self.assertEqual((norm,scores),(m,m))
            self.assertEqual(len(rec) % 2,0)
            rec.append(m)
            stack.callback(rec.append,-m)
            receipt = query(m)
            if m == fail:
                receipt["numerical_flags"] = 0x20201
            receipts.append(receipt)
            return [(NS(value=13),)],[],0
        handle = NS(capacity=3,_prepare=prepare_one)
        stage = NS(preparation=budget(),math_policy=MATH_POLICY,plan=NS(geometry=NS(vocab_size=104,hidden_size=96),
                      vocab=NS(stream_lm_head=True)),decode_head_bmm=False)
        job = dict(lengths=(2,3),starts=(0,0),prompts=(4,5),valid_rows=())
        scope = StageScope(job["lengths"],job["prompts"],0,7)
        def replay(plan):
            row = dict(detail=dict(stage_plan=plan,rms_launch=dict(stream=2)))
            _staged_projection(stage,job,row,5,NS(eligible=True))
        def measure():
            return _prefill(handle,Buffer(5),Buffer(104),Buffer(5),2,scope,True)
        with patch("layer_streaming.vector_layout._observe",return_value=seen) as observe:
            a = measure()
            self.assertEqual(rec,[5,-5,2,-2,3,-3,4,-4])
            self.assertEqual(observe.call_count,4)
            replay(a)
            self.assertTrue(a["eligible"])
            for delta in (dict(instantiated=True),dict(submitted=0),dict(query_stream=2),dict(eligible=False),
                          dict(weight_offset=128),dict(reason="math"),dict(k=128),dict(queries=a["queries"][:-1])):
                with self.assertRaises(ValueError):
                    replay(dict(a,**delta))
            for key,change in (("selected",dict(check_status=True)),("selected",dict(count=3)),
                               ("observed",dict(shared=0)),("observed",dict(block=[1025,1,1]))):
                item = deepcopy(a)
                item["queries"][1][key].update(change)
                with self.assertRaises(ValueError):
                    replay(item)
            fail = 2
            b = measure()
            replay(b)
            self.assertEqual((b["reason"],len(b["queries"]),observe.call_count),("math",2,5))
            with self.assertRaises(ValueError):
                replay(dict(b,queries=b["queries"]+a["queries"][2:]))
            observe.side_effect = RuntimeError
            with self.assertRaises(RuntimeError):
                measure()
            self.assertEqual(rec[-2:],[5,-5])

            # A valid row shares storage with neither the owner nor the
            # packed query. Both terminal domains keep the scalar warp.
            from layer_streaming.rms_layout import plan
            from tools.t08_controls import MMA_POLICY
            observe.side_effect = None
            fail = None
            job.update(valid_rows=(1,), head_rows=tuple(range(5)), prompts=(2,5))
            rms = plan("prefill",96,(2,3),(0,0),(2,5),(1,),head_rows=job["head_rows"])
            scope = StageScope((2,3),(2,5),1,7).for_output(5,rms)
            def verify_partition(a):
                row = dict(detail=dict(stage_plan=a,rms_launch=dict(stream=2)))
                _staged_projection(stage,job,row,5,rms)
            a = measure()
            self.assertEqual([r["selected"]["count"] for r in a["queries"]],[5,2,3])
            self.assertEqual(a["partition"]["selection_bytes"],8)
            verify_partition(a)
            for delta in (dict(count=True),dict(interior_rms={}),dict(separate=0),
                          dict(selection_bytes=0),dict(source="head_rows")):
                with self.assertRaises(ValueError):
                    verify_partition(dict(a,partition=dict(a["partition"],**delta)))
            stage.math_policy = MMA_POLICY
            with self.assertRaises(ValueError):
                verify_partition(a)
            stage.math_policy = MATH_POLICY
            fail = 2
            veto = measure()
            verify_partition(veto)
            self.assertFalse(veto["eligible"])
            self.assertEqual(veto["partition"],a["partition"])
