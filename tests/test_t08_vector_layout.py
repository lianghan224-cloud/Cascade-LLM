"""Descriptor, release and replay controls. CUDA results require the device suite."""
import ctypes as ct
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock

from layer_streaming.vector_layout import _observe, _Params, _geometry, layout, sensitive
from tests.test_t08_graph_receipts import fixture
from tests.test_t08_preparation import preparation
from tools.t08_controls import FRAGMENT_POLICY, FULL_HEAD_POLICY, MATH_POLICY, VARLEN_POLICY
from tools.t08_physical import _projection_impl


class Descriptors(TestCase):
    def setUp(self):
        self.count, self.edges, self.kind, self.failure = 1, 0, 0, ""
        self.calls = []
        self.handle = NS(_op=None, _handle=None,
                         _driver=NS(call=self.capture, _api=NS(cuGraphKernelNodeGetParams_v2=Mock())),
                         _lib=NS(call=Mock(return_value=0)))
        self.plan = (ct.c_void_p(13), None, 1, 2, 3, 4, 5, 6,
                     NS(workspace=0, algo=ct.c_uint()), 0)

    def capture(self, step, *args):
        self.calls.append(step)
        if step == "StreamEndCapture":
            args[1]._obj.value = 100
        if self.failure == step:
            raise RuntimeError(step)
        if step == "GraphGetNodes":
            args[-1]._obj.value = self.count
            if args[1] is not None:
                args[1]._obj.value = 101
        elif step == "GraphGetEdges":
            args[-1]._obj.value = self.edges
        elif step == "GraphNodeGetType":
            args[1]._obj.value = self.kind
        elif step == "GraphKernelNodeGetParams_v2":
            p = args[1]._obj
            p.block[:], p.grid[:], p.shared = (8,4,1), (5,1,1), 1024

    def test_query_never_launches(self):
        self.assertEqual(ct.sizeof(_Params),72)
        observed = _observe(self.handle,self.plan)
        self.assertEqual(observed,dict(nodes=1,edges=0,kind=0,status=0,grid=[5,1,1],
                                       block=[8,4,1],shared=1024))
        self.assertEqual(self.calls,["StreamBeginCapture_v2","StreamEndCapture",
                                    "GraphGetNodes","GraphGetEdges","GraphGetNodes",
                                    "GraphNodeGetType","GraphKernelNodeGetParams_v2","GraphDestroy"])
        self.handle._lib.call.assert_called_once()
        for nodes, edges, kind in ((2,1,0),(3,2,2),(1,0,2)):
            self.count, self.edges, self.kind = nodes, edges, kind
            self.calls.clear()
            details = _observe(self.handle,self.plan)
            self.assertEqual(_geometry(details,17,32),0)
            self.assertNotIn("GraphKernelNodeGetParams_v2", self.calls)
            self.assertEqual(self.calls[-1],"GraphDestroy")

    def test_captured_resources_on_failure(self):
        for error in ("StreamEndCapture","GraphGetNodes","GraphGetEdges","GraphNodeGetType",
                      "GraphKernelNodeGetParams_v2","GraphDestroy","no_nodes","Matmul","status"):
            self.calls.clear()
            self.failure = error
            self.count = int(error != "no_nodes")
            self.handle._lib.call.side_effect = RuntimeError() if error=="Matmul" else None
            self.handle._lib.call.return_value = int(error=="status")
            with self.subTest(error=error), self.assertRaises(RuntimeError):
                _observe(self.handle,self.plan)
            self.assertEqual(self.calls.count("StreamEndCapture"),1)
            self.assertEqual(self.calls.count("GraphDestroy"),1)
            self.assertNotIn("GraphLaunch",self.calls)
        self.calls.clear()
        self.plan[-2].workspace=256
        with self.assertRaises(RuntimeError):
            _observe(self.handle,self.plan)
        self.assertFalse(self.calls)

    def test_subgroup_layout(self):
        for x,y,z in ((2,16,1),(4,8,1),(8,4,1),(16,2,1),(1,32,1),(32,1,1),(8,8,1),
                      (32,4,1),(4,4,1),(8,4,2),(16,8,1)):
            n=37
            grid=[(n+y-1)//y,1,1]
            data=dict(block=[x,y,z],grid=grid,kind=0)
            self.assertEqual(_geometry(data,n,32),x if x in (2,4,8,16) and x*y*z==32 else 0)
            self.assertEqual(_geometry(dict(data,grid=[grid[0],2,1]),n,32),0)

    def test_staging_subgroups_and_unrecognized_shapes(self):
        align = [16]*4
        for x,y in ((2,64),(4,16),(8,8),(16,4),(32,4)):
            for n,k in ((39,19),(40,96)):
                shared = 4*(x+1)*y
                full = shared+2*x*((k+x-1)//x)
                seen = dict(kind=0,block=[x,y,1],grid=[(n+y-1)//y,1,1],shared=shared)
                self.assertEqual(layout(dict(seen,shared=full),n,k,32,align),("staged_vector",x))
                if x < 32:
                    self.assertEqual(layout(seen,n,k,32,align),("cyclic_subgroup",x))
                else:
                    reason = ("check_alignment",32) if n%8 == k%8 == 0 else ("scalar_pitch",0)
                    self.assertEqual(layout(seen,n,k,32,align),reason)
                    self.assertEqual(layout(seen,n,k,32,[8,16,16,16]),("scalar_pitch",0))
                for delta in (dict(block=[x,y,2]),dict(block=[3,32,1]),dict(grid=[1,2,1]),
                              dict(shared=shared+1),dict(shared=full-1),dict(kind=2)):
                    self.assertEqual(layout(dict(seen,**delta),n,k,32,align),("other_layout",0))

    def test_ordered_tiles_are_bound_to_both_shared_extents(self):
        from layer_streaming.vector_layout import traversal
        for tile in (256,512):
            dims = dict(kind=0,grid=[10,1,1],block=[128,1,1],shared=0,static_shared=4*(tile+128))
            mode = layout(dims,73,389,32,[16]*4)
            self.assertEqual(mode,("ordered_tiles",16))
            self.assertEqual(traversal(*mode,dims),dict(k_stride=16,k_tile=tile))
            for change in (dict(block=[64,2,1]),dict(block=[128,1,2]),dict(shared=4),
                           dict(static_shared=dims["static_shared"]+1),dict(static_shared=128*4),
                           dict(grid=[9,1,1])):
                self.assertEqual(layout(dict(dims,**change),73,389,32,[16]*4),("other_layout",0))

    def test_vector_alignment_uses_only_custom_field_change(self):
        baseline = dict(numerical_flags=0x20201, workspace_bytes=0,
                        alignment=[16]*4,algorithm=[1,0,1,0,0,1,0])
        for index in range(7):
            other = deepcopy(baseline)
            other["algorithm"][index] += 17
            self.assertIs(sensitive(baseline,other),index == 5)
            for change in (dict(alignment=[2]*4),dict(workspace_bytes=1),dict(numerical_flags=1)):
                self.assertFalse(sensitive(baseline,dict(other,**change)))
        self.assertFalse(sensitive(baseline,baseline))

    def test_vector_contrast_replay(self):
        stage,_ = fixture()
        n,k = 40,96
        stage.plan = NS(vocab=NS(stream_lm_head=True),geometry=NS(vocab_size=n,hidden_size=k))
        stage.decode_head_bmm = False
        stage.fusions = ("final_head",)
        args = dict(vector_head=True,decode_head_bmm=False,fusions=stage.fusions,vocab=n)
        stage.preparation = preparation(2,2,**args)
        observed = dict(nodes=1,edges=0,kind=0,status=0,grid=[10,1,1],block=[32,4,1],shared=528)
        choice = dict(start=0,count=1,alignment=[16]*4,algorithm=[7,0,1,0,0,20,0],
                      workspace_bytes=0,numerical_flags=0x20201,heuristic_status=0,heuristic_state=0,
                      heuristic_count=1,check_status=0,check_state=0)
        alt = dict(choice,algorithm=[7,0,1,0,0,18,0],minimum_alignment=[2]*4,preference_alignment=[2]*4)
        call = dict(stream=0,processors=24,occupancy=2,blocks=5,status=0)
        common = dict(library_version="12.1.3.1",capability=[8,9],warp=32,selected=choice,observed=observed,
                      query_stream=13,instantiated=False,submitted=False,weight_offset=0,
                      weight_stride=[k,1],rows=2,k=k,n=n,launch=call)
        data = dict(common,reason="alignment_sensitive",lanes=32,k_stride=1,k_tile=0,alignment_query=alt)
        def check(obj):
            _projection_impl(stage,"decode","lm_head",2,n,k,dict(implementation="cooperative",vector_plan=obj),
                             cooperative=True,lengths=(1,1))
        check(data)
        for excessive in (7, 2**30):
            with self.assertRaises(ValueError):
                check(dict(data,launch=dict(call,occupancy=excessive)))
        old = dict(common,reason="other_layout",lanes=0)
        with self.assertRaises((KeyError,ValueError)):
            check(old)
        for delta in (dict(preference_alignment=[4]*4),dict(minimum_alignment=[8]*4),
                      dict(minimum_alignment=[True]*4),dict(minimum_alignment=[]),
                      dict(workspace_bytes=512),dict(algorithm=choice["algorithm"]),
                      dict(check_status=1),dict(unknown=False)):
            with self.assertRaises(ValueError):
                check(dict(data,alignment_query=dict(alt,**delta)))
        check(dict(common,alignment_query=dict(alt,algorithm=choice["algorithm"]),
                   lanes=0,reason="no_alignment_evidence"))
        for delta in (dict(k_stride=True),dict(k_stride=32),dict(lanes=4),
                      dict(reason="staged_vector"),dict(observed=dict(observed,shared=720))):
            with self.assertRaises(ValueError):
                check(dict(data,**delta))
        for policy in (FRAGMENT_POLICY,VARLEN_POLICY):
            stage.preparation = preparation(2,2,math_policy=policy,**args)
            stage.math_policy = policy
            check(old)
            with self.assertRaises(ValueError):
                check(data)

    def test_replay_vector_binding(self):
        stage,_ = fixture()
        stage.plan = NS(vocab=NS(stream_lm_head=True), geometry=NS(vocab_size=17,hidden_size=13))
        stage.decode_head_bmm = False
        stage.fusions = ("final_head",)
        stage.preparation = preparation(3,3,vector_head=True,decode_head_bmm=False,fusions=stage.fusions)
        observed = _observe(self.handle,self.plan)
        choice = dict(start=0,count=1,alignment=[16]*4,algorithm=[1,0,1,0,0,0,0],
                      workspace_bytes=0,numerical_flags=0x20201,heuristic_status=0,heuristic_state=0,
                      heuristic_count=1,check_status=0,check_state=0)
        call = dict(stream=0,processors=24,occupancy=2,blocks=3,status=0)
        base = dict(library_version="12.1.3.1",capability=[8,9],warp=32,lanes=8,reason="warp_local",
                    selected=choice,observed=observed,k_stride=1,k_tile=0,query_stream=13,instantiated=False,submitted=False,
                    weight_offset=0,weight_stride=[13,1],rows=3,k=13,n=17,launch=call)

        def replay(detail, m=3, **extra):
            row=dict(implementation="cooperative",vector_plan=detail,**extra)
            _projection_impl(stage,"decode","lm_head",m,17,13,row,cooperative=True,lengths=(1,)*m)

        replay(base)
        replay(dict(base,rows=1),1)
        other = dict(observed,block=[8,8,1],grid=[3,1,1])
        nonvector = dict(base)
        nonvector.pop("k_stride")
        nonvector.pop("k_tile")
        replay(dict(nonvector,observed=other,reason="other_layout",lanes=0))
        for key, value in (("submitted",True),("instantiated",0),("query_stream",0),
                           ("warp",16),("rows",2),("weight_offset",2),("observed",other),
                           ("launch",dict(call,blocks=2)),("launch",dict(call,stream=13)),
                           ("selected",dict(choice,alignment=[4]*4)),("capture",1)):
            with self.subTest(name=key), self.assertRaises(ValueError):
                replay(dict(base,**{key:value}))
        for reason,bad in (("workspace",dict(workspace_bytes=512)),("math",dict(numerical_flags=0x20202)),
                           ("split_k",dict(algorithm=[1,0,2,1,0,0,0]))):
            plan = dict(nonvector,reason=reason,lanes=0,observed=None,selected=dict(choice,**bad))
            replay(plan)
            with self.assertRaises(ValueError):
                replay(dict(plan,observed=deepcopy(observed)))
        self.assertEqual(stage.math_policy,MATH_POLICY)
        stage.math_policy=FRAGMENT_POLICY
        replay(nonvector)
        with self.assertRaises(ValueError):
            replay(base)
        stage.math_policy=FULL_HEAD_POLICY
        with self.assertRaises(ValueError):
            replay(base)
