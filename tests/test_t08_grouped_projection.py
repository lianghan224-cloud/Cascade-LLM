"""Geometry, graph validation, isolation and error cleanup without CUDA."""
from contextlib import ExitStack
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from layer_streaming import grouped_projection as gp


class GraphPolicy(TestCase):
    def test_head_gate_includes_selected_and_every_branch(self):
        def lead(split=1, reduction=0, flags=0x20202, algo=12):
            return dict(algorithm=[algo, 1, split, reduction, 0, 0, 7], numerical_flags=flags)
        for flags in (0x20202, 0x20201):
            a = lead(flags=flags)
            self.assertEqual(gp._head_reason([a, lead(flags=flags, algo=2)], a), "compatible")
        a = lead()
        for b in (lead(split=2), lead(reduction=1), lead(split=3, reduction=4)):
            self.assertEqual(gp._head_reason([a, a, b], a), "branch_split_k")
            self.assertEqual(gp._head_reason([a, a], b), "selected_split_k")
        for f in (0, 0x20200, 0x20203, 0x10201, 0x20102, 0x20202 + 2**40):
            b = lead(flags=f)
            self.assertEqual(gp._head_reason([b, b], b), "unsupported_math")
        self.assertEqual(gp._head_reason([a, lead(flags=0x20201)], a), "different_math")

    def test_numerical_cap_size_and_call_status(self):
        obj = gp.GroupedProjection.__new__(gp.GroupedProjection)
        obj._lib = lib = Mock()
        def cap(name, algo, key, out, size, written):
            self.assertEqual((name, key, size), ("MatmulAlgoCapGetAttribute", 15, 8))
            out._obj.value = 2**48 + 17
            written._obj.value = answer
            return 0
        lib.call.side_effect = cap
        answer = 8
        self.assertEqual(obj._math_flags(gp._Result().algo), 2**48 + 17)
        answer = 4
        with self.assertRaises(RuntimeError):
            obj._math_flags(gp._Result().algo)
        lib.call.side_effect = RuntimeError("read failed")
        with self.assertRaisesRegex(RuntimeError, "read failed"):
            obj._math_flags(gp._Result().algo)

    def test_v5_head_has_no_partial_dispatch(self):
        obj = gp.GroupedProjection.__new__(gp.GroupedProjection)
        obj.capacity = 3
        x = torch.empty(6, 7, dtype=torch.bfloat16)
        w = torch.empty(15, 7, dtype=torch.bfloat16)
        with patch.object(obj, "_project") as inner:
            with self.assertRaises(TypeError):
                obj.project_head(x, w, (2, 4), logical_lengths=(6, 7), selected_count=1)
            inner.assert_not_called()

    def test_input_slice_requires_bound_partial_tuple(self):
        obj = gp.GroupedProjection.__new__(gp.GroupedProjection)
        obj.capacity = 3
        x = torch.empty(1, 6, 7, dtype=torch.bfloat16)
        w = torch.empty(15, 7, dtype=torch.bfloat16)
        with patch.object(obj, "_project") as inner:
            for lens, prompts in (((1, 5), (2, 5)), ((1, 2, 3), (2, 5, 7)), ((6,), (7,))):
                obj.input_slice(x, w, lens, prompts)
                inner.assert_called_once_with(x, w, lens, head=False, logical_lengths=prompts)
                inner.reset_mock()
            for lens, prompts in (((1, 5), (1, 5)), ((1, 5), (2, 4)), ((0, 6), (1, 7)),
                                  ((1, 5), (True, 6)), ((True, 5), (2, 6)), ((1, 5), (2, 2**31)),
                                  ((1, 5), (4,)), ((1, 5), [2, 7]), ([1, 5], (3, 7))):
                with self.assertRaises(ValueError):
                    obj.input_slice(x, w, lens, prompts)
            with self.assertRaises(ValueError):
                obj.input_slice(x[0], w, (1, 5), (2, 7))
            inner.assert_not_called()
        self.assertEqual(gp._groups((2,), 2, 1, direct=True), (2,))
        with self.assertRaises(ValueError):
            gp._groups((2,), 3, 1, direct=True)

    def test_input_slice_check_fails_closed_including_not_supported(self):
        lib = Mock()
        selected, checked = gp._Result(), gp._Result()
        selected.workspace = 37
        for status in (1, 3, 7, 13, 14, 15):
            lib.call.side_effect = RuntimeError(str(status))
            with self.assertRaisesRegex(RuntimeError, str(status)):
                gp._check_shape(lib, (), selected, checked, partial=True)
        lib.call.side_effect = None
        lib.call.return_value = 15
        with self.assertRaises(RuntimeError):
            gp._check_shape(lib, (), selected, checked, partial=True)
        lib.call.return_value = 0
        for state, size in ((15, 0), (0, gp.WORKSPACE_PER_STREAM + 1)):
            checked.state, checked.workspace = state, size
            with self.assertRaises(RuntimeError):
                gp._check_shape(lib, (), selected, checked, partial=True)
        checked.state, checked.workspace = 0, 32
        self.assertEqual(gp._check_shape(lib, (), selected, checked, partial=True), (0, 0, 32))
        with self.assertRaises(RuntimeError):
            gp._check_shape(lib, (), selected, checked, partial=False)
        self.assertEqual(selected.workspace, 37)

    def test_nominal_query_actual_layout_and_metadata(self):
        obj = gp.GroupedProjection.__new__(gp.GroupedProjection)
        obj._lib = lib = Mock()
        obj._handle, obj._op = 10, 11
        obj._lanes = [(gp._P(12), None), (gp._P(13), None)]
        x, w, y = (torch.empty(s, dtype=torch.bfloat16) for s in ((7, 6), (11, 6), (7, 11)))
        shapes, freed = [], []
        def layout(stack, n, m, pitch):
            stack.callback(freed.append, m)
            return (n, m, pitch)
        def call(name, *args):
            shapes.append((name, args[3], args[4]))
            if name == "MatmulAlgoGetHeuristic":
                args[-1]._obj.value = 1
                args[-2]._obj.workspace = 64
            else:
                self.assertEqual(name, "MatmulAlgoCheck")
                args[-1]._obj.workspace = 13 if args[3][1] == 2 else 64
            return 0
        lib.layout.side_effect = layout
        lib.call.side_effect = call
        lib.get.return_value = 1
        obj._math_flags = Mock(return_value=0x20202)
        records = []
        with ExitStack() as stack:
            plans, rows, size = obj._prepare(stack, x, w, y, (2, 5), receipts=records, logical_lengths=(17, 5))
            self.assertEqual([r["logical"] for r in records], [17, 5])
            self.assertEqual(freed, [17, 17])
            self.assertEqual([b[1][1] for b in shapes], [17, 2, 5, 5])
            self.assertEqual([b[2][1] for b in shapes], [17, 2, 5, 5])
            self.assertEqual([r["logical"] for r in rows], [17, 5])
            self.assertEqual([r["workspace_bytes"] for r in rows], [13, 64])
            self.assertEqual([r["logical_workspace_bytes"] for r in rows], [64, 64])
            self.assertTrue(all(r["check_status"] == r["check_state"] == 0 for r in rows))
            self.assertEqual([r[-1] for r in plans], [0, 256])
            self.assertEqual(size, 512)
        self.assertEqual(len(freed), 7)

    def test_cut_down_never_submits_or_keeps_the_longer_layout(self):
        obj = gp.GroupedProjection.__new__(gp.GroupedProjection)
        obj._lib = lib = Mock()
        obj._handle, obj._op = 10, 11
        obj._lanes = [(gp._P(12),None), (gp._P(13),None)]
        x,w,y = (torch.empty(s,dtype=torch.bfloat16) for s in ((5,64),(32,64),(5,32)))
        shapes,freed = [],[]
        fault = None
        def layout(stack,n,m,pitch):
            stack.callback(freed.append,m)
            return (n,m,pitch)
        def call(name,*args):
            if name == "MatmulAlgoConfigGetAttribute":
                self.assertIn(args[1], (7,8))
                self.assertEqual(args[3],2)
                args[-1]._obj.value = 2
                return 0
            m = args[3][1]
            shapes.append((name,m))
            self.assertEqual(args[4][1],m)
            if m == 7 and fault == name:
                return 15
            if name == "MatmulAlgoGetHeuristic":
                args[-1]._obj.value = 1
            else:
                self.assertEqual(name,"MatmulAlgoCheck")
            return 0
        def field(kind,algo,key):
            if kind == "Config":
                return [21,11,1,0,0,0,13][key]
            return (1,7)[key] if key in (0,1) else 16
        lib.layout.side_effect = layout
        lib.call.side_effect = call
        lib.get.side_effect = field
        obj._math_flags = Mock(return_value=0x20202)
        def lookup(stack):
            live,originals = [],[]
            plans,rows,size = obj._prepare(stack,x,w,y,(3,2),receipts=live,cuts=((3,7),originals))
            self.assertEqual(gp.cut_reason((3,2),(3,7),64,live,originals),"compatible")
            self.assertEqual(gp.cut_reason((3,2),(3,7),64,live,originals,output_width=32),"compatible")
            self.assertTrue(all(t["shape_ids"] == [0,0] and t["reduction_caps"] == [1,7]
                                for t in live+originals))
            self.assertEqual([r[3][1] for r in plans],[3,2])
            self.assertEqual([r["count"] for r in rows],[3,2])
            self.assertEqual([r["start"] for r in originals],[3])
            self.assertTrue(all(len(r["recipe_sha256"])==64 for r in live))
            self.assertNotIn("recipe_sha256",originals[0])
            self.assertEqual(size,0)
            for branch,descriptor in zip(rows,live,strict=True):
                for key in ("alignment","algorithm"):
                    self.assertIsNot(descriptor[key],branch[key])
                    self.assertEqual(descriptor[key],branch[key])
            self.assertIsNot(originals[0]["alignment"],live[1]["alignment"])
            self.assertIsNot(originals[0]["alignment"],rows[1]["alignment"])
            rows[0]["algorithm"][0] += 1
            self.assertEqual(live[0]["algorithm"][0],21)
        with ExitStack() as stack:
            lookup(stack)
            self.assertEqual([m for _,m in shapes],[3,3,2,2,7,7])
            self.assertEqual(freed,[7,7])
        self.assertEqual(len(freed),7)
        for fault in ("MatmulAlgoGetHeuristic","MatmulAlgoCheck"):
            freed.clear()
            with self.assertRaises(RuntimeError), ExitStack() as stack:
                lookup(stack)
            self.assertEqual(len(freed),7)

    def test_mixed_selection_is_a_physical_view_not_an_arbitrary_subset(self):
        prompts = (3,1,5)
        self.assertEqual(gp.head_partition(prompts,(1,1,1),16,24),"mixed")
        obj = gp.GroupedProjection.__new__(gp.GroupedProjection)
        obj.capacity = 3
        w = torch.empty(24,16,dtype=torch.bfloat16)
        with patch.object(obj,"_project") as project:
            for rows in (3,9):
                obj.project_head(torch.empty(rows,16),w,prompts)
            self.assertEqual(project.call_count,2)
            self.assertEqual([c.args[2] for c in project.call_args_list],[(1,1,1),prompts])
            self.assertTrue(all(c.kwargs["paired"] == prompts for c in project.call_args_list))
            for rows in (0,1,2,4,8,10):
                with self.assertRaises(ValueError):
                    obj.project_head(torch.empty(rows,16),w,prompts)
            for counts in ((3,1,1),(True,1,1),(0,1,1)):
                with self.assertRaises(ValueError):
                    gp.head_partition(prompts,counts,16,24)
            self.assertEqual(project.call_count,2)

    def test_common_shortened_recipe_rejects_config_drift(self):
        a = dict(algorithm=[8,7,1,0,0,5,3], numerical_flags=0x20202, alignment=[16]*4,
                 workspace_bytes=0, recipe_sha256="ab"*32)
        solo = dict(a, count=1, numerical_flags=0x20201, recipe_sha256="cd"*32)
        selected = dict(a,count=3)
        whole = dict(a,count=2)
        def reason(**kwargs):
            return gp._mixed_reason([solo,dict(whole,**kwargs),dict(a,count=5)],selected)
        self.assertEqual(reason(),"compatible")
        self.assertEqual(reason(recipe_sha256="cd"*32),"compatible")
        self.assertEqual(reason(alignment=[2,16,16,16]),"different_recipe")
        self.assertEqual(reason(algorithm=[8,4,1,0,0,5,9]),"compatible")
        self.assertEqual(reason(algorithm=[8,4,1,0,1,5,9]),"different_recipe")
        self.assertEqual(reason(algorithm=[4,7,1,0,0,5,3]),"different_recipe")
        self.assertEqual(reason(algorithm=[8,7,1,0,0,4,3]),"different_recipe")
        self.assertEqual(reason(algorithm=[8,7,2,1,0,4,3]),"branch_split_k")
        self.assertEqual(reason(numerical_flags=0x20201),"different_math")
        self.assertEqual(reason(workspace_bytes=1),"workspace")

    def test_single_stage_excludes_multi_stage_residue(self):
        def entry(slot,family,count):
            return dict(algorithm=[family,3,1,0,0,0,slot],numerical_flags=0x20202,
                        count=count,alignment=[16]*4,workspace_bytes=0)
        short,long = entry(15,2,17),entry(19,3,2)
        one = dict(entry(0,1,1),numerical_flags=0x20201)
        for k in (8,24,48,56,64,128,384):
            self.assertEqual(gp._mixed_reason([one,short],long,k),"compatible")
        for k in (72,88,96,136,192,264,True,0,-8,None,8.0):
            self.assertEqual(gp._mixed_reason([one,short],long,k),"different_recipe")
        self.assertFalse(gp.common_stage_order(24,[]))
        for slot in (0,29,30,32,True,1.0):
            self.assertFalse(gp.common_stage_order(8,[entry(slot,2,5),long]))
        for bad,why in ((dict(alignment=[8]*4),"different_recipe"),(dict(workspace_bytes=128),"workspace"),
                        (dict(numerical_flags=0x20201),"different_math"),
                        (dict(algorithm=[2,3,2,1,0,0,15]),"branch_split_k"),
                        (dict(algorithm=[2,3,1,0,0,1,15]),"different_recipe")):
            self.assertEqual(gp._mixed_reason([one,dict(short,**bad)],long,32),why)
        # One smaller complete multi-stage owner does not authorize a
        # mixed complete/partial pair with no such common proof.
        self.assertFalse(gp.common_stage_order(64,[entry(10,2,4),long]))
        self.assertFalse(gp.common_stage_order(64,[short,entry(10,2,4),long]))

    def test_known_stages_required_before_extending_a_mixed_selection(self):
        a = dict(algorithm=[8,7,1,0,0,5,3], numerical_flags=0x20202, alignment=[16]*4,
                 workspace_bytes=0, count=3)
        b = dict(a, algorithm=[4,3,1,0,1,5,10], count=4)
        c = dict(a, algorithm=[7,0,1,0,0,5,19], count=5)
        single = dict(a, algorithm=[7,0,1,0,0,0,0], count=1, numerical_flags=0x20201)
        self.assertEqual(gp._mixed_reason([single,b,c],a,384),"compatible")
        # Every proper descriptor participates, including a third one
        # whose staging boundary is coarser than that of the selected one.
        self.assertEqual(gp._mixed_reason([single,b,c],a,160),"different_recipe")
        self.assertEqual(gp._mixed_reason([single,b],a,160),"compatible")
        self.assertEqual(gp._mixed_reason([single,b],a,144),"different_recipe")
        for slot in (0,-1,29,30,32,True,1.0):
            self.assertFalse(gp.complete_stages(384,[8,7,1,0,0,0,slot]))
        for width in (None,True,0,-16,64.0):
            self.assertFalse(gp.complete_stages(width,a["algorithm"]))
        for changed in (dict(alignment=[8]*4),dict(algorithm=[4,3,1,0,1,4,10]),
                        dict(algorithm=[4,3,1,0,1,5,0])):
            self.assertEqual(gp._mixed_reason([single,dict(b,**changed)],a,384),"different_recipe")

    def test_endpoint_check_releases_both_layouts_and_ignores_invalid_outputs(self):
        obj = gp.GroupedProjection.__new__(gp.GroupedProjection)
        obj._lib = Mock()
        obj._handle, obj._op = 4, 5
        closed=[]
        def layout(stack,k,rows,ld):
            self.assertEqual((rows,ld),(1,k))
            stack.callback(closed.append,k)
            return k
        obj._lib.layout.side_effect = layout
        obj._lib.support_status.return_value = 15
        result = obj._check_shared(6,gp._Result(),1,8,16)
        self.assertEqual(result,dict(count=1,check_status=15,check_state=None,workspace_bytes=None))
        self.assertEqual(closed,[16,8])
        obj._lib.support_status.side_effect = RuntimeError("driver error")
        with self.assertRaisesRegex(RuntimeError,"driver error"):
            obj._check_shared(6,gp._Result(),1,8,16)
        self.assertEqual(closed,[16,8,16,8])

    def test_mixed_shapes_share_one_checked_algorithm_atomically(self):
        obj = gp.GroupedProjection.__new__(gp.GroupedProjection)
        selected = gp._Result()
        measured = dict(algorithm=[8,7,1,0,0,5,3], numerical_flags=0x20202, alignment=[16]*4,
                        workspace_bytes=0, recipe_sha256="ab"*32, count=4)
        nominal = [dict(measured,count=n,recipe_sha256="cd"*32) for n in (5,1,2,5)]
        original = [(i,None,6,None,None,None,None,None,gp._Result(),0) for i in range(4)]
        def check(w, recipe, count, k, n):
            self.assertIs(recipe,selected)
            self.assertEqual((w,k,n),(6,8,16))
            seen.append(count)
            self.assertEqual(plans,original)
            return dict(count=count, check_status=15 if count == decline else 0,
                        check_state=0, workspace_bytes=1 if count == temporary else 0)
        obj._check_shared = check
        for decline,temporary,reason,counts in ((2,0,"shape_unsupported",[5,2]),
                                               (0,1,"shared_workspace",[5,2,1]),
                                               (0,0,"compatible",[5,2,1])):
            plans,seen = original.copy(),[]
            result,receipt = obj._share_selection(plans, selected, nominal, measured, 8,16)
            self.assertEqual(result,reason)
            self.assertEqual(seen,counts)
            self.assertEqual([c["count"] for c in receipt],counts)
            for i,(before,after) in enumerate(zip(original,plans,strict=True)):
                self.assertIs(after[-2],selected if reason=="compatible" and i!=1 else before[-2])
                self.assertEqual(after[:-2],before[:-2])

    def test_head_requires_all_multirow_dense_complete_input(self):
        obj = gp.GroupedProjection.__new__(gp.GroupedProjection)
        obj.capacity = 2
        x = torch.empty(5, 7, dtype=torch.bfloat16)
        w = torch.empty(11, 7, dtype=torch.bfloat16)
        with patch.object(obj, "_project") as inner:
            obj.project_head(x, w, (2, 3))
            inner.assert_called_once()
            inner.reset_mock()
            for bad, lengths in ((x[None], (2, 3)), (x[1:], (2, 2)), (x, (1, 4)),
                                 (x, (2, 4)), (x, (5,)), (x.T, (3, 4))):
                with self.assertRaises(ValueError):
                    obj.project_head(bad, w, lengths)
            with self.assertRaises(ValueError):
                obj.project_head(x, w.T, (2, 3))
            inner.assert_not_called()

    def test_selected_probe_reuses_layout_and_releases_on_failure(self):
        obj = gp.GroupedProjection.__new__(gp.GroupedProjection)
        x = torch.empty(11, 7, dtype=torch.bfloat16)
        y = torch.empty(11, 13, dtype=torch.bfloat16)
        w = torch.empty(14, 7, dtype=torch.bfloat16)[1:]
        lead = [dict(algorithm=[21, 0, 1, 0], numerical_flags=0x20202, count=q)
                for q in (3, 3, 5)]
        released = []
        def probe(stack, source, weight, target, counts, *, receipts):
            stack.callback(released.append, True)
            self.assertIs(source, x)
            self.assertIs(target, y)
            self.assertIs(weight, w)
            self.assertEqual(counts, (3,))
            if fail:
                raise RuntimeError("no descriptor")
            receipts.append(dict(algorithm=[21, 0, 2, 4], numerical_flags=0x20202))
            return [], [], 0
        obj._prepare = probe
        fail = False
        meta = obj._head_plan(x, w, y, lead, 256)
        self.assertEqual((meta["reason"], meta["eligible"]), ("selected_split_k", False))
        self.assertEqual(meta["weight_offset"], 7)
        self.assertEqual(meta["planned_workspace_bytes"], 256)
        self.assertNotIn("launch_stream", meta)
        fail = True
        with self.assertRaisesRegex(RuntimeError, "no descriptor"):
            obj._head_plan(x, w, y, lead, 256)
        self.assertEqual(released, [True, True])

    def test_same_selection_makes_no_unrelated_ordinary_query(self):
        obj = gp.GroupedProjection.__new__(gp.GroupedProjection)
        obj._prepare = lambda *a,**kw: self.fail("second projection query")
        x = torch.empty(3, 7, dtype=torch.bfloat16)
        y = torch.empty(3, 13, dtype=torch.bfloat16)
        w = torch.empty(13, 7, dtype=torch.bfloat16)
        lead = [dict(algorithm=[21, 0, 1, 0], numerical_flags=0x20202, count=1) for _ in range(3)]
        for change,expected in (({},"compatible"),(dict(algorithm=[21, 0, 2, 4]),"branch_split_k"),
                                (dict(numerical_flags=0x20201),"different_math")):
            meta = obj._head_plan(x, w, y, [*lead[:2],dict(lead[2],**change)], 0)
            self.assertEqual(meta["reason"],expected)
            self.assertIsNone(meta["selected"])
        with self.assertRaises(ValueError):
            obj._head_plan(x,w,y,[lead[0],dict(lead[1],count=2)],0)

    def test_matrix_addressing_ignores_only_unused_singleton_stride(self):
        x = torch.empty(1, 5, 7)
        # A tiny, legal storage. The unused stride must not invoke any
        # large allocation or narrow the matrix leader's 32-bit range.
        view = x.as_strided(x.shape, (2**42, 7, 1))
        self.assertTrue(gp._matrix_addressable(view))
        self.assertTrue(gp._matrix_addressable(x[0, 1:]))
        self.assertFalse(gp._matrix_addressable(x.expand(2, -1, -1)))
        self.assertFalse(gp._matrix_addressable(x[0, :1].as_strided((1, 7), (2**31, 1))))
        self.assertFalse(gp._matrix_addressable(x.transpose(-1, -2)))
        # Index and byte limits are independent. Probe metadata only.
        z = Mock(ndim=2, shape=(2**31-1, 2**31-1))
        z.stride.side_effect = {-1: 1, -2: 2**31-1}.get
        z.storage_offset.return_value = 0
        self.assertTrue(gp._matrix_addressable(z))
        z.storage_offset.return_value = 2**62 - (2**31-1)**2
        self.assertFalse(gp._matrix_addressable(z))
        z.storage_offset.return_value = 0
        z.shape = (2**31, 3)
        self.assertFalse(gp._matrix_addressable(z))

    def test_partition_preserves_live_owner_width(self):
        for lengths in ((3, 2, 1), (63, 64, 64), (1, 1), (7, 7, 7, 11, 19)):
            self.assertEqual(gp._groups(lengths, sum(lengths), len(lengths)), lengths)
            with self.assertRaises(ValueError):
                gp._groups(lengths, sum(lengths), len(lengths)-1)
        for bad in ((), (1,), (3, 0), (1, 1, 2), (1, True, 1), (1, 2.0), (-1, 4)):
            with self.assertRaises(ValueError):
                gp._groups(bad, 3, 5)

    def test_launch_bounds_match_capture_limits(self):
        from layer_streaming.projection_budget import valid_projection_grid
        self.assertTrue(valid_projection_grid([2**31-1,65535,65535]))
        for dim,stop in enumerate((2**31,65536,65536)):
            for v in (False,True,1.,-1,0,stop,2**32-1):
                g = [1,1,1]
                g[dim] = v
                self.assertFalse(valid_projection_grid(g))
        for bad in ([],(1,1,1),[1,1],[1,1,1,1],None):
            self.assertFalse(valid_projection_grid(bad))

    def test_two_pass_chain_requires_actual_lane_grid_and_tail(self):
        import ctypes as ct
        driver = gp._Driver.__new__(gp._Driver)
        driver._api = Mock()
        deps = (gp._P*1)(13)
        def get_tail(lane,state,serial,graph,returned,count):
            self.assertEqual(lane,7)
            state._obj.value, serial._obj.value, graph._obj.value = 1,8,9
            ct.cast(returned, ct.POINTER(ct.POINTER(gp._P)))[0] = deps
            count._obj.value = depth
            return 0
        driver._api.cuStreamGetCaptureInfo_v2.side_effect = get_tail
        for depth in (0,2,1):
            if depth==1:
                self.assertEqual(driver.capture_tail(7),((8,9),13))
            else:
                with self.assertRaisesRegex(RuntimeError,"tail"):
                    driver.capture_tail(7)
        def params(node,record):
            record._obj.grid[:] = (3,2,4 if node.value==12 else 1)
            return 0
        driver._api.cuGraphKernelNodeGetParams_v2.side_effect = params
        nodes = [11,12,13]
        ids = {v:i for i,v in enumerate(nodes)}
        topo = gp._topology([0,0,0],[[1,2]],2)
        branch = {}
        driver._reductions(nodes,ids,topo,[(13,branch,4)])
        self.assertEqual(branch,dict(reduction_chain=dict(nodes=[1,2],grids=[[3,2,4],[3,2,1]])))
        for bad in ([(11,{},4)],[(12,{},4)],[(14,{},4)],[(13,{},5)],[(13,{},4),(13,{},4)]):
            with self.assertRaises(RuntimeError):
                driver._reductions(nodes,ids,topo,bad)
        def overflow(node,record):
            record._obj.grid[:] = (3,65536,4 if node.value==12 else 1)
            return 0
        driver._api.cuGraphKernelNodeGetParams_v2.side_effect = overflow
        with self.assertRaisesRegex(RuntimeError,"storage"):
            driver._reductions(nodes,ids,topo,[(13,{},4)])
        with self.assertRaisesRegex(RuntimeError,"two-pass"):
            driver._reductions(nodes,ids,gp._topology([0,2,0],[[1,2]],2),[(13,{},4)])

    def test_unbound_or_wrong_capture_never_instantiates(self):
        obj = gp.GroupedProjection.__new__(gp.GroupedProjection)
        obj._driver, obj._lib = Mock(), Mock()
        obj._capture, obj._ready, obj._handle, obj._op = 9,10,11,12
        plans = [(i,i+4,1,2,3,4,5,6,gp._Result(),0) for i in range(2)]
        for owner, token in ((2,(5,17)), (1,(6,17)), (1,(5,18)), (1,(5,17))):
            calls = []
            def driver(method,*args):
                calls.append(method)
                if method=="StreamEndCapture":
                    args[-1]._obj.value = 17
            obj._driver.call.side_effect = driver
            obj._driver.capture_tail.side_effect = [((5,17),21),(token,22)]
            obj._driver.validate.side_effect = RuntimeError("witness rejected")
            obj._driver.validate.reset_mock()
            with ExitStack() as stack, self.assertRaisesRegex(RuntimeError,"capture|witness"):
                obj._submit(stack,plans,None,0,reductions={0:({},3),owner:({},4)})
            self.assertEqual(calls.count("StreamEndCapture"),1)
            self.assertEqual(calls.count("GraphDestroy"),1)
            self.assertNotIn("GraphInstantiateWithFlags",calls)
            self.assertNotIn("GraphLaunch",calls)
            if owner==1 and token==(5,17):
                self.assertEqual(obj._driver.validate.call_args.args[2],[(21,{},3),(22,{},4)])
            else:
                obj._driver.validate.assert_not_called()

    def test_graph_requires_parallel_components(self):
        self.assertEqual(gp._topology([0, 2, 0, 0, 0], [[1, 2], [3, 4]], 3)["kernels"], 4)
        self.assertEqual(gp._topology([0, 0, 0], [], 3)["roots"], 3)
        for kinds, edges in (([0, 0], [[0, 1]]), ([2, 0], []), ([0, 1], []),
                             ([0, 0], [[0, 8]]), ([0, 0, 0], [[0, 0]]),
                             ([0, 0, 0, 0], [[0, 1], [1, 0]]),
                             ([0, 0, 0, 0], [[0, 2], [0, 3]]),
                             ([0, 0, 0], [[0, 1], [0, 1]]), ([0, False], [])):
            with self.assertRaises(RuntimeError):
                gp._topology(kinds, edges, 2)

    def test_invalid_environment_device_and_capacity_are_early(self):
        with patch.object(gp, "_Library") as library, patch.dict(gp.os.environ, {}, clear=True):
            for name, value in (("CUBLAS_WORKSPACE_CONFIG", ":4096:8"), ("CUDA_LAUNCH_BLOCKING", "1"),
                                ("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "1")):
                with patch.dict(gp.os.environ, {name: value}), self.assertRaises(ValueError):
                    gp.GroupedProjection(torch.device("cuda:0"), 4)
            for device, capacity in (("cuda", 2), ("cpu", 2), ("cuda:0", True), ("cuda:0", 0),
                                     ("cuda:0", 1 << 31), ("cuda:0", 2.0)):
                with self.assertRaises(ValueError):
                    gp.GroupedProjection(torch.device(device), capacity)
            library.assert_not_called()
        # A one-lane descriptor probe must not authorize a serial project.
        with self.assertRaises(ValueError):
            gp._groups((4,), 4, 1)

    def test_no_capture_on_invalid_operands(self):
        obj = gp.GroupedProjection.__new__(gp.GroupedProjection)
        obj.device, obj.capacity = torch.device("cuda:0"), 2
        x, w = torch.empty(1, 4, 3), torch.empty(3, 3)
        for t in (x, x.expand(2, -1, -1), w.T, x.flatten()):
            with self.assertRaises(ValueError):
                obj.project(t, w, [1, 3])

    def test_capture_failure_closes_before_reuse(self):
        obj = gp.GroupedProjection.__new__(gp.GroupedProjection)
        obj._driver = Mock()
        obj._lib = Mock()
        obj._capture, obj._ready, obj._handle, obj._op = 9, 10, 11, 12
        plans = [(i, i+4, 1, 2, 3, 4, 5, 6, gp._Result(), 0) for i in range(2)]
        for fail, last in (("StreamWaitEvent", "GraphDestroy"),
                           ("GraphInstantiateWithFlags", "GraphDestroy"),
                           ("GraphLaunch", "GraphDestroy"), (None, "GraphDestroy")):
            calls = []
            def driver(method, *args):
                calls.append(method)
                if method == fail:
                    raise RuntimeError(method)
                if method == "StreamEndCapture":
                    args[-1]._obj.value = 17
                elif method == "GraphInstantiateWithFlags":
                    args[0]._obj.value = 19
            obj._driver.call.side_effect = driver
            with ExitStack() as stack:
                if fail:
                    with self.assertRaisesRegex(RuntimeError, fail):
                        obj._submit(stack, plans, None, 0)
                else:
                    obj._submit(stack, plans, None, 0)
            self.assertEqual(calls.count("StreamEndCapture"), 1)
            self.assertEqual(calls.count("GraphLaunch"), int(fail in (None, "GraphLaunch")))
            self.assertEqual(calls.count("GraphExecDestroy"), int(fail in (None, "GraphLaunch")))
            self.assertEqual(calls[-1], last)

    def test_graph_partial_out_parameters_are_cleaned_and_null_never_launched(self):
        obj = gp.GroupedProjection.__new__(gp.GroupedProjection)
        obj._driver, obj._lib = Mock(), Mock()
        obj._capture, obj._ready, obj._handle, obj._op = 9, 10, 11, 12
        plans = [(i, i+4, 1, 2, 3, 4, 5, 6, gp._Result(), 0) for i in range(2)]
        for phase in ("StreamEndCapture", "GraphInstantiateWithFlags"):
            for outcome in ("success_null", "error_null", "error_returned_handle"):
                with self.subTest(phase=phase, outcome=outcome):
                    calls, released = [], []
                    def driver(method, *args):
                        calls.append(method)
                        if method in ("StreamEndCapture", "GraphInstantiateWithFlags"):
                            if method != phase or outcome == "error_returned_handle":
                                if method == "StreamEndCapture":
                                    args[-1]._obj.value = 17
                                else:
                                    args[0]._obj.value = 19
                            if method == phase and outcome.startswith("error"):
                                raise RuntimeError("injected failure")
                        elif method in ("GraphDestroy", "GraphExecDestroy"):
                            released.append((method, args[0].value))
                    obj._driver.call.side_effect = driver
                    obj._driver.validate.reset_mock()
                    pattern = "injected failure" if outcome.startswith("error") else "null"
                    with self.assertRaisesRegex(RuntimeError, pattern), ExitStack() as stack:
                        obj._submit(stack, plans, None, 0)
                    self.assertEqual(calls.count("StreamEndCapture"), 1)
                    self.assertNotIn("GraphLaunch", calls)
                    late = phase == "GraphInstantiateWithFlags"
                    self.assertEqual(obj._driver.validate.call_count, int(late))
                    expected = []
                    if late and outcome == "error_returned_handle":
                        expected.append(("GraphExecDestroy", 19))
                    if late or outcome == "error_returned_handle":
                        expected.append(("GraphDestroy", 17))
                    self.assertEqual(released, expected)
