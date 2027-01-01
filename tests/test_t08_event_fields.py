"""PP observation contract tests. No driver or device required."""
from unittest import TestCase

from tools.t08_event_fields import validate_event


def event(name, **payload):
    return dict(event=name, session="sample", pid=12, thread=15, rank=0, time_ns=117, **payload)


class RankEventFields(TestCase):
    def check(self, row, **context):
        validate_event(row, **context)
        for key, value in (("prior_policy", "linear"), ("selected_math_policy", None),
                           ("fallback", False), ("projection_stream", 0)):
            with self.subTest(event=row["event"], key=key), self.assertRaises(ValueError):
                validate_event({**row, key:value}, **context)
        for key in row:
            changed = row.copy()
            del changed[key]
            with self.subTest(event=row["event"], removed=key), self.assertRaises(ValueError):
                validate_event(changed, **context)

    def test_plain_archive_callbacks_preserve_the_field_boundary(self):
        # Only structural checks. The physical reader additionally binds
        # tensor values, admitted requests, logical cuts and observations.
        gemm = event("gemm",microbatch=1,phase="prefill",operation="lm_head",storage="resident",
                     layer=None,mode="packed_live_rows",b=None,t=None,m=2,n=7,k=8,logical_width=2,
                     owner_ids=[1,2],rows_per_owner=[1,1],vocab_start=0,device="cpu",dtype="torch.bfloat16",
                     input_shape=[2,8],output_shape=[2,7],weight_shape=[7,8])
        self.check(gemm,cpu=True)
        for extra in (dict(implementation="cooperative"),dict(implementation=None),dict(head_plan={}),
                      dict(implementation="logical_graph",logical_graph={},projection_stream=0,head_plan={})):
            with self.assertRaises(ValueError):
                validate_event(dict(gemm,**extra),cpu=True)
        load = event("rank_load",aliases={},live_allocations=None,mode="cpu_resident",placement=None,
                     resident_load=None,weights=[])
        self.check(load,cpu=True)
        for change in (dict(placement={}),dict(weights=[dict(prior_policy="none")]),dict(math_policy=None)):
            with self.assertRaises(ValueError):
                validate_event(dict(load,**change),cpu=True)
        self.check(event("attention_completion",route_id=3,status="completed",unresolved_error=False,
                         error=None),cpu=True)
        from tools.t08_event_fields import _ROUTE_FIELDS, _GROUP_FIELDS
        route = event("attention_route",microbatch=1,route_id=3,layer_global=2,route=dict.fromkeys(_ROUTE_FIELDS))
        group = event("attention_group",microbatch=1,**dict.fromkeys(_GROUP_FIELDS))
        self.check(route,cpu=True)
        self.check(group,cpu=True)
        with self.assertRaises(ValueError):
            validate_event(dict(route,route=dict(route["route"],math_policy="other")),cpu=True)
        with self.assertRaises(ValueError):
            validate_event(dict(group,operator="flash"),cpu=True)

    def test_kv_fence_requires_cuda(self):
        page = dict(generation=1, logical_block=0, owner_id=2, page_id=0, pool="P")
        self.check(event("tap", microbatch=0, point="kv_allocate", **page), cpu=True)
        self.check(event("tap", microbatch=0, point="kv_release", **page), cpu=True)
        for point in ("kv_last_read", "kv_write", "kv_stream_wait", "kv_wait"):
            row = event("tap", microbatch=0, point=point, operation_id="kv-append-1", layer=0,
                        stream=5, event_id=21, pages=[page])
            if point == "kv_stream_wait":
                row["target_stream"] = 6
            self.check(row)
            with self.subTest(point=point), self.assertRaises(ValueError):
                validate_event(row, cpu=True)

    def test_worker_groups_and_service_headers(self):
        from tools.t08_event_fields import validate_group, validate_ready, validate_result
        workers = [dict(pid=17+i,exit=0,rank=i) for i in range(3)]
        group = dict(session="g",workers=workers,elapsed=.25)
        self.assertEqual(validate_group(group,"g",3),[17,18,19])
        for change in (dict(elapsed=True),dict(elapsed=float("inf")),dict(elapsed=-.1),dict(session="old"),
                       dict(prior_policy=False),dict(workers=workers[::-1])):
            with self.assertRaises(ValueError):
                validate_group(dict(group,**change),"g",3)
        for change in (dict(exit=False),dict(exit=1),dict(pid=17),dict(pid=True),
                       dict(rank=True),dict(fallback_reason=False)):
            with self.assertRaises(ValueError):
                validate_group(dict(group,workers=[workers[0],dict(workers[1],**change),workers[2]]),"g",3)
        ready = dict(host="127.0.0.1",port=8030,session="s")
        validate_ready(ready)
        for change in (dict(port=True),dict(port=0),dict(port=2**16),dict(host="other"),
                       dict(session=""),dict(math_policy=None)):
            with self.assertRaises(ValueError):
                validate_ready(dict(ready,**change))
        service = dict(session="s",steps=1,microbatches=2,drained=True)
        cli = dict(service,requests=[dict(id=0,status="done",tokens=[3],epoch=2)])
        validate_result(service,False,timing=True)
        validate_result(cli,False)
        for key in ("prior_policy","fallback_reason","unresolved_error","op_override"):
            for v,t in ((service,True),(cli,False)):
                with self.assertRaises(ValueError):
                    validate_result(dict(v,**{key:False}),False,timing=t)
            with self.assertRaises(ValueError):
                validate_ready(dict(ready,**{key:False}))
            with self.assertRaises(ValueError):
                validate_result(dict(cli,requests=[dict(cli["requests"][0],**{key:False})]),False)

    def test_stage_rows_controls_and_aborted_owners(self):
        body = dict(step=2, microbatch=4, ids=[3], epochs=[7], starts=[1], lengths=[1],
                    input_end_rows=[0], valid_rows=[0], head_rows=[0], phase="decode")
        for timing in (False, True):
            for row in (event("stage_start", **body),
                        event("stage_done", **body, logits_file=None, layer_start=2,
                              layer_stop=5, kv_lengths=[2], kv_pages=[[0]]),
                        event("precision", microbatch=4, precision={}),
                        event("candidate_ready", microbatch=4, step=2, ids=[3], nbytes=24,
                              outcome="candidates", valid_rows=[0]),
                        event("commit", **body, delivered_rows=[0], tokens=[17], cancelled=[]),
                        event("middle_forward_posted", microbatch=4, count=2, capacity=3),
                        event("drained", owners=0, free_pages=14, page_count=14)):
                self.check(row, timing=timing)
        for row in (event("cancel", id=1, at=2), event("reorder", ids=[5,2], at=1),
                    event("cancel_inflight", id=1, epoch=1, occupied=2, capacity=3, free_pages=4)):
            self.check(row)
            with self.assertRaises(ValueError):
                validate_event(row, timing=True)

    def test_final_and_middle_reports_are_not_interchangeable(self):
        common = dict(work="digest", microbatch=1, step=1, kv_lengths=[5], consumed=True)
        complete = dict(common, ids=[4], shape=[1,2], outcome="candidates",
                        dtypes=["torch.float32","torch.int64"])
        for peer, reply, other in ((1,common,complete),(2,complete,common)):
            row = event("ack", microbatch=1, source_rank=peer, reply=reply)
            self.check(row, last_rank=2)
            for bad in (other, dict(reply, prior_policy=None)):
                with self.assertRaises(ValueError):
                    validate_event(dict(row, reply=bad), last_rank=2)
            for bad in (0,True,3):
                with self.assertRaises(ValueError):
                    validate_event(dict(row, source_rank=bad), last_rank=2)

    def test_page_stream_slot_and_weight_owners(self):
        def tap(name, **kw):
            return event("tap", microbatch=4, point=name, **kw)

        page = dict(owner_id=4, pool="p", logical_block=5, generation=3, page_id=7)
        operation = dict(layer=0, operation_id=2, event_id=22, stream=3, pages=[page])
        for row in (tap("kv_allocate", **page), tap("kv_release", **page),
                    tap("vocab_reuse", slot=1, event_id=7, stream=4),
                    tap("kv_wait", **operation), tap("kv_stream_wait", **operation, target_stream=7),
                    tap("rank_cpu_unit", layer=3, operation="qkv", resident=True, unit="q",
                        consumers={}, h2d_bytes=0),
                    tap("weight_h2d_begin", operation="qkv", layer=3, transfer_id="r", slot=1,
                        nbytes=512, phase="prefill", stream=7, event_id=None, reuse_event_id=9)):
            self.check(row)
        with self.assertRaises(ValueError):
            validate_event(tap("kv_wait", **dict(operation, pages=[dict(page, logical_qkv=True)])))

    def test_activation_fields_are_derived_from_the_admitted_job(self):
        from tools.t08_event_fields import activation_fields
        from tools.t06_gemm_proof import _fields
        for width in (48, 97):
            ticket = dict(step=3, microbatch=7, lengths=[1,4])
            for owner, direction in ((0,"send"), (1,"recv"), (1,"send"), (2,"recv")):
                path = f"activation-{owner}-7-{direction}.pt"
                recorded = dict(step=3,shape=[1,5,width],dtype="torch.bfloat16",nbytes=10*width,file=path)
                expected = activation_fields(ticket,width,owner,direction,True)
                self.assertEqual(recorded,expected)
                self.assertEqual(activation_fields(ticket,width,owner,direction),dict(recorded,file=None))
                for change in (dict(file=None),dict(step=True),dict(nbytes=5*width),dict(dtype="torch.float16"),
                               dict(shape=[1,5,width+1],nbytes=10*(width+1))):
                    with self.assertRaises(ValueError):
                        _fields(dict(recorded,**change),expected,"activation")
            for bad in (0,True,1.5):
                with self.assertRaises(ValueError):
                    activation_fields(ticket,bad,1,"send")
        for timing in (False,True):
            with self.assertRaises(ValueError):
                validate_event(event("precision",microbatch=4,precision={}),timing=timing,cpu=True)

    def test_independent_diagnostic_capture_generations(self):
        observed = event("local_dispatch", step=0, leaves={}, bmm=[], matrix={})
        for extra in ({}, dict(lt_actual=[]), dict(lt_actual=[], down_actual=[])):
            row = dict(observed, **extra)
            validate_event(row)
            with self.assertRaises(ValueError):
                validate_event(row, timing=True)
        for extra in (dict(down_actual=[]), dict(matrix=[]), dict(lt_actual={}),
                      dict(clock_order=[], submitted=[]), dict(step=True), dict(prior_policy=None)):
            with self.assertRaises(ValueError):
                validate_event(dict(observed, **extra))
        self.check(event("local_transfer", step=0, profile={}, receipt={}))

    def test_timed_legacy_pair_and_local_observer_boundaries(self):
        opened = event("rank_open", attention_mode="requestwise", fusions=[], host_weight_bytes=64,
                       layer_start=1, layer_stop=3, limits={}, local_device="cpu", local_weights=[],
                       logical_device="cpu", precision="torch.bfloat16", requestwise_linear=True,
                       timings=dict(arena_allocation=0., checkpoint_fill=0.))
        self.check(opened, timing=True)
        for value in (True, -1, float("inf"), float("nan"), {}, "0"):
            with self.assertRaises(ValueError):
                validate_event(dict(opened,timings=dict(opened["timings"],checkpoint_fill=value)),timing=True)
        current = dict(opened, prefetch_depth=0, timing_work="digest")
        self.check(current, timing=True)
        with self.assertRaises(ValueError):
            validate_event(current)
        self.check(event("listening", host="127.0.0.1", port=8091), timing=True)
        row = event("local_dispatch", step=7, leaves={}, bmm=[], sequence=[], clock_order=[])
        self.check(row)
        with self.assertRaises(ValueError):
            validate_event(dict(row, submitted=[]))
        with self.assertRaises(ValueError):
            validate_event(row, timing=True)
