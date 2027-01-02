"""Placement, addressing and ordered RMS replay without a CUDA allocation."""
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest import TestCase

from layer_streaming.rms_layout import layout, plan
from tools.t08_controls import MATH_POLICY, OWNER_INPUT_POLICY


def cut():
    from layer_streaming.pipeline_window import Ticket
    return Ticket(0,0,"prefill",(1,2,3),(1,2,3),(0,0,0),(64,64,64),(63,127,191),(),tuple(range(192)))


class RmsLayout(TestCase):
    def test_geometry_boundaries(self):
        self.assertEqual(layout(31,128).packs,1)
        self.assertEqual(layout(31,129).packs,4)
        self.assertEqual(layout(16,256).arguments(16,256),(4,32,32))
        self.assertEqual(layout(1,2048).arguments(1,2048),(4,512,512))
        self.assertTrue(layout(2,8192).reduce_y)
        self.assertTrue(layout(1,8192).matches(layout(2,8192),0,1))
        self.assertEqual(layout(16,130560).reason,"compatible")
        self.assertEqual(layout(16,130561).reason,"global_reduction")
        self.assertEqual(layout(130057,129).reason,"inexact_factor")
        self.assertEqual(layout(1<<24,256).reason,"iterator_split")
        for bad in (0,False,1.,1<<31):
            with self.assertRaises(ValueError):
                layout(bad,3)
        base=layout(1,1)
        for bad in (dict(rows=True),dict(active=True),dict(sx=1.),dict(reduce_y=0)):
            with self.assertRaises(ValueError):
                replace(base,**bad)
        with self.assertRaises(ValueError):
            replace(base,active=2).arguments(1,1)

    def test_selected_and_diagnostic_share_decision(self):
        args=("prefill",256,(64,64,64),(0,0,0),(64,64,64),(63,127,191))
        self.assertTrue(plan(*args).eligible)
        for selection in (args[-1],tuple(range(192))):
            out=plan(*args,head_rows=selection)
            self.assertEqual(out.reason,"endpoint_order")
            with self.assertRaises(ValueError):
                out.arguments(len(selection),256)
        for selection in ((),(1,2,3),(127,63,191),(63,127,191.0),(True,)):
            with self.assertRaises(ValueError):
                plan(*args,head_rows=selection)
        self.assertTrue(plan(*args[:4],(127,128,129),(),head_rows=tuple(range(192))).eligible)
        self.assertEqual(plan("prefill",256,(8,),(0,),(127,),()).reason,"prompt_order")
        self.assertEqual(plan("prefill",257,(1,),(1,),(2,),(0,)).reason,"prompt_order")

    def test_owner_activation_and_decode(self):
        self.assertEqual(plan("prefill",2048,(1,15),(0,0),(1,15),(0,15)).reason,"owner_order")
        self.assertEqual(plan("prefill",257,(2,2),(0,0),(2,2),(1,3),head_rows=(1,3)).reason,"owner_order")
        self.assertEqual(plan("decode",4096,(1,1),(4,6),(2,6),(0,1)).reason,"owner_order")
        self.assertTrue(plan("decode",8192,(1,1),(4,6),(2,6),(0,1),head_rows=(0,1)).eligible)
        for patch in [dict(lengths=(2,1)),dict(starts=(0,0)),dict(phase="other"),
                      dict(prompts=(1,True)),dict(valid_rows=(1,)),dict(valid_rows=(False,1))]:
            original=dict(phase="decode",cols=32,lengths=(1,1),starts=(1,4),prompts=(1,4),valid_rows=(0,1))
            with self.assertRaises(ValueError):
                plan(**{**original,**patch})

    def test_compute_and_receipt(self):
        from layer_streaming.dense_compute import rms_order, PACKED_LIVE_ROWS
        from tools.t08_physical import _rms_plan
        from tools.t08_controls import ComputePolicy
        ticket=cut()
        meta=NS(phase=ticket.phase,width=3,request_ids=ticket.ids,starts=ticket.starts,
                query_lengths=ticket.lengths)
        cache=NS(work_item_meta=meta,_pipeline_ticket=ticket,_pipeline_prompts=(127,128,129))
        job=dict(vars(ticket),prompts=cache._pipeline_prompts)
        stage=NS(math_policy=MATH_POLICY,decode_down_warp=True,decode_output_bmm=True,
                 plan=NS(geometry=NS(hidden_size=256)),fusions=("final_head","residual_rms"),
                 options=dict(dense_compute_mode="packed_live_rows"),device=NS(type="cuda"))
        exe=NS(dense_compute_mode=PACKED_LIVE_ROWS,_pipeline_binding=NS(spec=stage),kv_cache=cache)
        for head in (True,False):
            value=rms_order(exe,head=head)
            self.assertTrue(value.eligible)
            self.assertEqual(value,_rms_plan(stage,job,head=head))
        cache._pipeline_ticket=replace(ticket,ids=ticket.ids[::-1])
        with self.assertRaises(ValueError):
            rms_order(exe,head=True)
        cache._pipeline_ticket=ticket
        stage.math_policy=OWNER_INPUT_POLICY
        self.assertIsNone(_rms_plan(stage,job,head=False))
        with self.assertRaises(ValueError):
            rms_order(exe)
        stage.decode_down_warp=False
        self.assertIsNone(rms_order(exe))
        with self.assertRaises(ValueError):
            ComputePolicy.parse({"rms_plan":value.fields()})
        with self.assertRaises(ValueError):
            ComputePolicy.parse({"rms_launch":{}})

    def test_kernel_compatibility_and_streams(self):
        from layer_streaming import fusion_math as f
        from layer_streaming import fused_head_kernel as h
        from tools.t08_physical import _rms_streams, _rms_launch
        self.assertNotEqual(f.identity(),f.identity(ordered=True))
        self.assertEqual(len({h.identity(vector=v, ordered=q)["source_sha256"]
                              for v in (True,False)for q in (True,False)}),4)
        for vector in (True,False):
            before=h._program(vector)[0].split("cooperative_groups::this_grid().sync();")[1]
            after=h._program(vector,True)[0].split("cooperative_groups::this_grid().sync();")[1]
            self.assertEqual(before,after)
        call=_rms_launch(dict(stream=5),7)
        self.assertEqual(call["blocks"],7)
        self.assertEqual(_rms_launch(dict(stream=0,processors=7,occupancy=6),61,vocab=7)["blocks"],42)
        for excess in (7,2**30):
            with self.assertRaises(ValueError):
                _rms_launch(dict(stream=0,processors=7,occupancy=excess),61,vocab=7)
        head=_rms_launch(dict(stream=8,processors=2,occupancy=3),7,vocab=101)
        self.assertEqual(head["blocks"],6)
        program=h.identity(ordered=True)
        events=[dict(name="final_head",detail=dict(rms_plan={},rms_launch=head,identity=program)),
                dict(name="residual_rms", detail=dict(rms_plan={},launch=call))]
        seen={}
        device={}
        _rms_streams(events,seen,(4,5),streamed=False,hardware=device)
        legacy=dict(name="final_head",detail=dict(identity=events[0]["detail"]["identity"],
                                                     vector_plan=dict(launch=head)))
        _rms_streams([legacy],seen,(4,5),streamed=False,hardware=device)
        for update in (dict(processors=3),dict(occupancy=4)):
            legacy["detail"]["vector_plan"]["launch"]=dict(head,**update)
            with self.assertRaises(ValueError):
                _rms_streams([legacy],seen,(4,5),streamed=False,hardware=device)
            changed=dict(events[0]["detail"],rms_launch=dict(head,**update))
            with self.assertRaises(ValueError):
                _rms_streams([dict(name="final_head",detail=changed)],seen,(4,5),streamed=False,hardware=device)
        changed=dict(events[0]["detail"],identity=h.identity(),rms_launch=dict(head,occupancy=2))
        _rms_streams([dict(name="final_head",detail=changed)],seen,(4,5),streamed=False,hardware=device)
        self.assertEqual(seen,{"head":8,0:5})
        with self.assertRaises(ValueError):
            _rms_streams(events,{},(4,5),streamed=True)
        with self.assertRaises(ValueError):
            _rms_streams(events,{},(8,5),streamed=False)
        with self.assertRaises(ValueError):
            _rms_streams(events,{1:5},None,streamed=False)
        with self.assertRaises(ValueError):
            _rms_launch(dict(stream=True),7)
