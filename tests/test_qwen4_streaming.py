"""CPU-only transfer/compute regressions. No CUDA probes or production qualification."""
import copy
import unittest
from unittest.mock import patch
import torch

from test_qwen4_text_cpu import mini
from layer_streaming.qwen4_text_cpu import Qwen4TextCPUSession
from layer_streaming.qwen4_transfer import P, IndexedWeights, plan_transfer, make_transport
from layer_streaming.qwen4_streaming import Qwen4StreamingExecutor
from layer_streaming.qwen4_paged_state import QSAPagePool
from layer_streaming.state_resources import Step, Lease

def fixture(layers=None,bf=True):
    cfg,w=mini()
    if layers:
        t=cfg["text_config"]
        out={k:v for k,v in w.items() if ".layers." not in k}
        for i,k in enumerate(layers):
            src=0 if k=="linear_attention" else 1
            old=P+f"layers.{src}."
            for n,z in w.items():
                if n.startswith(old) and (i==1 or ".ple." not in n):
                    out[P+f"layers.{i}."+n[len(old):]]=z.clone()
        w=out; t["layer_types"]=layers;t["num_hidden_layers"]=len(layers); t["ple_layer_ids"]=[2]
    if bf:
        cfg["dtype"]="bfloat16"
        w={k:v.bfloat16() if v.is_floating_point() else v for k,v in w.items()}
    return cfg,w

class Qwen4StreamingTests(unittest.TestCase):
    def test_slot_plans_dedup_cache_and_layer_math(self):
        cfg,w=fixture(); ids=torch.tensor([[2,5,0,3,7]])
        for slots,pref,cache in [(1,False,0),(2,False,0),(2,True,1),(2,True,16)]:
            with self.subTest(slots=slots,pref=pref,cache=cache):
                p=plan_transfer(cfg,slots=slots,head_rows=7,max_prefill_tokens=4,
                                prefetch=pref,expert_cache_entries=cache)
                tr=make_transport(p,device="sim")
                e=Qwen4StreamingExecutor(w,cfg,transport=tr,max_context=32,head_rows=7)
                c=cfg["text_config"]
                pool=QSAPagePool(c["layer_types"],pages=8,page_size=2,head_dim=c["head_dim"],
                                 kv_heads=c["num_key_value_heads"],dtype=e.dtype,device="cpu")
                ref=Qwen4TextCPUSession(cfg,w,dtype=e.dtype)
                lease=Lease(1,1); pos=0;state={}
                for stop in (3,4,5):
                    tx=pool.begin(Step(lease,pos,stop));tx.mark_submitted()
                    z,state,f=e.step(ids[:,pos:stop],position=pos,previous_state=state,pages=tx)
                    tx.commit(f.wait)
                    expected=ref.append(ids[:,pos:stop],expected_position=pos)
                    self.assertTrue(torch.equal(z,expected),(z-expected).abs().max())
                    pos=stop
                self.assertEqual(tr.counters["requested_unique_expert_bytes"],
                                 tr.counters["routed_expert_planned_bytes"]+tr.counters["cache_hit_bytes"])
                self.assertGreater(tr.counters["routed_expert_logical_bytes"],
                                   tr.counters["requested_unique_expert_bytes"])
                self.assertEqual(tr.counters["cache_hit_bytes"]>0,cache>0 and cache>=16)
                self.assertEqual(tr.counters["h2d_submitted_bytes"],0)
                pool.release(lease);self.assertEqual(pool.snapshot()["allocated_pages"],0)
                ref.close();e.close();pool.close()

    def test_full_40_layer_sequence_and_traces(self):
        kinds=(["linear_attention"]*3+["indexed_attention"])*10
        cfg,w=fixture(kinds)
        p=plan_transfer(cfg,head_rows=8,slots=1)
        tr=make_transport(p,device="sim"); trace={}
        e=Qwen4StreamingExecutor(w,cfg,transport=tr,max_context=32,head_rows=8,
                                 trace=lambda k,t:trace.update({k:t.detach().clone()}))
        pool=QSAPagePool(kinds,pages=4,page_size=2,kv_heads=1,head_dim=4,dtype=e.dtype,device="cpu")
        ids=torch.tensor([[2,5]]);lease=Lease(1,1);tx=pool.begin(Step(lease,0,2));tx.mark_submitted()
        z,_,done=e.step(ids,position=0,previous_state={},pages=tx);tx.commit(done.wait)
        ref=Qwen4TextCPUSession(cfg,w,dtype=e.dtype)
        self.assertTrue(torch.equal(z,ref.append(ids,expected_position=0)))
        self.assertEqual(len([k for k in trace if k.endswith(".out")]),40)
        self.assertEqual(len([k for k in trace if k.endswith(".qsa_visible")]),10)
        self.assertEqual(len([k for k in trace if k.endswith(".recurrent")]),30)
        self.assertTrue(trace["layer.3.qsa_visible"][0].equal(torch.tensor([[True,False],[True,True]])))
        ref.close();pool.release(lease);pool.close();e.close()

    def test_expert_slice_wrong_axis_detected(self):
        cfg,w=fixture()
        idx=IndexedWeights(w,cfg)
        for eid in (0,2,3):
            rows=dict(idx.expert(0,eid)); raw=w[P+"layers.0.mlp.experts.gate_up_proj"]
            self.assertTrue(torch.equal(rows["gate"],raw[eid,:4,:]))
            self.assertTrue(torch.equal(rows["up"],raw[eid,4:,:]))
            self.assertTrue(torch.equal(rows["down"],w[P+"layers.0.mlp.experts.down_proj"][eid]))
            self.assertFalse(torch.equal(rows["gate"],raw[:,eid,:]))
        with self.assertRaises(KeyError): idx.expert(0,4)

    def test_plan_rejects_bad_limits_and_wrong_mode(self):
        cfg,w=fixture()
        for controls in (dict(slots=0),dict(slots=True),dict(prefetch=1),dict(max_prefill_tokens=0)):
            with self.assertRaises(ValueError): plan_transfer(cfg,**controls)
        p=plan_transfer(cfg,head_rows=7)
        with self.assertRaises(ValueError): make_transport(p,device="cpu")
        tr=make_transport(p,device="sim")
        with self.assertRaises(ValueError): Qwen4StreamingExecutor(w,cfg,transport=tr,max_context=16,head_rows=6)
        e=Qwen4StreamingExecutor(w,cfg,transport=tr,max_context=16,head_rows=7)
        with self.assertRaises(ValueError): Qwen4StreamingExecutor(w,cfg,transport=tr,max_context=16,head_rows=7)
        with self.assertRaises(ValueError): e.step(torch.tensor([[2]]),position=1,previous_state={},pages=None)
        e.close()

    def test_ticket_generation_owner_and_double_consume(self):
        cfg,_=fixture()
        p=plan_transfer(cfg,slots=1); tr=make_transport(p,device="sim"); other=make_transport(p,device="sim")
        def put(v): return tr.submit([("x",torch.tensor([v]))],"fixture")
        a=put(11)
        with tr.consume(a) as z:
            self.assertEqual(int(z["x"][0]),11)
            with self.assertRaises(RuntimeError):
                with tr.consume(a): pass
            with self.assertRaises(RuntimeError): tr.close()
        b=put(22)
        with self.assertRaises(RuntimeError):
            with tr.consume(a): pass
        with self.assertRaises(RuntimeError):
            with other.consume(b): pass
        with self.assertRaises(RuntimeError): put(33)
        self.assertFalse(tr.quarantined or other.quarantined)
        with tr.consume(b) as z: self.assertEqual(int(z["x"][0]),22)
        with self.assertRaises(ValueError): tr.submit([("bf",torch.ones(1).bfloat16()),("i",torch.ones(1).long())],"bad")
        tr.close();other.close()

    def test_post_copy_failure_quarantines_slots(self):
        cfg,_=fixture()
        tr=make_transport(plan_transfer(cfg,slots=1),device="sim")
        with self.assertRaisesRegex(RuntimeError,"consumer failed"):
            with tr.pack([("s",torch.ones(2))],"fixture"):
                raise RuntimeError("consumer failed")
        self.assertTrue(tr.quarantined)
        with self.assertRaises(RuntimeError): tr.submit([("s",torch.ones(2))],"fixture")
        tr.close();tr.close()

if __name__=="__main__":
    unittest.main()
