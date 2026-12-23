"""Guarded CPU acceptance matrix and direct-FA2 early admission checks."""
from types import SimpleNamespace
from unittest import TestCase, mock
import torch
from tools.acceptance_matrix_v1 import freeze_matrix, add_live_case
from layer_streaming.attention.paged.flash2_physical import Flash2PagedResearchPlan
from layer_streaming.attention.paged.flash2_bf16 import Flash2PagedBF16Research
from layer_streaming.kv.errors import KVUnsupportedError
from layer_streaming.kv.runtime import PagedKVRuntime
from layer_streaming.kv_policy import KVPolicy


def matrix(**changes):
    args=dict(geometry=(4,2,16),vocab=97,model_context=4096,target_sm="sm89",
              max_active=6,max_width=5,page_size=16,max_context=2052,max_chunk=15,
              max_batch_tokens=24,workspace_bytes=32<<20,include_fa2=True)
    return freeze_matrix(**dict(args,**changes))


class AcceptanceMatrix(TestCase):
    def test_fixed_panel_and_separate_visible_and_reservation(self):
        a=matrix(); add_live_case(a)
        p=[x for x in a["cases"] if x["panel"]=="primary"]
        self.assertEqual([x["limits"]["max_batch_requests"] for x in p],[1,2,3,4,5])
        self.assertTrue(all(len(x["requests"])==8 and
            all(len(r["prompt_ids"])==16 and len(r["forced_ids"])==32 for r in x["requests"]) for x in p))
        self.assertTrue(all(x["requests"]==p[0]["requests"] for x in p))
        b={r["visible_tokens"]:r for r in a["attention_boundaries"]}
        self.assertTrue({15,16,17,63,64,65,2047,2048,2049,2050,2051,2052,2053}<=set(b))
        self.assertEqual((b[2052]["physical_operator_expected"],b[2052]["service_expected"]),("ACCEPT","REJECT"))
        self.assertEqual(b[2053]["physical_operator_expected"],"REJECT")
        self.assertEqual(a["fa2"]["status"],"REJECT_UNSUPPORTED_TARGET")
        self.assertEqual(a["GPU"],"NOT_RUN")
        self.assertEqual(a["width_overflow"]["maximum_physical_width"],5)
        q=next(x for x in a["cases"] if x["case_id"]=="a2-active6-step4-chunk15-total24")
        self.assertEqual((q["limits"]["max_active"],q["limits"]["max_batch_requests"],
                          q["limits"]["prefill_chunk_tokens"],q["limits"]["max_batch_tokens"]),(6,4,15,24))
        live=next(x for x in a["cases"] if x["case_id"]=="live-join-cancel")
        self.assertEqual(live["requests"][-1]["cancel_tick"],6)
        self.assertTrue(live["assertions"]["require_post_cancel"])

    def test_capability_widths_keep_primary_rows_and_record_overflow(self):
        a=matrix(max_width=13,max_active=16,probe_widths=(6,9,11,14),max_batch_tokens=32)
        widths={c["case_id"]:c for c in a["cases"]}
        for n in (2,6,7,9,11,12,13):
            primary=widths[f"primary-N{n}"]
            self.assertEqual((sum(len(r["prompt_ids"]) for r in primary["requests"]),
                              sum(len(r["forced_ids"]) for r in primary["requests"])),(128,256))
            c=widths[f"width-N{n}"] if n>8 else primary
            self.assertEqual(c["assertions"]["required_widths"],[n])
        self.assertTrue(any(x["id"]=="width-14" and x["reason"]=="OUTSIDE_SCOPE" for x in a["unavailable"]))
        self.assertNotIn("primary-N14",widths)
        self.assertRaises(ValueError,matrix,probe_widths=(True,))
        self.assertRaises(ValueError,matrix,probe_widths=(3,3))

    def test_scope_rejects_not_silently_shrinks(self):
        a=matrix(max_width=2,max_active=2,max_context=32,max_chunk=8,max_batch_tokens=12)
        self.assertFalse(any(x["panel"]=="primary" for x in a["cases"]))
        self.assertEqual(a["production_qualification"],"NOT_QUALIFIED")
        self.assertTrue(all(x["status"]=="NOT_RUN_SCOPE_TOO_SMALL" for x in a["performance"]))
        with self.assertRaises(ValueError): matrix(max_context=5000)
        with self.assertRaises(ValueError): matrix(geometry=(5,2,16))
        with self.assertRaises(ValueError): matrix(workspace_bytes=1)
        with self.assertRaises(ValueError): matrix(max_active=2)

    def test_fa2_scope_and_no_allocation_before_operator_validation(self):
        plan=Flash2PagedResearchPlan(0,(4,2,16),16,3,65,15,16<<20)
        reg=plan.registry()
        name=Flash2PagedBF16Research.name
        backend=reg.get(name).attention_backend
        policy=KVPolicy(attention_backend=name,page_size=16,dtype="bf16")
        with mock.patch("layer_streaming.kv.runtime_validation.detected_architecture",return_value="sm86"), \
             mock.patch.object(backend,"_check_device"), \
             mock.patch("layer_streaming.attention.paged.flash2_bf16.flash2_kernel",
                        side_effect=KVUnsupportedError("missing operator")) as op, \
             mock.patch("layer_streaming.kv.runtime.GPUKVStore",side_effect=AssertionError("allocated before admission")) as alloc:
            with self.assertRaisesRegex(KVUnsupportedError,"missing operator"):
                PagedKVRuntime(1,4,2,16,8,page_size=16,dtype=torch.bfloat16,device="cuda:0",
                    policy=policy,provider_registry=reg,prefill_backend=name)
            op.assert_called_once(); alloc.assert_not_called()
        for value in (66,0,True):
            with self.assertRaises(KVUnsupportedError):
                backend.validate_request_length(value)
        with self.assertRaises(KVUnsupportedError): backend.validate_page_capacity(1<<30,0)
        state=SimpleNamespace(request_id=1,pending_append=None,sequence_length=64)
        backend.admit_append((state,),(1,))
        with self.assertRaises(KVUnsupportedError): backend.admit_append((state,),(2,))
        q=torch.zeros((1,4,16),dtype=torch.bfloat16)
        batch=SimpleNamespace(batch_size=1,host_query_lengths=(1,),host_sequence_lengths=(65,))
        backend.admit_attention(batch,q,q.device,True,False,"decode",8)
        batch.host_sequence_lengths=(66,)
        with self.assertRaises(KVUnsupportedError):
            backend.admit_attention(batch,q,q.device,True,False,"decode",8)

    def test_three_geometry_classes_and_direct_fa2_separate_scope(self):
        for geo,label in (((3,3,16),"MHA"),((4,2,16),"GQA"),((5,1,16),"MQA")):
            a=matrix(geometry=geo,target_sm="sm86",max_context=65)
            self.assertEqual(a["scope"]["geometry_class"],label)
            self.assertEqual(a["fa2"]["status"],"PLAN_ONLY_NOT_QUALIFIED")
            self.assertEqual(a["fa2"]["operator_call_width"],1)
