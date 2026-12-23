"""New scopes use explicit legacy boundaries. No CUDA/runtime qualification here."""
from dataclasses import replace
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
import torch

from layer_streaming.attention.paged import native_varlen_pack as core
from layer_streaming.batch_schedule import WorkItemMeta
from layer_streaming.kv.ragged_api import RaggedBatchKVCache
from tests.test_dynamic_varlen_independent import budget, make_case
from layer_streaming.attention.paged.abi import PagedAttentionInput


class HardcodeRaggedTest(unittest.TestCase):
    def test_n1_to_16_three_geometries_two_pages_against_logical_weights(self):
        for n in range(1, 17):
            for h, k, d in ((4,4,16),(4,2,16),(4,1,16)):
                for p in (4,16):
                    with self.subTest(n=n,g=(h,k,d),page=p):
                        lens=tuple((p-1,p,p+1,2*p+1)[i%4] for i in range(n))
                        req,gold=make_case(n,(h,k,d),p,lengths=lens)
                        kw=dict(expected_device="cpu",host_abi_type=PagedAttentionInput,
                                rows=n,geometry=(h,k,d),page_size=p,max_visible=max(lens),workspace_bytes=budget(req))
                        lookup=core.prepare_lookup_torch(req,**kw)
                        operands,metrics=core.pack_torch_operands(req,lookup)
                        self.assertEqual(operands[3].tolist(),list(range(n+1)))
                        for column,actual in enumerate(operands[1:3]):
                            want=torch.cat([row[column].repeat_interleave(h//k,1) for row in gold])
                            self.assertTrue(torch.equal(actual,want))
                        for change in (dict(workspace_bytes=budget(req)-1),dict(max_visible=max(lens)-1)):
                            with self.assertRaises(ValueError): core.prepare_lookup_torch(req,**(kw|change))
                        self.assertTrue(metrics["gathers_full_visible_kv"])
        with self.assertRaises(TypeError):
            core.prepare_lookup_torch(req,expected_device="cpu",host_abi_type=PagedAttentionInput)

    def test_missing_or_replaced_metadata_cannot_submit_or_attend(self):
        rt=Mock(num_kv_heads=1,num_query_heads=1,head_dim=1)
        st=NS(request_id=3,sequence_length=15,pending_append=None,version=1)
        a=RaggedBatchKVCache(rt,(st,))
        x=torch.ones(1,1,1,1)
        a.set_work_item((1,))
        with self.assertRaisesRegex(ValueError,"scheduled work item"):
            a.append_only(0,x,x)
        rt.append.assert_not_called()
        m=WorkItemMeta.capture("prefill",(st,),(1,),((15,),))
        a.work_item_meta=m
        a.set_work_item((1,))
        a.work_item_meta=replace(m, phase="decode")
        with self.assertRaisesRegex(ValueError,"replaced"):
            a.append_only(0,x,x)
        a.work_item_meta=m
        with self.assertRaisesRegex(ValueError,"scheduled work item"):
            a.attend(0,x,position_ids=torch.tensor([[15]]))
        a.append_only(0,x,x)
        rt.attend.return_value=NS(output=torch.ones(1,1,1))
        a.attend(0,x,position_ids=torch.tensor([[15]]))
        self.assertEqual(rt.attend.call_args.kwargs["phase"],"prefill")
        a.work_item_meta=None
        with self.assertRaisesRegex(ValueError,"scheduled work item"):
            a.attend(0,x,position_ids=torch.tensor([[15]]))
        rt.attend.assert_called_once()
        legacy=RaggedBatchKVCache.legacy(rt,(st,)).set_work_item((1,))
        legacy.append_only(0,x,x)
        legacy.attend(0,x,position_ids=torch.tensor([[15]]))
        self.assertEqual(rt.attend.call_args.kwargs["phase"],"decode")

    def test_new_declarations_do_not_consult_legacy_recipes(self):
        from tests.test_dynamic_varlen_route_independent import plan
        from layer_streaming.batch_schedule_compat import _project_batch_capability
        for n in (6,11,13):
            item=plan(max_batch_requests=n)
            provider=item.registry().get(item.provider).attention_backend
            with patch("layer_streaming.legacy_schedule_capability.project_fixed_recipe",
                       side_effect=AssertionError("legacy recipe consulted")):
                cap=_project_batch_capability(provider,item.provider)
            self.assertEqual(cap.decode_widths,range(1,n+1))
            self.assertNotIn(n+1,cap.decode_widths)

    def test_direct_page_rows_report_singleton_width_not_outer_batch(self):
        from tests.test_flash2_physical_domain import make,PLAN
        from layer_streaming.attention.paged.flash2_bf16 import Flash2PagedBF16Research
        req,_=make(PLAN)
        req.validate=lambda: None
        op=Flash2PagedBF16Research(PLAN)
        dims=[]
        def leaf(**kw):
            self.assertEqual(kw["k"].data_ptr(),req.key_pool_view.data_ptr())
            self.assertEqual(kw["v"].data_ptr(),req.value_pool_view.data_ptr())
            dims.append(kw["block_table"].shape[0])
            kw["out"].zero_()
        with patch.object(op,"_check_device"),patch("layer_streaming.attention.paged.flash2_bf16.flash2_kernel",return_value=leaf):
            met=op.prefill(req).provider_metrics
        self.assertEqual(dims,[1,1,1])
        self.assertEqual((met["scheduled_request_count"],met["attention_operator_calls"],met["attention_batch_size"]),(3,3,1))
        self.assertFalse(met["gathers_full_visible_kv"])
