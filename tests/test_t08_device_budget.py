"""Compressed and detailed deployment budgets are byte counts, not real numbers."""
from unittest import TestCase
from types import SimpleNamespace as NS
from unittest.mock import patch

from tools.t08_plan import envelope, placement


def rank():
    return dict(host_pageable_bytes=1, host_pinned_bytes=2, host_load_temp_bytes=3, host_total_bytes=6,
                gpu_weight_bytes=8, gpu_kv_bytes=8, gpu_activation_bytes=4, gpu_attention_workspace_bytes=8,
                gpu_safety_margin_bytes=4, gpu_inflight_bytes=1, gpu_communication_bytes=1, gpu_total_bytes=34)


class DeviceBudget(TestCase):
    def test_placement_uses_real_mapping_and_per_rank_budgets(self):
        work = dict(layer_counts=[1,2], options={}, page_size=16, page_count=4, max_active=2,
                    max_batch_size=2, max_work_item_tokens=4, prefill_chunk_tokens=2,
                    max_context_tokens=4, top_k=1, max_inflight=1, rank_options=({},{"gpu_free_bytes":700}))
        item=NS(budget=NS(as_dict=rank), preparation=None, fusion_sites=lambda:[],
                rank=NS(layer_start=0,layer_stop=1,weight_names=(),host_weight_bytes=6))
        with patch("layer_streaming.pipeline_rank.plan_pipeline_rank",return_value=item) as planner:
            placement(None,work)
            self.assertEqual(planner.call_args.args[1],(("cuda:0",1),("cuda:1",2)))
            self.assertEqual(planner.call_args.kwargs["gpu_free_bytes"],700)
            self.assertNotIn("gpu_free_bytes",planner.call_args_list[0].kwargs)
            placement(None,dict(work,device="cpu"))
            self.assertEqual(planner.call_args.args[1],(("cpu:0",1),("cpu:1",2)))
            placement(None,dict(work,devices=["left","right"]))
            self.assertEqual(planner.call_args.args[1],(("left",1),("right",2)))
            planner.reset_mock()
            for changed in (dict(devices=["a","a"]),dict(devices="ab"),dict(devices=["a"]),
                            dict(rank_options=[{}]),dict(rank_options=[{},{"decode_input_bmm":False}]),
                            dict(rank_options=[{},{"gpu_free_bytes":True}])):
                with self.subTest(changed=changed),self.assertRaises(ValueError):
                    placement(None,dict(work,**changed))
            planner.assert_not_called()

    def test_no_negative_offset_or_numeric_coercion(self):
        clean = rank()
        self.assertEqual(envelope([clean])["device_bytes"], [34])
        for key in clean:
            for invalid in (-8, True, 1.25, float(clean[key])):
                item = dict(clean)
                total = key.split("_")[0] + "_total_bytes"
                if total != key:
                    item[total] += invalid - clean[key]
                item[key] = invalid
                with self.subTest(key=key,value=invalid), self.assertRaises(ValueError):
                    envelope([item])
        with self.assertRaises(ValueError):
            envelope([dict(clean,host_total_bytes=True,host_pinned_bytes=0,host_load_temp_bytes=0)])

    def test_shared_pages_and_detailed_reservations(self):
        item = dict(rank(), gpu_safety_margin_bytes=0, gpu_communication_bytes=0, gpu_total_bytes=29,
                    gpu_transfer_slots_bytes=8, gpu_workspace_bytes=0, gpu_resident_bytes=0,
                    host_preparation_bytes=9)
        pages = [((5,0,7),7),((5,0,7),7),((5,7,14),7)]
        result = envelope([item,item],shared=pages,local=True)
        self.assertEqual(result["private_bytes"], 30)
        self.assertEqual(result["locked_subset"], 4)
        self.assertEqual(result["shared_bytes"], 14)
        self.assertEqual(result["device_bytes"], [58])
        for delta in (dict(gpu_workspace_bytes=False), dict(gpu_workspace_bytes=1),
                      dict(gpu_resident_bytes=-4,gpu_transfer_slots_bytes=12),
                      dict(host_preparation_bytes=-1),dict(host_preparation_bytes=0.0)):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                envelope([dict(item,**delta)])
        for extra in (((5,False,7),7),((5,0,7),8),((5,0,7),7.0)):
            with self.subTest(extra=extra),self.assertRaises(ValueError):
                envelope([item],shared=[*pages,extra])
        with self.assertRaises(ValueError):
            envelope([dict(rank(),gpu_resident_bytes=1)])
