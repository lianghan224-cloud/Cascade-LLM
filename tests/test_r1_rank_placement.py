"""Header-only planning and synthetic transfer receipts. No accelerator operations."""
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from layer_streaming.pipeline_rank import plan_pipeline_rank
from layer_streaming.placement import build_rank_transformer_placement, check_transformer_placement, resident_runs
from tools.t08_large import build
from tools.t08_physical import _vocab_work
from tools.t08_plan import admit, controls, GIB, large_controls
from tests.test_r1_rank_lease import topology


class Placement(unittest.TestCase):
    def test_noncontiguous_selection_and_resident_tail(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            config=dict(model_type="llama",num_hidden_layers=11,hidden_size=4096,intermediate_size=14336,
                        num_attention_heads=32,num_key_value_heads=8,head_dim=128,vocab_size=128256,
                        torch_dtype="bfloat16",tie_word_embeddings=False,max_position_embeddings=131072,
                        rope_theta=500000.0,rms_norm_eps=1e-5,attention_bias=False,hidden_act="silu")
            (root/"config.json").write_text(json.dumps(config))
            layout=(("cuda:5",2),("cuda:1",6),("cuda:3",3))
            opts=dict(controls("D",[],2,0,256,large=True),device="cuda:0",page_count=64,page_size=16,
                      max_active=5,max_batch_size=3,max_work_item_tokens=96,prefill_chunk_tokens=32,
                      max_context_tokens=128,top_k=5,max_inflight=2,validate_headers=False)
            for chosen in ([2,4,5,7,10],list(range(11)),[0,8],[]):
                seen=[]
                for i in range(len(layout)):
                    stage=plan_pipeline_rank(root,layout,i,resident_layer_ids=chosen,**opts)
                    plan=stage.plan
                    placement=build_rank_transformer_placement(plan,pipeline=True,resident_layer_ids=chosen)
                    check_transformer_placement(plan,placement)
                    seen.extend(stage.budget.resident_layer_ids)
                    self.assertEqual(stage.budget.resident_layer_ids,placement.resident_layer_ids)
                    self.assertEqual(stage.budget.streamed_matrix_bytes_per_pass,
                                     sum(u.transfer_bytes for u in plan.units if u.layer_id not in chosen))
                    before,tail=resident_runs(plan.units,placement.resident_unit_ids)
                    order=[]
                    for unit in plan.units:
                        if unit.unit_id in placement.streamed_unit_ids:
                            order.extend(before.pop(unit.unit_id,()))
                            order.append(unit)
                    self.assertFalse(before)
                    self.assertEqual(tuple(order)+tail,tuple(plan.units))
                    with self.assertRaises(ValueError):
                        check_transformer_placement(plan,replace(placement,streamed_unit_ids=("fake",)))
                self.assertEqual(seen,chosen)
            for bad in ([0,0],[11],[True],[0,1.0],[-1]):
                with self.assertRaises(ValueError):
                    plan_pipeline_rank(root,layout,0,resident_layer_ids=bad,**opts)
            with self.assertRaises(ValueError):
                plan_pipeline_rank(root,layout,1,resident_layer_ids=[2],**dict(opts,resident_prefix_layers=1))

    def test_streamed_vocabulary_last_tile_and_slot_ownership(self):
        plan=SimpleNamespace(geometry=SimpleNamespace(hidden_size=32,vocab_size=11),
                             vocab=SimpleNamespace(chunk_rows=2,stream_embedding=True,stream_lm_head=True))
        stage=SimpleNamespace(plan=plan,rank=0,topology=[0],device=SimpleNamespace(type="cuda"),options={"slots":2})
        taps=defaultdict(list)
        def add(key,event,stream,**kw):
            taps["vocab_"+key].append(dict(event_id=event,stream=stream,time_ns=sum(map(len,taps.values())),**kw))
        job=dict(lengths=[2,3])
        add("embedding_ready",1,10,nbytes=320)
        add("embedding_wait",1,20)
        add("head_input",2,30,vocab_size=11)
        add("head_wait",2,20)
        tiles=((0,4),(4,4),(8,3))
        for tile,(start,n) in enumerate(tiles):
            slot=tile%2
            if tile==2:
                add("reuse",20,10,slot=slot)
            for row in range(start,start+n,2):
                end=min(start+n,row+2)
                add("copy",3+row,10,slot=slot,tile=tile,start=row,end=end,nbytes=64*(end-row))
            add("copy_wait",3+row,20,slot=slot,tile=tile)
            add("retire",20+tile,20,slot=slot,tile=tile)
        add("drained",22,30)
        self.assertEqual(_vocab_work(stage,job,taps,tiles),64*(11+5))
        for key,field in (("copy","nbytes"),("reuse","event_id"),("retire","slot"),("drained","event_id")):
            event=taps["vocab_"+key][-1]
            event[field]+=1
            with self.assertRaises(ValueError):
                _vocab_work(stage,job,taps,tiles)
            event[field]-=1
        with self.assertRaises(ValueError):
            _vocab_work(stage,job,taps,())

    @unittest.skipUnless("R1_70B_METADATA" in os.environ,"requires local safetensors headers and tokenizer")
    def test_real_70b_headers_rental_budget_and_workload(self):
        path=Path(os.environ["R1_70B_METADATA"]).resolve(strict=True)
        records={}
        obs=dict(available=216*GIB,capacity=240_000_000_000,memlock=8*GIB,cpu=8)
        disk=80*GIB
        for prefix,ids,expected in ((16,None,[38.25,63.75]),(0,[*range(8),*range(40,48)],[51,51])):
            plans=large_controls(path,prefix,2,cuts=[40,40],resident_layer_ids=ids)
            for rec in plans["controls"]:
                single=rec["control"]=="single-natural"
                self.assertEqual([x/GIB for x in rec["per_pass"]],[102] if single else expected)
                self.assertEqual(rec["matrix_bytes_per_round"],rec["microbatches"]*102*GIB)
                self.assertEqual([layer for r in rec["ranks"] for layer in r["budget"]["resident_layer_ids"]],
                                 list(range(16)) if ids is None else ids)
                budget=rec["resources"]
                cards=[40*GIB]*len(rec["ranks"])
                admit(budget,obs,disk,cards,obs["capacity"])
                for key in ("available","capacity","memlock","cpu"):
                    changed=dict(obs,**{key:budget[key]-1})
                    with self.assertRaises(ValueError):
                        admit(budget,changed,disk,cards,obs["capacity"])
                for i,amount in enumerate(budget["device_bytes"]):
                    local=list(cards)
                    local[i]=amount-1
                    with self.assertRaises(ValueError):
                        admit(budget,obs,disk,local,obs["capacity"])
                for space,grant in ((budget["disk_exclusive"],obs["capacity"]),(disk,budget["capacity"]-1)):
                    with self.assertRaises(ValueError):
                        admit(budget,obs,space,cards,grant)
            records["global" if prefix else "per-stage"]=plans
        legacy=build(path,"pp-pipeline",16,2,None,1200,lanes=3)
        self.assertEqual(len(legacy["work"]["requests"]),6)
        self.assertEqual(legacy["work"]["cohort_sizes"],[2,2,2])
        top=dict(topology(4),layer_counts=[17,23,19,21])
        general=build(path,"pp-pipeline",0,2,None,1200,width=5,split=3,lanes=2,
                      resident_layer_ids=[*range(8),*range(40,48)],topology=top)
        self.assertEqual(general["topology"],top)
        self.assertEqual(general["work"]["cohort_sizes"],[2,2,1])
        self.assertEqual(general["work"]["max_inflight"],2)
        self.assertEqual(general["matrix_bytes_per_round"],306*GIB)
        if "R1_RANK_EVIDENCE" in os.environ:
            out=Path(os.environ["R1_RANK_EVIDENCE"])/"headers.json"
            records.update(observed_fixture=obs,disk_fixture=disk,cards_fixture=40*GIB,device_probe=False,
                           config_sha256=sha256((path/"config.json").read_bytes()).hexdigest(),
                           index_sha256=sha256((path/"model.safetensors.index.json").read_bytes()).hexdigest(),
                           workloads={k:{f:p["work"][f] for f in ("layer_counts","cohort_sizes","max_active",
                                     "max_inflight","page_count","max_batch_size","max_work_item_tokens")}
                                     for k,p in (("lanes-3",legacy),("mixed-tail",general))})
            out.write_text(json.dumps(records))
