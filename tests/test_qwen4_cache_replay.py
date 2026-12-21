import copy
import unittest

from tools.qwen4_cache_replay import POLICIES, digest, replay, validate


def repeat():
    rows=[dict(layer=i,ids=[list(range(8))]) for i in range(40)]
    g=dict(layers=40,experts=128,topk=8,expert_bytes=100,vocab=512,common=[8]*41,head_bytes=300,tile_bytes=75)
    t=dict(schema="qwen4.raw_router.v1",geometry=g,identity={},provenance={"kind":"synthetic"},prompt=[3],
           prompt_sha256=digest([3]),forced=[4],generated=[],trajectory="teacher_forced",chunks=[1,1],positions=[0,1],
           steps=[dict(step=i,start=i,phase=("prefill","decode")[i],layers=copy.deepcopy(rows)) for i in range(2)])
    return dict(t,sha256=digest(t))


class CacheReplayTests(unittest.TestCase):
    def test_exact_synthetic_witness(self):
        for slots,global_expected,per_expected in [(256,0,0),(319,0,312),(320,320,320)]:
            for policy,expected in [("global_lru",global_expected),("per_layer_lru",per_expected)]:
                r=replay(repeat(),slots,policy)
                self.assertEqual(r["hits"],expected);self.assertEqual(r["misses"],640-expected)
                self.assertEqual(r["by_phase"]["decode"]["hits"],expected)
                self.assertEqual(r["d2d_cache_fill_bytes"],(640-expected)*100)

    def test_layer_keys_unique_demand_order(self):
        t=repeat();rows=t["steps"][0]["layers"][0]["ids"];rows[0].reverse()
        t["sha256"]=digest({k:v for k,v in t.items() if k!="sha256"})
        groups=[];r=replay(t,320,"global_lru",group_sink=groups)
        self.assertEqual(groups[0]["ordered_unique_expert_ids"],list(range(8)))
        self.assertEqual(groups[1]["hit_expert_ids"],[])
        self.assertEqual(r["unique_expert_bytes"],64000)

    def test_fixed_first_transfer_not_free(self):
        t=repeat()
        for pol in POLICIES:
            r=replay(t,3,pol);self.assertLessEqual(r["allocated_policy_bytes"],300)
            self.assertEqual(r["tracked_h2d_bytes"]+r["saved_h2d_bytes"],replay(t,0,"off")["tracked_h2d_bytes"])
        cold=replay(t,3,"fixed_head");warm=replay(t,3,"fixed_head",warm=True)
        self.assertEqual((cold["saved_h2d_bytes"],warm["saved_h2d_bytes"]),(300,600))
        self.assertIsNone(cold["net_h2d_saved_per_generated_token"])

    def test_reject_forged_digest_and_structural_errors(self):
        t=repeat();t["steps"][0]["start"]=1
        with self.assertRaises(ValueError):validate(t)
        for f in [lambda t:t["positions"].reverse(),lambda t:t["steps"][1].update(phase="prefill"),
                  lambda t:t["steps"][0]["layers"][0].update(ids=[[0]*8]),lambda t:t.update(generated=[8])]:
            t=repeat();f(t);t["sha256"]=digest({k:v for k,v in t.items() if k!="sha256"})
            with self.assertRaises(ValueError):validate(t)

    def test_third_round_and_chronological_reuse(self):
        t=repeat();t["steps"].append(copy.deepcopy(t["steps"][1]));t["steps"][-1].update(step=2,start=2)
        t["chunks"].append(1);t["positions"].append(2);t["forced"].append(5)
        t["sha256"]=digest({k:v for k,v in t.items() if k!="sha256"})
        for slots,total,partitioned in [(256,0,0),(319,0,312),(320,320,320)]:
            for policy,hits in [("global_lru",total),("per_layer_lru",partitioned)]:
                r=replay(t,slots,policy);self.assertEqual([v["hits"] for v in r["by_step"]],[0,hits,hits])
        state={};replay(t,320,"global_lru",shared_state=state)
        self.assertEqual(replay(t,320,"global_lru",shared_state=state)["hits"],960)
        other=copy.deepcopy(t);other["identity"]={"different":"checkpoint"}
        other["sha256"]=digest({k:v for k,v in other.items() if k!="sha256"})
        with self.assertRaises(ValueError):replay(other,320,"global_lru",shared_state=state)
        with self.assertRaises(ValueError):replay(t,319,"global_lru",shared_state=state)

    def test_packed_prefill_deduplicates_without_losing_raw_slot_order(self):
        t=repeat();t.update(chunks=[2,1],prompt=[3,7],prompt_sha256=digest([3,7]),positions=[0,1,2])
        t["steps"][1]["start"]=2
        for layer in t["steps"][0]["layers"]:layer["ids"].append([5,4,3,2,1,0,9,8])
        t["sha256"]=digest({k:v for k,v in t.items() if k!="sha256"})
        ledger=[];r=replay(t,0,"off",group_sink=ledger)
        self.assertEqual(ledger[0]["ordered_unique_expert_ids"],list(range(10)))
        self.assertEqual(t["steps"][0]["layers"][0]["ids"][1],[5,4,3,2,1,0,9,8])
        self.assertEqual(r["by_step"][0]["demands"],400);self.assertEqual(r["by_step"][0]["logical"],640)

    def test_route_tensor_contract_and_source_receipt(self):
        import torch
        from tools.qwen4_cache_replay import make_trace
        t=repeat();g=t["geometry"];table={}
        for j in range(40):
            table[f"layer.{j}.router_ids"]=torch.tensor([[1,0,2,3,4,6,7,5]])
            table[f"layer.{j}.router_weights"]=torch.tensor([[0.125]*8],dtype=torch.bfloat16)
        d=dict(chunks=[1],identity={},positions=[0],input_ids=[3],forced_continuation=[])
        receipt=make_trace(d,[table],g,{"kind":"synthetic"})
        self.assertEqual(receipt["steps"][0]["layers"][0]["ids"][0],[1,0,2,3,4,6,7,5])
        pairs=list(table.items())+[(next(iter(table)),next(iter(table.values())))]
        with self.assertRaises(ValueError):make_trace(d,[pairs],g,{})
        wrong=table.copy();wrong["layer.0.router_ids"]=wrong["layer.0.router_ids"].float()
        with self.assertRaises(ValueError):make_trace(d,[wrong],g,{})
        wrong=table.copy();wrong["layer.0.router_weights"]=torch.tensor([[float('nan')]*8])
        with self.assertRaises(ValueError):make_trace(d,[wrong],g,{})

    def test_holdout_prompt_leak_is_rejected(self):
        from tools.analyze_qwen4_cache_corpus import corpus_analysis
        import tempfile
        from pathlib import Path
        fake=[dict(name=str(i),split=split,domain="en",trace=repeat()) for i,split in enumerate(("train","holdout"))]
        with tempfile.TemporaryDirectory() as d,self.assertRaisesRegex(ValueError,"prompt leak"):
            corpus_analysis(fake,Path(d)/"res")

    def test_snapshot_fails_before_trusting_claimed_source_or_checkpoint(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import torch
        from tools.qwen4_cache_replay import load_snapshot
        from tools.qwen4_artifact_identity import sha256
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);raw=root/"ref.pt";exporter=root/"export.py";exporter.write_text("test")
            torch.save(dict(identity={"config.json":"hash"},provenance=dict(oracle="HF eager CPU",
                torch="2.8.0+cpu",dtype="bfloat16",transformers="5.27.0")),raw)
            with self.assertRaisesRegex(ValueError,"snapshot digest"):
                load_snapshot(raw,root,"wrong","x")
            with patch("tools.qwen4_artifact_identity.checkpoint_identity",return_value={}):
                with self.assertRaisesRegex(ValueError,"checkpoint receipt"):
                    load_snapshot(raw,root,sha256(raw),"x")
            with patch("tools.qwen4_artifact_identity.checkpoint_identity",return_value={"config.json":"hash"}):
                with self.assertRaisesRegex(ValueError,"historical raw"):
                    load_snapshot(raw,root,sha256(raw),sha256(exporter),exporter_file=exporter)

    def test_sim_source_root_preserves_observed_file_digests(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import torch
        from tools.qwen4_cache_replay import load_snapshot
        from tools.qwen4_artifact_identity import sha256
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);raw=root/"raw.pt";step=root/"trace_step_0000.pt";h="0"*64
            torch.save({},step)
            info=dict(producer="cascade.qwen4",mode="cpu_simulation",device="sim",source_sha256=h,
                      runner="tools/qwen4_streaming_research.py")
            torch.save(dict(identity={},chunks=[1],provenance=info,trace_digests={step.name:sha256(step)},
                            trace_layer_types=["linear_attention"],trace_scope="full",sampling="teacher_forced_direct_same_binding"),raw)
            (root/"config.json").write_text('{"text_config":{"layer_types":["linear_attention"]}}')
            import json
            report=root/"report.json";report.write_text(json.dumps(dict(raw_sha256=sha256(raw),identity={},provenance=info,
                                                                     budget=dict(transfer=dict(head_rows=7)))))
            with patch("tools.qwen4_artifact_identity.checkpoint_identity",return_value={}), \
                    patch("tools.qwen4_artifact_identity.source_fingerprint",return_value=h), \
                    patch("tools.qwen4_cache_replay.geometry",return_value={}), \
                    patch("tools.qwen4_cache_replay.make_trace",side_effect=lambda a,b,c,p:p):
                prov=load_snapshot(raw,root,sha256(raw),h,source_root=root,report_sha=sha256(report))
                self.assertEqual(prov["files"],{raw.name:sha256(raw),step.name:sha256(step),report.name:sha256(report)})

    def test_partial_head_tile_and_single_step_break_even(self):
        t=repeat();t["geometry"].update(head_bytes=350,tile_bytes=100)
        t["steps"]=t["steps"][:1];t.update(chunks=[1],forced=[],positions=[0])
        t["sha256"]=digest({k:v for k,v in t.items() if k!="sha256"})
        r=replay(t,4,"fixed_head_tiles")
        self.assertEqual(r["fixed_groups_selected"],4);self.assertEqual(r["init_fixed_bytes"],350)
        self.assertEqual(r["saved_h2d_bytes"],0);self.assertIsNone(r["fixed_positive_saving_step"])
        self.assertEqual(r["planned_pack_submissions"],320+41+4)
        self.assertEqual(replay(t,3,"fixed_head_tiles")["init_fixed_bytes"],300)

    def test_ledger_rejects_reordered_access_or_wrong_bytes(self):
        from tools.verify_qwen4_cache_ledger import compare
        t=repeat();receipt=[];replay(t,0,"off",group_sink=receipt)
        for row in receipt:row.update(kind="route_group",run_id="tiny",request_id=11,
            expert_bytes=100,logical_expert_bytes=800,unique_expert_bytes=800,hit_bytes=0,miss_bytes=800)
        self.assertEqual(compare(t,receipt,0)["groups"],80)
        receipt[0]["miss_expert_ids"].reverse()
        with self.assertRaises(ValueError):compare(t,receipt,0)
        receipt[0]["miss_expert_ids"].reverse();receipt[0]["miss_bytes"]-=1
        with self.assertRaises(ValueError):compare(t,receipt,0)
    def test_incomplete_or_repartitioned_corpus_no_ranking(self):
        from tools.analyze_qwen4_cache_corpus import check_complete
        cases=[dict(split=s,domain=d) for s in ("train","holdout") for d in ("zh","en","code") for _ in range(2)]
        check_complete(cases)
        for x in (cases[:-1],cases[6:]+cases[:6],[dict(split="train",domain="zh")]*12):
            with self.assertRaises(ValueError):check_complete(x)

    def test_multitoken_forced_direct_not_greedy_scheduler(self):
        t=repeat();t["chunks"]=[1,2];t["positions"]=[0,1,2];t["forced"]=[4,6]
        for layer in t["steps"][1]["layers"]:layer["ids"].append(list(range(8)))
        def reseal():
            t["sha256"]=digest({k:v for k,v in t.items() if k!="sha256"})
        reseal();self.assertEqual(replay(t,320,"global_lru")["by_phase"]["decode"]["logical"],640)
        t.update(forced=[],generated=[4,6,7],trajectory="natural_greedy");reseal()
        with self.assertRaises(ValueError):validate(t)
