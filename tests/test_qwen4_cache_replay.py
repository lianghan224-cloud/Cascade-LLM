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

