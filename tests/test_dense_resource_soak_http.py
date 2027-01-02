"""Real loopback TCP/HTTP, separate from guarded CPU profiles."""
import unittest
from tests.test_d3_loopback import fixture
from tools.soak_dense_release import drive


def spec():
    return {"schema":"cascade.d3.workload.v1","requests":[
      {"id":"cancel","input_ids":[2,3,4],"max_new_tokens":16},
      {"id":"cross","input_ids":list(range(2,23)),"max_new_tokens":8}]}


class D1HTTP(unittest.TestCase):
    def test_real_cpu_service_cancel_refill_and_drain(self):
        events=[]
        out=drive(fixture,spec(),timeout=15,record=events.append)
        self.assertEqual(out["status"],"CPU_LIFECYCLE_ONLY")
        self.assertEqual(out["counters"],dict(submitted=5,finished=4,cancelled=1,
                          failed=0,replacements=1,cross_page=1,mixed_lengths=1))
        self.assertTrue(all(not any(s["ownership"].values()) and s["allocator"] is None for s in out["drains"]))
        self.assertGreater(out["drains"][-1]["kv"]["peak_bytes"],0)
        w=[e for e in events if e["event"]=="warmup_complete"][0]
        self.assertGreaterEqual(w["requests"],w["history_capacity"])
        self.assertEqual(sum(e["event"]=="wave" for e in events),w["waves"]+2)
        for event in [v for v in events if v["event"]=="wave" and v["cut"]]:
            q=event["refill_evidence"];rows=event["requests"]
            victim,survivor,refill=[r[1] for r in rows]
            self.assertEqual(q["victim"],victim);self.assertEqual(q["replacement"],refill)
            for key in ("survivors_at_cancel","survivors_at_submission","survivors_at_admission","survivors_in_same_work_item"):
                self.assertEqual(q[key],[survivor])
            self.assertEqual(set(q["same_work_item"]),{survivor,refill})
            self.assertEqual(len(q["row_positions"]),2)
