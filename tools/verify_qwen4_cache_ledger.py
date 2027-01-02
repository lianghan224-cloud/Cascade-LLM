"""Compare recorded executor route-group observations to offline replay, group by group."""
import argparse
import json
from pathlib import Path
from tools.qwen4_cache_replay import replay,validate


def compare(trace,rows,slots):
    t=validate(trace);groups=[];r=replay(t,slots,"global_lru" if slots else "off",group_sink=groups)
    observed=[e for e in rows if e.get("kind")=="route_group"]
    if len(observed)!=len(groups):raise ValueError("missing/extra route groups")
    run={row.get("run_id") for row in observed};req={row.get("request_id") for row in observed}
    if None in run or len(run)!=1 or None in req or len(req)!=1:raise ValueError("mixed/missing run or request")
    for e,w in zip(observed,groups):
        for key in ("step","layer","phase","ordered_unique_expert_ids","hit_expert_ids","miss_expert_ids"):
            if e.get(key)!=w[key]:raise ValueError(f"actual route differs: {w['step']}/{w['layer']} {key}")
        size=t["geometry"]["expert_bytes"];step=t["steps"][w["step"]];q=len(step["layers"][w["layer"]]["ids"])
        if (e["expert_bytes"]!=size or e["logical_expert_bytes"]!=q*t["geometry"]["topk"]*size or
                e["unique_expert_bytes"]!=len(w["ordered_unique_expert_ids"])*size or
                e["hit_bytes"]!=len(w["hit_expert_ids"])*size or e["miss_bytes"]!=len(w["miss_expert_ids"])*size):
            raise ValueError("observed group payload mismatch")
    return dict(groups=len(groups),run_id=next(iter(run)),request_id=next(iter(req)),
                trace_sha256=t["sha256"],hits=r["hits"],misses=r["misses"],cache_slots=slots)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("trace",type=Path);p.add_argument("ledger",type=Path)
    p.add_argument("--slots",type=int,required=True);a=p.parse_args()
    print(json.dumps(compare(json.loads(a.trace.read_text()),[json.loads(l) for l in a.ledger.read_text().splitlines()],a.slots)))

if __name__=="__main__":main()
