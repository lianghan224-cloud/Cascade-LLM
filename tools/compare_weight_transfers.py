"""Offline B4 comparison; only treats copy payload as payload (not measured bus traffic)."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from layer_streaming.transfer_compare import check_dense_sharing


def compare(panel):
    # Every serial run is an independent execution of its matching packed row.
    # Reject different prompt / decode prefixes (not just same generation length).
    serial=[];packed=panel["packed"];ref_ids=list(packed["request_ids"])
    if not packed.get("starts") or len(ref_ids)!=len(packed["starts"]): raise ValueError("missing packed starts")
    arms=panel["serial"]
    if len(arms)!=len(ref_ids): raise ValueError("serial row count")
    for i,arm in enumerate(arms):
        r=arm["receipt"]
        if len(r["request_ids"])!=1 or r["starts"]!=[packed["starts"][i]]: raise ValueError("unmatched decode position")
        a=arm["prefix"];b=panel["packed_prefixes"][i]
        if not a or len(a)!=r["starts"][0]+1 or a!=b or not all(type(t) is int and t>=0 for t in a):
            raise ValueError("unmatched decode prefix")
        # Original list is preserved on disk. Map the server-assigned ID only
        # after verifying its entire token prefix and absolute position.
        from copy import deepcopy
        c=deepcopy(r); old=c["request_ids"][0];c["request_ids"]=[ref_ids[i]]
        for e in c["entries"]:
            for launches in e["consumers"].values():
                for j,(ids,rows) in enumerate(launches):
                    if ids!=[old]: raise ValueError("serial owner differs from its receipt")
                    launches[j]=([ref_ids[i]],rows)
        serial.append(c)
    return check_dense_sharing(serial,packed)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("panel");p.add_argument("--out",required=True)
    args=p.parse_args()
    data=compare(json.loads(Path(args.panel).read_text()))
    with open(args.out,"x") as dst: json.dump(data,dst,indent=2)
