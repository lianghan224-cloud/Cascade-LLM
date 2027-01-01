"""Local BF16 payload verification, plus an optional completed CLI/HTTP smoke check."""
import argparse
from pathlib import Path
import hashlib
import json
import math

def check(ok,why):
    if not ok:
        raise ValueError(why)

def fields(pairs):
    result=dict(pairs)
    check(len(result)==len(pairs),"duplicate JSON key")
    return result

def load(p):
    return json.loads(p.read_bytes(), object_pairs_hook=fields)

def inventory(directory, records):
    expected=load(directory/"model.safetensors.index.json")["weight_map"]
    names = {x["name"] for x in records["files"]}
    check(expected and len(names) == len(records["files"]) and names == set(expected.values()),
          "unbound oversize shards")
    entries={}
    total=0
    for item in records["files"]:
        path=directory/item["name"]
        check(path.parent==directory and path.resolve().is_relative_to(directory.resolve()),"foreign shard")
        with path.open("rb") as f:
            length=int.from_bytes(f.read(8),"little")
            check(0<length<=64<<20,"invalid header")
            data=f.read(length)
        check(hashlib.sha256(data).hexdigest()==item["header_sha256"],"header drift")
        header=json.loads(data, object_pairs_hook=fields)
        header.pop("__metadata__",None)
        check(len(header)==item["tensors"],"tensor count")
        offset=0
        for name,t in sorted(header.items(),key=lambda pair:pair[1]["data_offsets"][0]):
            check(name not in entries and t["dtype"]=="BF16" and all(type(x) is int and x>0 for x in t["shape"]),
                  "duplicate or non-BF16 tensor")
            start,end=t["data_offsets"]
            check(type(start) is int and type(end) is int and start==offset
                  and end-start==2*math.prod(t["shape"]),"gap, overlap or payload shape")
            entries[name]=path.name
            offset=end
        check(offset==item["payload_bytes"]==path.stat().st_size-length-8,"shard size")
        total+=offset
    check(entries==expected and len(entries)==records["tensors"] and total==records["bytes"],"index mismatch")
    return dict(bytes=total,tensors=len(entries),shards=len(records["files"]))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("result",type=Path)
    p.add_argument("headers",type=Path)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--inventory-only",action="store_true")
    args=p.parse_args()
    report=inventory(args.checkpoint,load(args.headers))
    if args.inventory_only:
        print(json.dumps(dict(report,scope="CPU_HEADERS_ONLY",inference=False)))
        return
    root=args.result
    run=load(root/"run.json")
    cli=load(root/"cli.json")
    http=load(root/"http.json")
    control=load(root/"comparison.json")
    identity=cli["identity"]
    check(run["scope"]==control["scope"]=="SHARED_ENTRY_SMOKE_ONLY" and control["cli_http_equal"]
          and control["qualification"] is False and control["hf_equal"] is None and identity==http["identity"]
          and Path(run["checkpoint"]).resolve()==args.checkpoint.resolve()
          and identity["checkpoint_sha256"]==run["manifest"]["checkpoint_sha256"]
          and identity["profile"]=="native_practical_sdpa" and identity["device"]=="cuda:0"
          and identity["dtype"]=="torch.bfloat16" and not identity["production_admitted"],"wrong installed identity")
    check(len(cli["results"])==len(run["requests"])==1 and cli["results"][0]["status"]=="finished"
          and [r["token_ids"] for r in cli["results"]]==http["rows"]
          and len(http["rows"][0])==run["requests"][0]["sampling"]["max_new_tokens"]>1,"incomplete inference")
    calls=cli["observation"]["actual_attention"]
    check(calls["total_calls"]>0 and not any(calls[k] for k in
          ("fallback_calls","failed_calls","pending_calls","unresolved_error_calls")),"fallback or failed attention")
    from tools.entry_probe import compare_deliveries, verify_installed_monitor
    check(run["allocation"]["uuid"] == run["uuid"] and run["manifest"]["profile"] == identity["profile"]
          and 0 < run["manifest"]["limits"]["host_budget_mib"] <= run["allocation"]["authorization"]["host_memory_mib"],
          "changed service device, profile or host authorization")
    verdict = compare_deliveries(run["requests"],cli["results"],http,None)
    check(all(control[k]==v for k,v in verdict.items()), "changed comparison")
    vram=verify_installed_monitor(root,run["allocation"])
    check(report["bytes"]>vram,"model does not exceed device memory")
    report.update(scope="SHARED_ENTRY_SMOKE_ONLY",gpu_uuid=run["uuid"],card_bytes_from_mib=vram,
                  exceeds_card=True,cli_http_equal=True,inference=True,numerical_qualification=False)
    with (root/"oversize.json").open("x") as f:
        json.dump(report,f,indent=2)
    print(json.dumps(report))
if __name__=="__main__":
    main()
