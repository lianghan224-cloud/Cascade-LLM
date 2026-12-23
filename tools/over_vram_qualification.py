"""Offline, BF16-only specialist gate. A fit workload can still be graded normally."""
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import re
from .d3_observe import digest

def need(ok,msg):
    if not ok:raise ValueError(msg)

def pairs(items):
    out={}
    for k,v in items:
        need(k not in out,"duplicate JSON key");out[k]=v
    return out

def stamp(p):
    s=p.stat();return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)

def weight_inventory(path,*,pinned=None,entry=None):
    """Same frozen file bytes supply both the file digest and exact tensor-region digests."""
    from layer_streaming.benchmarking import comparison_fingerprint
    root=Path(path).resolve(strict=True);ip=root/"model.safetensors.index.json";cp=root/"config.json"
    def snap(p):
        a=stamp(p);raw=p.read_bytes();need(stamp(p)==a,"file changed during read");return raw,a
    cfg,st=snap(cp);stamps={cp:st};frozen={"config.json":sha256(cfg).hexdigest()};mapping={}
    if ip.exists():
        raw,stamps[ip]=snap(ip);frozen[ip.name]=sha256(raw).hexdigest()
        mapping=json.loads(raw,object_pairs_hook=pairs)["weight_map"]
        need(type(mapping) is dict and bool(mapping),"empty weight map")
    names=set(mapping.values()) if mapping else {"model.safetensors"}
    need(all(isinstance(n,str) and Path(n).name==n and n.endswith(".safetensors") for n in names),"invalid shard paths")
    unique=[];seen=set();nbytes=0;shards={};roles={};aliases={}
    for name in sorted(names):
        path=root/name;stamps[path]=stamp(path)
        with path.open("rb") as f:
            span=f.read(8);n=int.from_bytes(span,"little")
            need(len(span)==8 and 2<=n<=min(100_000_000,stamps[path][2]-8),"invalid safetensors header")
            header=f.read(n);h=json.loads(header,object_pairs_hook=pairs);hs=sha256(span+header);end=0
            md=h.pop("__metadata__",{});regions=[]
            need(type(md) is dict,"invalid safetensors metadata")
            # safetensors.save_model names omitted same-storage parameters explicitly in metadata.
            for alias,target in md.items():
                if alias!="format" and isinstance(target,str) and target in h:
                    need(alias not in aliases and alias not in h,"ambiguous declared tied alias")
                    aliases[alias]=target
            for k,v in h.items():
                dims=v["shape"];offset=v["data_offsets"]
                need(k not in seen and (not mapping or mapping.get(k)==name) and v["dtype"]=="BF16"
                     and type(dims) is list and all(type(x) is int and x>0 for x in dims)
                     and type(offset) is list and len(offset)==2 and all(type(x) is int and x>=0 for x in offset)
                     and offset[1]-offset[0]==2*prod(dims),"unbound/unsupported checkpoint tensor")
                seen.add(k);regions.append((*offset,dims,k))
            for lo,hi,dims,k in sorted(regions):
                need(lo==end,"invalid tensor region overlap/gap");end=hi;th=sha256();left=hi-lo
                while left:
                    b=f.read(min(left,4<<20));need(bool(b),"truncated tensor payload")
                    th.update(b);hs.update(b);left-=len(b)
                roles[k]=[th.hexdigest(),"torch.bfloat16",dims];unique.append(roles[k]);nbytes+=hi-lo
            need(not f.read(1) and stamp(path)==stamps[path],"unused or changed shard bytes")
            shards[name]=hs.hexdigest()
    frozen.update(shards)
    need(unique and (not mapping or seen==set(mapping)) and all(stamp(p)==s for p,s in stamps.items())
         and (ip in stamps or not ip.exists()),"changed/missing index or weights")
    need(pinned is not None or entry is not None,"no frozen checkpoint identity")
    if pinned is not None:need(frozen==pinned,"checkpoint file SHA differs from frozen D2 identity")
    if entry is not None:
        need(comparison_fingerprint({"weight_map":mapping,"shards":shards})==entry.get("weights_sha256")
             and frozen["config.json"]==entry.get("model_config_sha256"),"checkpoint differs from actual D3 entry")
    groups={k:[k] for k in roles}
    for a,k in aliases.items():
        need(a not in roles and k in roles,"ambiguous checkpoint alias")
        groups[k].append(a)
    names=sorted((n,min(g),*roles[k]) for k,g in groups.items() for n in g)
    return dict(named_bindings_sha256=digest(names),role_payload_sha256=digest([[n,*t] for n,_,*t in names]),
                roles=len(names),declared_aliases=aliases,payload_bytes=nbytes,tensors=len(unique),payload_multiset_sha256=digest(sorted(unique)),
                frozen_files_sha256=digest(frozen))

def assess(inv,loaded,card,uuid,*,qualified):
    pos=lambda x:type(x) is int and x>0
    need(isinstance(uuid,str) and re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}",uuid)
         and isinstance(card,dict) and card.get("uuid")==uuid
         and card.get("physical_source")=="NVML whole device total bytes; UUID cross-checked with nvidia-smi"
         and pos(card.get("physical_vram_bytes")) and pos(card.get("nvidia_smi_mib"))
         and abs(card["physical_vram_bytes"]-(card["nvidia_smi_mib"]<<20))<=(1<<20),
         "independent physical whole-card capacity/UUID required")
    need(loaded.get("method")=="actual_loaded_cpu_tensors_sha256" and pos(inv.get("payload_bytes"))
         and loaded.get("unique_weight_bytes")==inv["payload_bytes"] and loaded.get("dtype_bytes")=={"torch.bfloat16":inv["payload_bytes"]}
         and loaded.get("logical_tensors")==inv.get("roles") and inv.get("roles",0)>0
         and loaded.get("logical_content_sha256")==inv.get("role_payload_sha256")
         and loaded.get("binding_content_sha256")==inv.get("named_bindings_sha256")
         and re.fullmatch("[0-9a-f]{64}",str(inv.get("named_bindings_sha256")))
         and loaded.get("unique_tensors")==inv.get("tensors") and inv.get("tensors",0)>0
         and re.fullmatch("[0-9a-f]{64}",str(inv.get("payload_multiset_sha256")))
         and loaded.get("unique_payload_multiset_sha256")==inv["payload_multiset_sha256"],"disk/actual loaded tensor evidence mismatch")
    exceeded=inv["payload_bytes"]>card["physical_vram_bytes"]
    need(exceeded==(inv["payload_bytes"]>(card["nvidia_smi_mib"]<<20)),
         "independent card capacities straddle over-VRAM boundary")
    return {"status":"PASS_THIS_SCOPE" if exceeded and qualified else "NOT_OVER_VRAM" if not exceeded else "FAILED_QUALIFICATION",
            "claim":bool(exceeded and qualified),"physical_vram_bytes":card["physical_vram_bytes"],"card_uuid":uuid,
            "resident_or_compressed_file_sizes_not_used":True,"inventory":inv}
