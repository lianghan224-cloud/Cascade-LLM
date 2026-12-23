"""Check observed Dense Decode copies against a separately frozen runtime plan."""
from collections import Counter
from .benchmarking import comparison_fingerprint as fingerprint

def require(ok,msg):
    if not ok:raise ValueError(msg)

def natural(x):return type(x) is int and x>=0

def expected(plan):
    require(plan.get("schema")=="cascade.b4.frozen.v1","independently frozen weight plan required")
    p=plan["execution_plan"];ent=plan["entry_identity"]
    require(fingerprint(p)==ent.get("weight_plan_sha256") and plan["device"]==ent.get("device"),
            "different weight plan or device")
    require(plan.get("store_mode") in ("pinned_staging","full_pinned") and natural(plan.get("store_generation"))
            and plan.get("runtime_instance") and natural(p.get("slot_count")) and p["slot_count"]>0,"invalid placement")
    all_units=p["units"];ids=[u["unit_id"] for u in all_units];resident=plan["resident_units"]
    require(len(set(ids))==len(ids) and len(set(resident))==len(resident) and set(resident)<=set(ids),"ambiguous placement")
    out={};seen=set()
    for u in all_units:
        if u["unit_id"] in resident:continue
        names=set();rows=[];consumer=set();stop=0
        for t in u["tensors"]:
            name=t["weight_name"];region=t["storage_region"];off=t["host_offset"];n=t["storage_bytes"];dest=t["device_offset"]
            require(name and region and name not in names and natural(off) and natural(n) and n and natural(dest)
                    and dest>=stop and (u["layer_id"],region,off,n) not in seen,"ambiguous or invalid frozen shard")
            seen.add((u["layer_id"],region,off,n));names.add(name);rows.append((name,region,off,n,dest));stop=dest+n
            if t["backend"]:consumer.add(name)
        require(rows and consumer and natural(u["transfer_bytes"]) and u["transfer_bytes"]>=stop,"invalid planned copy extent")
        staged=plan["store_mode"]=="pinned_staging"
        out[u["unit_id"]]=(rows,consumer,1 if staged else len(rows),u["transfer_bytes"] if staged else sum(s[3] for s in rows))
    require(out,"no streamed weights in this placement")
    return out

def check_dense_sharing(serial,packed,*,plan=None):
    require(plan is not None,"independently frozen weight plan required")
    units=expected(plan);owners=tuple(packed["request_ids"])
    require(len(owners)>=2 and len(set(owners))==len(owners) and all(type(o) is int for o in owners)
            and [tuple(r["request_ids"]) for r in serial]==[(o,) for o in owners],"distinct matched serial owners required")
    used=set()
    for r in (*serial,packed):
        wid=r.get("work_ordinal")
        require(natural(wid) and wid not in used,"missing or duplicated executed work item");used.add(wid)
        require(all(r[k]==plan[k] for k in ("runtime_instance","device","store_generation","store_mode")) and
                list(r["resident_units"])==plan["resident_units"] and r.get("phase")=="decode" and
                r.get("scope")=="streamed_transformer_units_only","changed placement, identity or scope")
        entries=r["entries"];ids=[e["unit"] for e in entries];logical=list(r["request_ids"])
        require(len(ids)==len(set(ids)) and set(ids)==set(units) and r["actual_units"]==r["expected_units"]==len(units),
                "omitted, added or duplicated planned transfer")
        slots={};seqs=set()
        for e in entries:
            key=e["unit"];shards,matrices,n,b=units[key]; d=e.get("proof",{})
            require([tuple(x) for x in e["shards"]]==shards and type(e["commands"]) is int and e["commands"]==n and
                    type(e["payload_bytes"]) is int and e["payload_bytes"]==b,"copy count, shards or payload versus frozen plan")
            if plan["device"]!="cpu":
                require(e.get("source")==dict(kind=plan["store_mode"],source_device="cpu",source_pinned=True,
                        storage_identity_matched=True,piece_count=n,destination_device=plan["device"]),
                        "missing observed host backing or CUDA destination")
            require(set(e["consumers"])==matrices,"missing or unrelated GEMM consumers")
            for launches in e["consumers"].values():
                require([q for rr,m in launches for q in rr]==logical and
                        all(rr and type(m) is int and m==len(rr) for rr,m in launches),"wrong per-weight request ownership")
            slot=e["slot"];require(natural(slot) and slot<plan["execution_plan"]["slot_count"],"invalid slot")
            ready,wait,free=(d.get(k) for k in ("copy_record","compute_wait","compute_record"))
            require(all(natural(x) for x in (ready,wait,free)) and ready<wait<free and d.get("ready_complete") is True
                    and d.get("free_complete") is True and d.get("device")==plan["device"],"incomplete copy/consumer fence")
            fresh={ready,wait,free};reuse=d.get("reuse_wait")
            if slot in slots:
                require(natural(reuse) and slots[slot]<reuse<ready,"unproved slot reuse");fresh.add(reuse)
            else:require(reuse is None,"first slot has unexplained prior owner")
            require(not fresh.intersection(seqs),"reused event order record");seqs.update(fresh);slots[slot]=free
        a=r.get("drain",{})
        require(natural(a.get("wait")) and natural(a.get("sync")) and max(slots.values())<a["wait"]<a["sync"] and
                a.get("waited_last_free") is True,"missing final consumer drain")
        require(r["commands"]==sum(v[2] for v in units.values()) and r["payload_bytes"]==sum(v[3] for v in units.values())
                and r.get("counter_delta")==[1,r["commands"],r["payload_bytes"]],"copy deltas do not reconcile")
    return dict(rows=len(owners),planned_streamed_units=len(units),duplicates=0,serial_copy_payload_bytes=sum(r["payload_bytes"] for r in serial),
                packed_copy_payload_bytes=packed["payload_bytes"],scope=packed["scope"],physical_pcie_bytes=None,
                qualification="offline consistency only; not hardware qualification")
