"""Compare completed cold Dense decode receipts from one fixed loaded runtime."""
def check_dense_sharing(serial, packed):
    owners = tuple(packed["request_ids"])
    if len(owners) < 2 or tuple(r["request_ids"][0] for r in serial if len(r["request_ids"]) == 1) != owners or len(serial) != len(owners):
        raise ValueError("need independent singleton rows for exactly the packed request owners")
    sigkeys = ("runtime_instance","device","store_generation","resident_units","store_mode","scope")
    if not packed["runtime_instance"] or packed["scope"] != "streamed_transformer_units_only":
        raise ValueError("missing fixed runtime and transfer scope")
    for r in (*serial,packed):
        if (r["phase"] != "decode" or any(r[k]!=packed[k] for k in sigkeys) or
                not r["entries"] or len(r["entries"]) != r["expected_units"] or
                r["actual_units"] != r["expected_units"]):
            raise ValueError("scope, ownership, placement, or plan changed")
    def units(r):
        out={}
        for e in r["entries"]:
            if (e["unit"] in out or not e["shards"] or e["commands"] < 1 or
                    tuple(e["events"])[-1] != "coordinator_drained" or not e["consumers"]):
                raise ValueError("missing/duplicate copied unit or actual consumers")
            for weight, launches in e["consumers"].items():
                if (tuple(i for ids,m in launches for i in ids) != tuple(r["request_ids"])
                        or any(m != len(ids) for ids,m in launches)):
                    raise ValueError("Decode GEMM did not consume every actual request exactly once")
            out[e["unit"]]=(tuple(tuple(s) for s in e["shards"]),e["commands"],
                            e["payload_bytes"],tuple(sorted(e["consumers"])))
        if sum(v[2] for v in out.values())!=r["payload_bytes"] or sum(v[1] for v in out.values())!=r["commands"]:
            raise ValueError("copy deltas do not reconcile")
        return out
    target=units(packed)
    if any(units(r)!=target for r in serial):
        raise ValueError("independent serial copies do not match packed copies")
    return dict(rows=len(owners),planned_streamed_units=len(target),duplicates=0,
                serial_copy_payload_bytes=sum(r["payload_bytes"] for r in serial),
                packed_copy_payload_bytes=packed["payload_bytes"],scope=packed["scope"],
                physical_pcie_bytes=None)
