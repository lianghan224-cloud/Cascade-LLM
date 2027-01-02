"""Keep original Kineto events for each selected R6 region, including driver launches."""
import math
from . import practical_kineto as k
from .practical_device import require

# Pinned separately from the actor. Offline event parsing needs no Torch import.
MARK = "cascade.r6."


def _region(e):
    return e["cat"]=="user_annotation" and e["name"].startswith(MARK)


def _launch(e):
    return k._launch(e) or (e["cat"] in k.RUNTIME and
            e["name"].startswith(("cudaLaunchCooperativeKernel","cuLaunchCooperativeKernel")))


def select(raw):
    events=[e for e in raw["traceEvents"] if e.get("ph")=="X" and "cat" in e]
    marks=[e for e in events if _region(e)]
    if not marks:
        return []
    idx=k._Intervals(marks)
    launches=[e for e in events if _launch(e) and idx.find(e) is not None]
    correlations={k._corr(e) for e in launches}
    matrix=[e for e in events if e["cat"]=="cpu_op" and e["name"]=="aten::mm" and idx.find(e) is not None]
    return marks+matrix+launches+[e for e in events if e["cat"]=="kernel" and k._corr(e) in correlations]


def replay(trace, step, pid):
    events=trace.get("r6",[])
    rows=step.get("fusions",[])
    if not rows:
        require(not events,"unclaimed fusion events")
        return []
    markers=k._Intervals(e for e in events if _region(e))
    parents=[e for e in trace["segment"]["traceEvents"] if e["name"]==k.STEP+str(step["tick"])]
    require(len(parents)==1 and len(markers.rows)==len(rows),"missing fusion markers")
    parent=parents[0]
    leaves=[[] for _ in rows]
    launches, gpu={},{}
    mm=[[] for _ in rows]
    occupied={k._corr(e) for e in trace["segment"]["traceEvents"]
              if e["cat"] in k.RUNTIME or e["cat"] in ("kernel","gpu_memcpy")}
    for e in events:
        require(e.get("ph")=="X","incomplete fusion trace")
        if _region(e):
            k._host(e,pid)
            require(k._inside(parent,e),"unbound fusion range")
        elif e["cat"]=="cpu_op" and e["name"]=="aten::mm":
            k._host(e,pid)
            index=markers.find(e)
            require(index is not None,"unbound matrix operand")
            mm[index].append(e)
        elif _launch(e):
            k._host(e,pid)
            i=markers.find(e)
            require(i is not None and k._corr(e) not in launches,"invalid fusion launch")
            launches[k._corr(e)]=(i,e)
        else:
            require(e["cat"]=="kernel" and k._corr(e) not in gpu,"unexpected or repeated activity")
            gpu[k._corr(e)]=e
    require(occupied.isdisjoint(launches),"reused SDPA or H2D correlation")
    require(launches.keys()==gpu.keys(),"unmatched CUPTI fusion launch")
    for c,(i,launch) in sorted(launches.items(),key=lambda x:x[1][1]["ts"]):
        require(k._end(gpu[c])<=k._end(parent)+5,"fusion outlasted completed work item")
        leaves[i].append(k._gpu(gpu[c],launch))
    result=[]
    for marker,row,kernels,matrix in zip(markers.rows,rows,leaves,mm,strict=True):
        tag=MARK+row["name"]+"."+("head" if row["layer"] is None else str(row["layer"]))
        require(marker["name"]==tag and kernels,"wrong operation, layer or missing device activity")
        info=row["detail"]
        op=row["operation"]
        if op=="linear":
            entries=[e for e in trace["linear"] if k._inside(marker,e)]
            require(len(entries)==1 and k._shapes(entries[0],2)==[v["shape"] for v in row["inputs"]],
                    "projection has no exact ATen parent")
            x,w=[v["shape"] for v in row["inputs"]]
            require(len(matrix)==1 and k._inside(entries[0],matrix[0])
                    and k._shapes(matrix[0],2)==[[math.prod(x[:-1]),x[-1]],[w[1],w[0]]]
                    and w[1]==x[-1],"missing or mismatched aten::mm")
            require(all(k._inside(matrix[0],launch) for i,launch in launches.values()
                        if markers.rows[i] is marker),"kernel outside physical projection")
            # Reject unknown kernels until a new cuBLAS implementation is explicitly identified.
            primary=0
            for entry in kernels:
                symbol=entry["name"].lower()
                if any(key in symbol for key in ("splitk_reduction","reduce_kernel","splitk_reducer")):
                    continue
                require(any(key in symbol for key in ("gemm","gemv","matmul")),
                        "unrecognized CUDA matrix kernel")
                primary+=1
            require(primary==1,"missing or duplicated CUDA matrix multiply")
        else:
            require(not matrix,"unexpected separate matrix multiply")
            expected=(info["identity"]["name"] if row["name"]=="rope_kv" else
                      info["identity"]["symbols"][0] if op=="norm_projection" else info["kernel"])
            require(len(kernels)==1 and kernels[0]["name"]==expected,"missing physical fusion kernel")
            if op=="norm_projection":
                require("CooperativeKernel" in launches[kernels[0]["correlation"]][1]["name"],
                        "unbound cooperative projection")
        result.append(dict(operation=op,layer=row["layer"],name=row["name"],kernels=kernels,
                           kernel_us=sum(o["us"] for o in kernels),host_us=marker["dur"]))
    return result
