"""Bind the existing suite to rank-local metadata without querying a GPU."""
import argparse
import json
from pathlib import Path
import shutil

from .practical_device import limits as device_limits, require
from .practical_launch import digest, load, save
from .t07_scenes import CASES, ROLES, prepare
from .t07_selection import ARMS, FUSIONS, POLICY, digest as fingerprint
from .t08_lease import SHAPES
from .t08_controls import (ComputePolicy, DIAGNOSTIC_FLAGS, POLICY_GROUPS as _POLICY_GROUPS,
                           launch_options, policy_receipt)

MIB = 1 << 20
GIB = 1 << 30


def ordinary_controls(work):
    """Neither a lease nor an uninstrumented timing run enables experimental math."""
    options = launch_options(work)
    reason = "experimental policies are diagnostic only"
    try:
        policy = ComputePolicy.parse(options)
    except ValueError as error:
        raise ValueError(f"{reason} ({error})") from error
    require(not policy.active, reason)


def _byte_total(budget, total, fields):
    values = [budget.get(k) for k in fields]
    require(type(budget.get(total)) is int and all(type(n) is int and n >= 0 for n in values)
            and sum(values) == budget[total], "invalid byte accounting for " + total)
    return budget[total]


def _allocation_id(key):
    # Do not merge independent spans via Python's True == 1 == 1.0.
    if type(key) is tuple:
        return bool(key) and all(_allocation_id(part) for part in key)
    return type(key) is int or (type(key) in (str, bytes) and bool(key))


def envelope(budgets, *, shared=(), evidence=0, large=False, offload=False, local=False, control_bytes=0):
    """One item per simultaneously live rank. Sharing requires the same backing and span."""
    require(budgets and type(evidence) is int and evidence >= 0
            and all(type(flag) is bool for flag in (large, offload, local)), "invalid deployment")
    pages = {}
    for identity, size in shared:
        require(identity and _allocation_id(identity) and type(size) is int and size > 0
                and pages.setdefault(identity,size)==size,
                "conflicting shared allocation")
    private = locked = 0
    gpu = []
    for b in budgets:
        require(isinstance(b, dict), "invalid rank byte budget")
        private += _byte_total(b, "host_total_bytes", ("host_pageable_bytes","host_pinned_bytes",
                                                       "host_load_temp_bytes"))
        preparation = b.get("host_preparation_bytes", 0)
        require(type(preparation) is int and preparation >= 0, "invalid host preparation reserve")
        private += preparation
        locked += b["host_pinned_bytes"]
        total = _byte_total(b, "gpu_total_bytes", ("gpu_weight_bytes","gpu_kv_bytes","gpu_activation_bytes",
                    "gpu_attention_workspace_bytes","gpu_safety_margin_bytes","gpu_inflight_bytes",
                    "gpu_communication_bytes"))
        require(min(b["gpu_weight_bytes"],b["gpu_kv_bytes"])>0, "rank device accounting mismatch")
        # Compact callers may provide only the seven charged components.
        # A detailed placement must also reconcile its nested weight budget.
        detail = ("gpu_resident_bytes","gpu_transfer_slots_bytes","gpu_workspace_bytes")
        if any(k in b for k in detail):
            _byte_total(b, "gpu_weight_bytes", detail)
        for key in ("resident_matrix_bytes","streamed_matrix_bytes_per_pass"):
            require(key not in b or type(b[key]) is int and b[key] >= 0, "invalid placement bytes")
        gpu.append(total)
    # Distinct interpreters, control queues, staging and library overhead.
    require(type(control_bytes) is int and control_bytes>=0,"invalid control storage")
    live = private + control_bytes + sum(pages.values()) + (4*len(budgets)+4)*GIB
    needed = max(live,(168 if large else 36)*GIB,(200*GIB+1 if offload else 0))
    return dict(private_bytes=private,control_bytes=control_bytes,shared_bytes=sum(pages.values()),locked_subset=locked,
                capacity=max(needed,(192 if large else 48)*GIB),available=needed,
                memlock=max(locked,(8 if large else 2)*GIB), cpu=max(4,2*len(budgets)),
                disk_exclusive=max((76 if large else 64)*GIB,2*evidence+GIB),
                device_bytes=[sum(gpu)] if local else gpu,qualification=False)


def admit(need, observed, disk, cards, grant):
    require(min(observed["capacity"],grant)>=need["capacity"] and observed["available"]>=need["available"]
            and (observed["memlock"] is None or observed["memlock"]>=need["memlock"])
            and observed["cpu"]>=need["cpu"] and disk>need["disk_exclusive"],"whole-host budget exceeded")
    require(len(cards)==len(need["device_bytes"]) and all(a<=b for a,b in zip(need["device_bytes"],cards)),
            "rank-local capacity exceeded")


def workload(case, role):
    from .t06_gemm_proof import _schedule
    require(role in ROLES, "unknown trajectory")
    serial = role in ("serial","serial2")
    requests, actions = [], {}
    # Stable input IDs are retained separately from the scheduler's int handles.
    specs = case["requests"]
    require(len({r["id"] for r in specs}) == len(specs)>0,"duplicate input owner")
    for i,r in enumerate(specs,1):
        item = dict(id=i,prompt=r["prompt_ids"],max_new_tokens=1+len(r["forced_ids"]),
                    at=0 if serial else r.get("admit_tick",0),eos_token_ids=[])
        if not role.startswith("free"):
            item["forced_ids"]=r["forced_ids"]
        if "cancel_tick" in r and not serial:
            actions.setdefault(r["cancel_tick"],[]).append(i)
        requests.append(item)
    limits = case["limits"]
    ticks = _schedule(case,role)
    return dict(requests=requests,actions=[dict(at=t,cancel=actions[t]) for t in sorted(actions)],
                diagnostic=not role.endswith("-ordinary"),max_active=1 if serial else limits["max_active"],
                max_batch_size=1 if serial else limits["max_batch_requests"],
                max_work_item_tokens=limits["prefill_chunk_tokens"] if serial else limits["max_batch_tokens"],
                capture_logits=True,observe=True,
                **{k:limits[k] for k in ("page_count","page_size","max_context_tokens","prefill_chunk_tokens")}), dict(
                ids=[r["id"] for r in specs],ticks=len(ticks),schedule=fingerprint([vars(t) for t in ticks]),
                widths=[len(t.owners) for t in ticks],projections=[sum(t.outputs) for t in ticks],
                delivered=[len(t.selected) for t in ticks])


def queue_bytes(work):
    from layer_streaming.pipeline_wire import control_storage
    stages=len(work["layer_counts"])
    if stages==1 or work.get("local"):
        return 0
    return sum(control_storage(stages,work["max_active"],work["max_inflight"],
                               work["max_batch_size"],work["top_k"]))


def placement(checkpoint, work):
    from layer_streaming.pipeline_rank import plan_pipeline_rank
    from .t08_protocol import logical_devices
    from .t08_worker import _rank_options
    keys = ("page_size","page_count","max_active","max_batch_size","max_work_item_tokens",
            "prefill_chunk_tokens","max_context_tokens","top_k","max_inflight")
    opts = {k:work[k] for k in keys}
    device=work.get("device","cuda")
    # A planning call may predate serialized rank budgets. Preserve the
    # tuple spelling there only. Do not let a later rank replace a control.
    require(device in ("cuda","cpu") and type(work.get("options")) is dict, "invalid rank placement")
    bound = dict(work, device=device)
    if "rank_options" in bound:
        require(type(bound["rank_options"]) in (list,tuple), "invalid rank budgets")
        bound["rank_options"] = list(bound["rank_options"])
    topo = tuple(zip(logical_devices(bound), bound["layer_counts"], strict=True))
    require(topo, "empty rank placement")
    rows = []
    for i in range(len(topo)):
        item = plan_pipeline_rank(checkpoint,topo,i,device="cpu" if device=="cpu" else "cuda:0",**opts,
                                  **_rank_options(bound,i))
        b = item.budget.as_dict() if item.budget is not None else dict(
            host_weight_bytes=item.rank.host_weight_bytes,storage="cpu_resident")
        if item.preparation is not None and item.preparation.host_reserve_bytes:
            b["host_preparation_bytes"] = item.preparation.host_reserve_bytes
        rows.append(dict(rank=i,begin=item.rank.layer_start,end=item.rank.layer_stop,
                         weight_roles=fingerprint(list(item.rank.weight_names)),budget=b,
                         fusion_sites=item.fusion_sites()))
    return rows


def residency(layers, prefix=0, ids=None):
    """Return the global layer set and its unique spelling in a worker plan."""
    # Keep the metadata-only profile and review commands Torch-free. The rank
    # planner independently validates the canonical input and its ownership.
    require(type(layers) is int and layers > 0 and type(prefix) is int and 0 <= prefix <= layers,
            "invalid global resident prefix")
    require(ids is None or (prefix == 0 and type(ids) in (list, tuple) and
            all(type(i) is int and 0 <= i < layers for i in ids) and len(set(ids)) == len(ids)),
            "ambiguous, repeated or out-of-range resident layers")
    selected = tuple(range(prefix)) if ids is None else tuple(sorted(ids))
    if selected == tuple(range(len(selected))):
        return selected, dict(resident_prefix_layers=len(selected))
    return selected, dict(resident_prefix_layers=0, resident_layer_ids=list(selected))


def controls(arm, fusions, depth, prefix, workspace, large=False):
    require(arm in ARMS and depth in (0,2) and type(depth) is int and
            tuple(fusions)==tuple(n for n in FUSIONS if n in fusions) and
            (not fusions or arm=="D") and (large or prefix==0),"unapproved compute controls")
    linear,attn = ARMS[arm]
    return dict(dense_compute_mode=linear if linear!='requestwise' else None,requestwise_linear=linear=="requestwise",
                attention_mode=attn,fusions=list(fusions),prefetch_depth=depth,slots=2,
                **ComputePolicy().flags(),
                resident_prefix_layers=prefix,communication_bytes=GIB,
                gpu_weight_budget_bytes=(36 if large else 4)*GIB,
                pinned_budget_bytes=(4 if large else 1)*GIB,host_budget_bytes=(160 if large else 100)*GIB,
                safety_margin_bytes=(4 if large else 2)*GIB,workspace_mib=workspace)


RANK_BUDGETS = ("gpu_free_bytes", "gpu_weight_budget_bytes", "pinned_budget_bytes", "host_budget_bytes",
                "communication_bytes", "safety_margin_bytes")


def rank_budgets(overrides, count):
    """Validate every logical rank, even if this process owns only one."""
    require(type(overrides) is list and len(overrides) == count and all(type(r) is dict for r in overrides),
            "rank budgets must follow topology order")
    for row in overrides:
        require(set(row) <= set(RANK_BUDGETS), "rank overrides may only specialize local resource budgets")
        require(all(type(n) is int and n >= (0 if k in ("communication_bytes", "safety_margin_bytes") else 1)
                    for k, n in row.items()), "invalid per-rank byte limit")
    return overrides


def evaluation_width(config):
    """T08 scores the full Top10. Product sampling has its own k contract."""
    width = 10
    vocab = config["vocab_size"]
    require(type(vocab) is int and vocab >= width, "Top10 evaluation requires vocabulary size >= 10")
    return width


def reference_floor(profile, manifest):
    """Policy floor. The actor's own placement can independently require more."""
    declared = profile.get("reference_bytes", 0)
    require(type(declared) is int and ("reference_bytes" not in profile or declared > 0),
            "invalid reference reservation")
    if profile.get("large", False):
        return max(declared, 16 * GIB)
    if manifest is None:
        return declared
    return max(declared, sum(f["bytes"] for f in manifest["files"].values()) + 8 * GIB)


def budget_policy(profile, manifest=None):
    """Compare configured resources, not arm-specific derived workspace demand.

    gpu_free_bytes=None denotes an absent cap, resolved only at live binding.
    A numeric cap is not interchangeable with measured free device memory.
    """
    workspace = profile.get("workspace_mib", 512)
    large = profile.get("large", False)
    require(type(workspace) is int and workspace > 0 and type(large) is bool, "invalid workspace or tier")
    policy = controls(profile["arm"], profile["fusions"], profile["depth"], 0, workspace, large)
    count = len(profile["layer_counts"])
    ranks = rank_budgets(profile.get("rank_options", [{} for _ in range(count)]), count)
    base = {k: policy.get(k) for k in RANK_BUDGETS}
    return dict(workspace_mib=workspace, large=large, reference_floor=reference_floor(profile, manifest),
                ranks=[dict(base, **row) for row in ranks])


def enrolled_flags(options):
    """A generated plan can predate controls, never omit an interior field."""
    ComputePolicy.parse(options)
    fields = frozenset(options).intersection(DIAGNOSTIC_FLAGS)
    missing = False
    for group in _POLICY_GROUPS:
        if fields.isdisjoint(group):
            missing = True
        else:
            require(not missing and fields.issuperset(group), "incomplete archived policy generation")
    return fields


def check_policies(opened, options, *, legacy):
    """Bind the complete observed execution policy, including explicit False."""
    policy_receipt(opened, active=ComputePolicy.parse(options).active, opening=True)
    last = max((i for i,group in enumerate(_POLICY_GROUPS)
                if any(k in opened or k in options for k in group)), default=-1 if legacy else 0)
    for group in _POLICY_GROUPS[:last+1]:
        for key in group:
            expected = options.get(key, False)
            require(type(expected) is bool and opened.get(key) is expected,
                    f"rank policy {key} missing or different from plan")


def cohorts(source, lanes):
    """Replicate a declared stream into independent generations, outside fixed scene counts."""
    from .release_d2_evidence import case_check
    requests=case_check(source)
    require(type(lanes) is int and lanes>=2 and len(requests)>=2,"need independent cohort members")
    limits=source["limits"]
    active=limits["max_active"]*lanes
    rows=[dict(r,id=f"{i}/{r['id']}") for i in range(lanes) for r in requests]
    result=dict(source,case_id="cohorts-v1/"+source["case_id"],panel="boundary",requests=rows,
                limits=dict(limits,max_active=active,page_count=limits["page_count"]*lanes))
    case_check(result)
    return result


def partition(n, count, explicit=None):
    require(type(n) is int and type(count) is int and 1<=count<=n,"bad cuts")
    if explicit is None:
        return [n//count+int(i<n%count) for i in range(count)]
    require(isinstance(explicit,(list,tuple)) and len(explicit)==count,"bad cuts")
    cuts = list(explicit)
    require(all(type(k) is int and k>0 for k in cuts) and sum(cuts)==n,"bad cuts")
    return cuts


def bind(panel, role, mode, arm, fusions, depth, lanes, cuts=None):
    from .t06_gemm_proof import plan_for_case
    entry,case = (load(panel/f) for f in ("entry.json","case.json"))
    root = Path(entry["checkpoint"])
    cfg = load(root/"config.json")
    width = evaluation_width(cfg)
    work,oracle = workload(case,role)
    entry["limits"]["prefetch_depth"]=depth
    plan = plan_for_case(entry,case,role=role)
    require(fingerprint([vars(t) for t in plan.steps])==oracle["schedule"] and
            (plan.mode,plan.attention)==ARMS[arm] and plan.fusions==tuple(fusions),"role or arm mismatch")
    counts=partition(cfg["num_hidden_layers"], SHAPES[mode][1], cuts)
    work.update(checkpoint=str(root),layer_counts=counts,device="cuda",capture_activations=True,
                top_k=width,max_inflight=lanes,timeout_seconds=180,
                options=controls(arm,fusions,depth,0,entry["native"]["workspace_mib"]))
    return work,oracle


def plan_case(panel, role, mode, arm, fusions, depth, lanes, seconds, cuts=None, cache=None):
    work, oracle = bind(panel,role,mode,arm,fusions,depth,lanes,cuts)
    key = fingerprint({k:v for k,v in work.items() if k not in ("requests","actions")})
    if cache is None:
        cache = {}
    if key not in cache:
        cache[key] = placement(work["checkpoint"],work)
    ranks=cache[key]
    cfg=load(Path(work["checkpoint"])/"config.json")
    tokens=sum(len(r["prompt"])+r["max_new_tokens"]-1 for r in work["requests"])
    evidence=4*sum(oracle["projections"])*cfg["vocab_size"]+4*tokens*cfg["hidden_size"]*(len(ranks)-1)
    host=envelope([r["budget"] for r in ranks],evidence=evidence,control_bytes=queue_bytes(work))
    return dict(schema="t08.job.v1",mode=mode,arm=arm,role=role,seconds=seconds,
                work=work,expected=oracle,precision=POLICY,ranks=ranks,resources=host,
                inputs={k:digest(panel/k) for k in ("case.json","entry.json","contract.json")},
                qualification=False)


def large_controls(checkpoint, prefix, split, *, depth=2, cuts=None, output_tokens=None,
                   width=None, lanes=None, resident_layer_ids=None):
    from .l40s_large import INPUT, OUTPUT
    cfg=load(checkpoint/"config.json")
    top_k=evaluation_width(cfg)
    length=output_tokens if output_tokens is not None else OUTPUT
    require(type(length) is int and length>0 and INPUT+length<=cfg["max_position_embeddings"],"invalid output span")
    require(type(split) is int and split>=2,"require independent multi-request microbatches")
    active=split*2 if width is None else width
    depth_limit=split if lanes is None else lanes
    stages=2 if cuts is None else len(cuts)
    require(type(active) is int and active>=split and stages>=2 and type(depth_limit) is int
            and 2<=depth_limit<=split,"invalid request, stage or in-flight count")
    selected,policy=residency(cfg["num_hidden_layers"],prefix,resident_layer_ids)
    cards=[]
    for name,nrank,batches,inflight in (("single-natural",1,1,1),("pp-natural",stages,1,1),
                                    ("pp-split",stages,split,1),("pp-pipeline",stages,split,depth_limit)):
        size=(active+batches-1)//batches
        base,extra=divmod(active,batches)
        work=dict(layer_counts=partition(cfg["num_hidden_layers"],nrank,cuts if nrank>1 else None),
                  page_size=16,page_count=active*((INPUT+length+15)//16),max_active=active,
                  cohort_sizes=[base+int(i<extra) for i in range(batches)],
                  max_batch_size=size,max_work_item_tokens=INPUT*size,prefill_chunk_tokens=INPUT,
                  max_context_tokens=INPUT+length,top_k=top_k,max_inflight=inflight,
                  options=controls("D",[],depth,0,512,large=True))
        work["options"].update(policy)
        rows=placement(checkpoint,work)
        budget=[r["budget"] for r in rows]
        payload=[b["streamed_matrix_bytes_per_pass"] for b in budget]
        resident=[i for b in budget for i in b["resident_layer_ids"]]
        require(tuple(resident)==selected,"global residency duplicated or incomplete")
        cards.append(dict(control=name,work=work,ranks=rows,per_pass=payload,
                     matrix_bytes_per_round=batches*sum(payload),microbatches=batches,output_tokens=length,
                     resources=envelope(budget,large=True,offload=True,control_bytes=queue_bytes(work))))
    return dict(scope="planning_only",physical_pcie_bytes=None,controls=cards)


def check_host(plan, lease, path):
    from .l40s_rental import host_resources
    budget=device_limits(lease["limits"])
    reserve=budget["min_free_mib"]
    start=budget["min_start_free_mib"]
    admit(plan["resources"],host_resources(),shutil.disk_usage(path).free,
          [(start-reserve)*MIB]*len(plan["resources"]["device_bytes"]),lease["authorization"]["host_memory_mib"]*MIB)


def main():
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("action",choices=("matrix","plan","run","large"))
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--mode",choices=SHAPES,required=True)
    parser.add_argument("--arm",choices=ARMS,required=True)
    parser.add_argument("--fusion",nargs="+",default=[])
    parser.add_argument("--depth",type=int,choices=(0,2),default=2)
    parser.add_argument("--lanes",type=int)
    parser.add_argument("--joint",action="store_true",help="independent multi-request pipeline probe")
    parser.add_argument("--layers",type=int,nargs="+")
    parser.add_argument("--model")
    parser.add_argument("--scene")
    parser.add_argument("--role",choices=ROLES)
    parser.add_argument("--seconds",type=int,default=5400)
    parser.add_argument("--permit",type=Path)
    parser.add_argument("--kit",type=Path)
    parser.add_argument("--hf",action="store_true",help="separate resident HF actor on the designated single card")
    parser.add_argument("--loopback",action="store_true",help="separate local delivery probe, outside numerical denominator")
    parser.add_argument("--prefix",type=int,default=0)
    args=parser.parse_args()
    require(args.action=="large" or args.prefix==0,"this 8B archive requires zero resident layers")
    args.lanes=args.lanes if args.lanes is not None else (2 if args.joint or args.action=="large" else 1)
    require((args.action=="large" or (args.joint and args.lanes>=2) or (not args.joint and args.lanes==1)),
            "preserve formal scheduler ticks; use --joint for additional in-flight work")
    require(args.lanes>0 and args.seconds>600 and not args.out.exists(),"invalid budget or reused output")
    if args.action=="large":
        require(args.arm=="D" and not args.fusion and args.mode=="dual-pp","large planning controls")
        from .t08_protocol import PERFORMANCE
        trials=large_controls(args.root,args.prefix,args.lanes,depth=args.depth,cuts=args.layers)
        trials["long_output"]=large_controls(args.root,args.prefix,args.lanes,depth=args.depth,
                              cuts=args.layers,output_tokens=PERFORMANCE["output_tokens"])
        trials["protocol"]=PERFORMANCE
        return save(args.out,trials)
    require(not args.joint or args.action in ("plan","run"),
            "joint workloads are a separate study")
    require(not args.loopback,"use t08_campaign with performance=true and verified free-ordinary outputs")
    require(not args.loopback or (not args.joint and not args.hf and args.action in ("plan","run")
            and args.role=="free-ordinary" and args.scene=="wide5"),"use dedicated ordinary loopback workload")
    require(not args.hf or (args.action in ("plan","run") and SHAPES[args.mode][1]==1),
            "reference requires independent single-device allocation")
    require(args.action!="run" or (args.kit and args.permit), "live execution requires frozen kit and permit")
    proof=None
    if args.kit is not None:
        from .t08_deployment import attest
        require(args.action in ("plan","run") and (args.model,args.scene) in CASES,"one attested workload required")
        proof=attest(args.root,args.kit,args.model,live=args.action=="run")
    suite=args.root/"suite-sm89"
    args.out.mkdir(mode=0o700,parents=True)
    bound=args.out/"suite"
    suite_pin=prepare(suite,digest(suite/"inputs.json"),bound,args.arm,args.fusion)
    cases=CASES if args.action=="matrix" else ((args.model,args.scene),)
    roles=ROLES if args.action=="matrix" else (args.role,)
    plans={}
    cache={}
    for m,s in cases:
        require((m,s) in CASES,"unknown case")
        for role in roles:
            plan=plan_case(bound/m/s, role, args.mode,args.arm,args.fusion,args.depth,
                           args.lanes,args.seconds,args.layers,cache)
            plan.update(suite=suite_pin,model=m,scene=s)
            if args.joint:
                source=load(bound/m/s/"case.json")
                case=cohorts(source,args.lanes)
                body,oracle=workload(case,role)
                work=plan["work"]
                work.update(body)
                plan.update(case=case,joint=True,expected=oracle,
                            inputs=dict(plan["inputs"],case=fingerprint(case)))
                plan["ranks"]=placement(work["checkpoint"],work)
                plan["resources"]=envelope([r["budget"] for r in plan["ranks"]],
                            evidence=GIB,control_bytes=queue_bytes(work))
            if proof:
                require(plan["work"]["checkpoint"]==proof["checkpoint"],"different pinned checkpoint")
                plan["installation"]=proof
            if args.hf:
                from .t08_model import prepare as prepare_model
                plan["reference_manifest"]=prepare_model(Path(plan["work"]["checkpoint"]))
                plan["reference_sha256"]=fingerprint(plan["reference_manifest"])
                plan["reference_case"]=plan.get("case",load(bound/m/s/"case.json"))
                plan["resources"]["device_bytes"]=[max(plan["resources"]["device_bytes"][0],32*GIB)]
            plans[f"{m}/{s}/{role}"]=plan
    total=sum(len(p["work"]["requests"]) for p in plans.values())//len(roles)
    save(args.out/"plans.json",dict(cases=len(cases),requests=total,roles=len(plans),
         scope="PLAN_ONLY",qualification=False,plans=plans))
    if args.action=="matrix":
        require((len(cases),total,len(plans))==(30,112,180),"changed formal denominator")
    else:
        print("plan_sha256",fingerprint(plan))
    if args.action=="run":
        from .t08_lease import supervise
        require(args.permit is not None,"missing lease")
        from .t08_deployment import receipt
        try:
            session=args.out/"session"
            supervise(args.permit,plan,session,lambda lease:check_host(plan,lease,args.out))
            from .t08_replay import inspect
            report=inspect(args.out,plan,permit_sha256=digest(args.permit))
            save(args.out/"replay.json",report)
        finally:
            if (args.out/"session").is_dir():
                save(args.out/"evidence-index.json",receipt(args.out/"session"))


if __name__=="__main__":
    main()
