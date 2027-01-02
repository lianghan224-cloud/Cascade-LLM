"""Dedicated L40S rental front-end. No device discovery during plan or resource checks."""
import json
import os
from pathlib import Path
import shutil
import sys
import time

from .practical_device import require, limits
from .practical_launch import digest, load, save

GIB=1 << 30


def host_resources(root=Path("/sys/fs/cgroup"), proc=Path("/proc")):
    import resource
    meminfo=(proc/"meminfo").read_text().splitlines()
    mem={k.split(":")[0]:int(k.split()[1])*1024 for k in meminfo if k.startswith(("MemAvailable:","MemTotal:"))}
    available,capacity=mem["MemAvailable"],mem["MemTotal"]
    cpus=float(len(os.sched_getaffinity(0)))
    memberships={}
    for line in (proc/"self/cgroup").read_text().splitlines():
        _,keys,path=line.split(":",2)
        for key in keys.split(","):
            memberships[key]=path
    def levels(key):
        if key in memberships:
            parents=[root/key,root/"cpu,cpuacct",root/"cpuacct,cpu"] if key=="cpu" else [root/key]
            mount=next((p for p in parents if p.is_dir()),None)
            require(mount,"cgroup v1 controller unavailable")
            item=memberships[key]
        elif "" in memberships:
            mount=root
            item=memberships[""]
        else:
            raise ValueError("no cgroup membership: "+key)
        path=mount/item.lstrip("/")
        require(".." not in path.parts,"ambiguous cgroup namespace")
        if not path.is_dir():
            # In a cgroup mount namespace the process can be at the mounted root.
            require(str(os.getpid()) in (mount/"cgroup.procs").read_text().split(),"unknown cgroup root")
            path=mount
        while True:
            yield path
            if path==mount:
                break
            path=path.parent
    observed=[]
    for folder in levels("memory"):
        v1="memory" in memberships
        name=folder/("memory.limit_in_bytes" if v1 else "memory.max")
        if not name.exists():
            require(folder==root and not v1 and (folder/"cgroup.controllers").is_file(),"missing cgroup memory limit")
            continue
        value=name.read_text().strip()
        if value!="max":
            bound=int(value)
            used=int((folder/("memory.usage_in_bytes" if v1 else "memory.current")).read_text())
            capacity=min(capacity,bound)
            # Only count inactive file cache as reclaimable, never anonymous allocations.
            stats=dict(x.split() for x in (folder/"memory.stat").read_text().splitlines())
            cached=int(stats.get("total_inactive_file" if v1 else "inactive_file","0"))
            available=min(available,bound-max(0,used-cached))
            observed.append(dict(limit=bound,used=used,reclaimable=cached))
    for folder in levels("cpu"):
        if "cpu" in memberships:
            quota=(folder/"cpu.cfs_quota_us").read_text().strip()
            period=(folder/"cpu.cfs_period_us").read_text().strip()
        elif (folder/"cpu.max").is_file():
            quota,period=(folder/"cpu.max").read_text().split()
        else:
            # A v2 controller which is not delegated has no child cpu.max.
            # Confirm its absence in both the child and the parent before
            # continuing upward to the enforcing ancestor.
            require(folder==root or (
                (folder/"cgroup.controllers").is_file() and
                "cpu" not in (folder/"cgroup.controllers").read_text().split() and
                (folder.parent/"cgroup.subtree_control").is_file() and
                "cpu" not in (folder.parent/"cgroup.subtree_control").read_text().split()),
                "unknown cgroup CPU limit")
            continue
        if quota not in ("max","-1"):
            cpus=min(cpus,int(quota)/int(period))
    locked=resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
    return dict(host_total=mem["MemTotal"],capacity=capacity,available=available,cpu=cpus,
                cgroups=observed,memlock=None if locked==resource.RLIM_INFINITY else locked)


def target(config):
    return config.get("mode")=="rental" and (config.get("gpu_name")=="NVIDIA L40S" or
            config.get("sm")=="sm89" or config.get("authorization",{}).get("target")=="l40s")


def requirements(config,plan,*,large=False,g5=None):
    require(target(config) and config["sm"]==plan["sm"]=="sm89" and config["gpu_name"]=="NVIDIA L40S"
            and limits(config["limits"])["min_start_free_mib"]>=43008,"not an L40S diagnostic")
    host,needed,lock=(192,168,8) if large else (48,36,2)
    plus=config.get("run_large_plus",False)
    require(type(plus) is bool and plus==("large_plus" in plan),"unbound G3+ plan")
    if plus:
        require(large and config["run_large"] is True and not config["compute_compare"]
                and config["matrix"]=="g2" and plan["large_plus"]["hf_available_exclusive_min_bytes"]==200*GIB
                and plan["large_plus"]["pins_sha256"]==config["pins_sha256"],"invalid G3+ controls")
    ranks=[v["service"]["ranks"][0]["streaming_budget"] for v in plan["panels"].values()]
    for model,arms in plan.get("comparison",{}).items():
        from .t05_factorial import contract
        require(model in ("llama","qwen") and set(arms)==set(contract()),"incomplete G4 budget")
        for key, modes in contract().items():
            item=arms[key]
            require(all(item[k]==v for k,v in modes.items())
                    and item["diagnostic_allowance_bytes"]>=max(512<<20,2*item["probe_history_bytes"]),
                    "bad probe allowance")
            extra=0
            if "r6" in plan:
                from .r6_diagnostic import variants
                require(variants(config.get("fusion"))==plan["r6"]["variants"] and
                        config["matrix"] in ("g4","g5") and not large,"unbound fusion reserve")
                extra=plan["r6"]["models"][model]["extra_reserve_bytes"]
                require(type(extra) is int and extra>0,"missing fusion reserve")
            ranks.append(dict(item["budget"],gpu_total_bytes=item["budget"]["gpu_total_bytes"]
                              +item["diagnostic_allowance_bytes"]+extra))
    if plus:
        from .t06_large_plan import ARMS
        controls=plan["large_plus"]["controls"]
        require(set(controls)==set(ARMS),"incomplete 70B controls")
        ranks.extend(c["receipt"]["ranks"][0]["streaming_budget"] for c in controls.values())
    require((g5 is not None)==(config.get("matrix")=="g5"), "missing or unexpected G5 budget")
    if g5 is not None:
        from .t07_campaign_plan import allowances
        extra,additional_disk=allowances(config,g5)
        ranks.extend(extra)
    ram=max(200*GIB+1 if plus else 0, needed*GIB,max(v["host_total_bytes"] for v in ranks)+8*GIB)
    pinned=max(lock*GIB,max(v["host_pinned_bytes"] for v in ranks)+(256<<20))
    # Full-vocabulary raw files plus trace fragments, monitor data and failure reserve.
    disk=32*GIB+sum(max(0,p["minimum_free_disk_bytes"]-22*GIB) for p in plan["panels"].values())
    disk=max(disk,64*GIB) + (8*GIB if large else 0)
    if g5 is not None:
        disk+=additional_disk
        # The offline site template carries no lease. ready() separately demands a live grant.
        grant=config["authorization"].get("host_memory_mib")
        require(grant is None or type(grant) is int and grant*(1<<20)>=ram,"G5 host grant below planned usage")
    return dict(min_host_bytes=host*GIB,min_available=ram,min_memlock=pinned,min_cpu=4,
                min_disk_free=disk,max_gpu_bytes=max(v["gpu_total_bytes"] for v in ranks),qualification=False)


def budget(config,plan,observed,free,*,large=False,g5=None):
    needs=requirements(config,plan,large=large,g5=g5)
    require(observed["capacity"]>=needs["min_host_bytes"] and observed["available"]>=needs["min_available"]
            and observed["cpu"]>=needs["min_cpu"],
            "insufficient effective CPU or memory allowance")
    require(observed["memlock"] is None or observed["memlock"]>=needs["min_memlock"],"memlock below pinned allowance")
    require(free>needs["min_disk_free"],"insufficient disk headroom for evidence")
    require(needs["max_gpu_bytes"]+config["limits"]["min_free_mib"]*(1<<20)
            <=config["limits"]["min_start_free_mib"]*(1<<20),"Native plan exceeds device grant")
    return dict(needs,observed=observed,disk_free=free)


def ready(config,folder,plan):
    large=config.get("run_large",False)
    require(type(large) is bool,"invalid large-model activation")
    auth=config["authorization"]
    require(type(auth.get("host_memory_mib")) is int and auth["host_memory_mib"]>=(196608 if large else 49152),
            "insufficient rental host memory grant")
    require(shutil.which("nvidia-smi") and os.environ.get("CUDA_LAUNCH_BLOCKING","0")=="0",
            "requires NVML tools and asynchronous execution")
    require(not any(os.environ.get(k) for k in ("CASCADE_GPU_AUTHORIZED","CASCADE_DEVICE_BINDING",
        "CASCADE_DEVICE_SHA256","CASCADE_DIAGNOSTIC_EVIDENCE","CASCADE_G5_AUTHORIZED","ALLOCATED_GPU_UUID")),"stale lease")
    if config.get("compute_compare"):
        require(set(plan["comparison"])=={"llama","qwen"},"missing G4 controls")
    require(("r6" in plan)==(config.get("fusion") is not None),"missing R6 plan")
    g5=load(folder/"g5-plan.json") if config.get("matrix")=="g5" else None
    save(folder/"host-budget.json",budget(config,plan,host_resources(),shutil.disk_usage(folder).free,
                                        large=large,g5=g5))


def check_g2(folder,binding):
    from .practical_launch_diagnostic import verify_closed
    from .practical_diagnostic import plan_cases,schedule
    receipt=load(folder/"diagnostic-completed.json")
    stage=Path(receipt["stage"])
    summary=load(stage/"summary.json")
    grant=binding["diagnostic"]
    matrix=grant.get("matrix","g2")
    require(matrix=="g2" or (matrix=="g4" and grant.get("compute_compare") is True
            and grant.get("factorial") is True and grant.get("run_large") is False),
            "G3 requires G2, targeted G4 requires both model controls")
    order=[list(row) for row in schedule(plan_cases(matrix=matrix))]
    require(receipt["scope"]=="DIAGNOSTIC_ONLY" and receipt["qualification"] is False
            and receipt["session_id"]==binding["session_id"]==summary["session_id"]
            and receipt["summary_sha256"]==digest(stage/"summary.json")
            and summary["uuid"]==binding["uuid"] and summary["status"]=="COMPLETED"
            and summary["plan_sha256"]==grant["plan_sha256"]==digest(Path(grant["plan"]))
            and not summary["not_run"] and not (stage/"failure.json").exists()
            and grant["order"]==summary["order"]==order==[[r["model"],r["scene"]] for r in summary["completed"]]
            and all(r["evidence"]["passed"] is True for r in summary["completed"]), "baseline controls not verified")
    verify_closed(stage,summary,binding)


def check_native(root,report,binding):
    import re
    from . import practical_kineto as kineto
    from .l40s_device import _activity, GEOMETRY
    n=report["native"]
    deps=load(root/"dependencies.json")
    ptx=(root/"writer.ptx").read_bytes()
    require(re.search(rb"(?m)^\s*\.target\s+sm_89\b",ptx) and re.search(rb"\.entry\s+append_kv_u16\b",ptx)
            and tuple(n["geometry"])==GEOMETRY and n["streams"]==deps["streams"]
            and n["layers"]==2 and len(deps["steps"])==4,"incorrect SM89 Native probe")
    for check in n["checks"]:
        err=check["fp32_error"]
        hashes=check["payload_sha256"]
        require(0<=err["max_abs_error"]<.05 and .999<err["cosine_similarity"]<=1.00001
                and set(hashes)=={"kv_visible_k","kv_visible_v"}
                and all(re.fullmatch("[0-9a-f]{64}",h) for h in hashes.values()),"invalid KV or attention evidence")
    trace=dict(schema=kineto.SCHEMA,segments=[kineto.select_segment(load(root/"kineto.json"))])
    require(_activity(root,trace,deps["steps"],report["card"],pid=report["pid"])==report["activity"],
            "activity does not match CUDA trace")


def check_artifacts(folder,stage,binding,config):
    root=folder/stage
    report=load(root/"result.json")
    launch=load(folder/(stage+"-launch.json"))
    require(launch["label"]==stage and launch["completed"] is True and launch["exit_code"]==0
            and launch["log_sha256"]==digest(folder/(stage+".log")) and launch["pid"]==report["pid"]>0
            and launch["session_id"]==binding["session_id"] and report["qualification"] is False
            and report["schema"]=="cascade.l40s."+stage.removesuffix("-base")+".v1" and report["status"]=="PASS"
            and all(report[k]==binding[k] for k in ("uuid","session_id","sm","policy_sha256"))
            and report["sm"]=="sm89" and not (root/"failure.json").exists(), "unverified launch or device")
    if stage=="device":
        from .practical_device import pci_address
        from .l40s_device import _parse_link,_dependencies,_bandwidth
        n,a=report["native"],report["activity"]
        deps=load(root/"dependencies.json")
        require(report["name"]==binding["name"] and report["mode"]=="rental" and report["bf16"] is True
                and report["nvml_pid"]==launch["pid"] and tuple(map(int,report["driver"].split(".")))>=(525,60,13)
                and report["libraries"]["nvrtc"]["version"]==[12,1] and report["libraries"]["cupti"]["api_version"]>0
                and report["pcie"]==_parse_link((root/"pcie.csv").read_text(),binding)
                and report["pcie"]["pci"]==pci_address(binding["pci"])
                and report["h2d"]==_bandwidth(report["h2d"]["samples_ms"])
                and report["memory"]["torch_peak_allocated"]>0
                and report["memory"]["final_free_bytes"]>=binding["limits"]["min_free_mib"]*(1<<20)
                and n["routing"]["total_calls"]==len(n["checks"])==len(a["attention"])==8
                and n["routing"]["fallback_calls"]==0 and n["writer"]["target"]=="sm89"
                and n["writer"]["ptx_sha256"]==digest(root/"writer.ptx")
                and n["dependencies_sha256"]==digest(root/"dependencies.json")
                and n["dependencies"]==_dependencies(deps["events"],deps["steps"],deps["streams"])
                and len(a["writer_kernels"])==8 and len(a["pinned_h2d"])==6
                and n["routing"]["configured_prefill_calls"]==4 and a["trace_sha256"]==digest(root/"kineto.json"),
                "missing G0/G1 evidence")
        check_native(root,report,binding)
        from .t07_device import check as verify_dense_probe
        verify_dense_probe(root/"dense",report["dense_probe"],launch["pid"])
    elif stage=="large":
        run=report["run"]
        require(report["action"]=="run" and report["mode"]=="rental" and report["weight_content_verified"] is True
                and report["pins_sha256"]==config["pins_sha256"]
                and report["plan"]["service_plan_sha256"]==digest(root/"service-plan.json")
                and run["transfers_sha256"]==digest(root/"transfers.json")
                and run["completed_weight_h2d_bytes"]==report["plan"]["planned"]["total_request_h2d_bytes"]>0
                and report["plan"]["planned"]["total_request_h2d_bytes"]==report["plan"]["planned"]["prefill_h2d_bytes"]
                    +2*report["plan"]["planned"]["decode_h2d_bytes"]
                and report["service_log_sha256"]==digest(root/"service.jsonl")
                and run["physical_pcie_bytes"] is None and run["done"]["finish_reason"]=="length"
                and run["writer_completed"]==run["attention"]["total_calls"]==240
                and run["attention"]["fallback_calls"]==0 and len(run["steps"])==3
                and run["done"]["status"]=="finished" and run["done"]["output_tokens"]==3,
                "missing G3 evidence")
        from .l40s_large import verify_saved
        verify_saved(root,report)
    else:
        base=stage=="compute-base"
        require((stage=="compute" or (base and "g5" in binding and config.get("fusion")))
                and report["scope"]=="G4_DIAGNOSTIC_ONLY"
                and report["suite_sha256"]==config["suite_sha256"] and report["scene"]=="p128"
                and set(report["panels"])=={"llama","qwen"},"missing G4 evidence")
        factorial=binding["diagnostic"].get("factorial") is True
        if factorial:
            from .r6_diagnostic import layout
            spec=None if base else binding["diagnostic"].get("fusion")
            arms,PAIRS,contract=layout(spec)
            plan=load(Path(binding["diagnostic"]["plan"]))
            require(spec==report.get("fusion")== (None if base else config.get("fusion"))
                    and report.get("r6")== (None if base else plan.get("r6"))
                    and report.get("arms")==contract and set(plan["comparison"])==set(report["panels"]),
                    "missing four-way comparison")
        for key,p in report["panels"].items():
            if factorial:
                require(set(p["runs"])==set(arms) and p["comparison"]["passed"] is True
                        and p["projected_rows"]==12 and set(p["comparison"]["pairs"])==set(PAIRS)
                        and all(r["passed"] is True and len(r["rows"])==12
                                for r in p["comparison"]["pairs"].values())
                        and load(root/key/"comparison.json")==p["comparison"],"comparison coverage")
                for label,run in p["runs"].items():
                    declared=plan["comparison"][key][label if spec is None else "D"]
                    score=run["hf_score"]
                    require(type(score["passed"]) is bool and len(score["rows"])==12
                            and set(score["phases"])=={"prefill","decode"} and
                            score==load(root/key/(label+"-hf.json")), "missing direct HF comparison")
                    if "g5" in binding:
                        chosen=binding["g5"]["arm"]
                        if label==chosen or (spec is not None and label=="1"):
                            require(score["passed"] is True, "selected candidate failed direct HF control")
                    require(run["storage"]==declared["lm_head"] and all(
                        run["attention"][phase]["workspace_bound_bytes"]<=declared["provider"]["execution"][phase]["reserved_bytes"]
                        for phase in ("prefill","decode")),"comparison exceeded Attention admission")
                continue
            require("arms" not in report and p["comparison"]["passed"] is True and len(p["comparison"]["rows"])==p["projected_rows"]==12
                    and load(root/key/"comparison.json")==p["comparison"],"G4 denominator or score")
            for mode in ("requestwise","packed_live_rows"):
                r=p["runs"][mode]
                require(r["capture_sha256"]==digest(root/key/(mode+".json"))
                        and r["logits_sha256"]==digest(root/key/(mode+".pt")),"missing G4 capture")
        from .l40s_compute import verify_saved
        if factorial:
            verify_saved(root,report,comparison=plan["comparison"],
                         reference_stage=Path(load(folder/"diagnostic-completed.json")["stage"]))
        else:
            verify_saved(root,report)


def gate(supervise,config,source,parent,env,binding,folder,window,*,large=False,compute=False,base=False):
    from .practical_launch_diagnostic import work_time
    from .practical_launch import paths_for, sample, idle
    require(not base or (compute and not large and "g5" in binding and config.get("fusion")),
            "unexpected standalone G4 baseline")
    stage="large" if large else "compute-base" if base else "compute" if compute else "device"
    root=folder/stage
    cmd=[sys.executable,"-B","-u","-m","tools.l40s_"+stage.removesuffix("-base"),"--out",root]
    if large or compute:
        paths=paths_for(config,source.parent)
        check_g2(folder,binding)
        require(shutil.disk_usage(folder).free>32*GIB,"low disk after G2")
        if large:
            require(binding["diagnostic"]["run_large"] is True and window.check()>=900
                    and digest(paths["pins"])==config["pins_sha256"],"G3 time or pins")
            snapshot=host_resources()
            require(snapshot["available"]>=168*GIB and snapshot["capacity"]>=192*GIB,"G3 headroom lost")
            cmd.insert(5,"run")
            cmd+=["--models",paths["models"],"--pins",paths["pins"]]
        else:
            require(binding["diagnostic"]["compute_compare"] is True and binding["diagnostic"]["factorial"] is True
                    and window.check()>=840,"G4 time or grant")
            cmd+=["--factorial","--reference-stage",Path(load(folder/"diagnostic-completed.json")["stage"])]
            if config.get("fusion") is not None and not base:
                from .r6_diagnostic import variants
                spec=config["fusion"]
                require(config["matrix"] in ("g4","g5") and binding["diagnostic"]["fusion"]==spec
                        and window.check()>=max(840,210*len(variants(spec))),"insufficient R6 time or grant")
                cmd+=["--fusion",spec]
            cmd+=["--inputs",paths["inputs"],"--sha256",config["suite_sha256"]]
    with work_time(window):
        supervise(cmd,config,source,parent,env,binding,folder,stage)
        check_artifacts(folder,stage,binding,config)
        drained=_drain(config,binding,sample,idle)
        if "g5" in binding:
            save(folder/(stage+"-drain.json"),drained)
    save(folder/(stage+"-verified.json"),dict(sha256=digest(root/"result.json"),qualification=False,
                                             session_id=binding["session_id"],uuid=binding["uuid"]))


def _drain(config,binding,sample,idle):
    for _ in range(5):
        time.sleep(2)
        cards,stats=sample(binding["uuid"])
        minor=binding["minor"]
        require(set(cards)=={minor} and all(binding[k]==v for k,v in cards[minor].items())
                and stats[minor]["sm"]==binding["sm"],"device changed before drain")
        if idle(config,binding["limits"],cards[minor],stats[minor]):
            return dict(device=cards[minor],reading=stats[minor],at=time.time())
    else:
        raise ValueError("probe context did not drain")


def _plus_actions():
    from .t06_large_plan import ACTORS
    return [("prepare",90),*((a,900 if a=="hf" else 600) for a in ACTORS),("grade",300)]


def plus_reserve():
    return sum(s for _,s in _plus_actions())


def large_plus(supervise,config,source,parent,env,binding,folder,window):
    """A separate, monitored process and context drain for each 70B actor."""
    from .practical_launch_diagnostic import work_time
    from .practical_launch import paths_for, sample, idle
    from .t06_large import verify_saved
    grant=binding["diagnostic"]
    require(target(config) and grant.get("run_large_plus") is True and config.get("run_large_plus") is True
            and config["matrix"]==grant["matrix"]=="g2" and grant["run_large"] is True
            and grant["factorial"] is False and config["compute_compare"] is False,
            "missing isolated G3+ grant")
    paths=paths_for(config,source.parent)
    root=folder/"large-plus"
    prev=folder/"large"
    check_g2(folder,binding)
    require(not root.exists() and not root.is_symlink() and
            load(folder/"large-verified.json")==dict(sha256=digest(prev/"result.json"),qualification=False,
                 session_id=binding["session_id"],uuid=binding["uuid"]),"original G3 not verified")
    plan=Path(grant["plan"])
    require(digest(plan)==grant["plan_sha256"],"unbound G3+ plan")
    expected=load(plan)["large_plus"]
    remaining=plus_reserve()
    for action,seconds in _plus_actions():
        require(window.check()>=remaining and digest(paths["pins"])==config["pins_sha256"]
                and shutil.disk_usage(folder).free>32*GIB,"G3+ time, pins or disk")
        snap=host_resources()
        require(snap["capacity"]>=192*GIB and snap["cpu"]>=4
                and (snap["memlock"] is None or snap["memlock"]>=8*GIB)
                and snap["available"]>=(200*GIB+1 if action in ("prepare","hf") else 168*GIB),
                "70B headroom lost")
        cmd=[sys.executable,"-B","-m","tools.t06_large",action,"--models",paths["models"],
             "--pins",paths["pins"],"--out",root,"--g3",prev]
        with work_time(window):
            supervise(cmd,config,source,parent,env,binding,folder,"large-plus-"+action)
            _drain(config,binding,sample,idle)
            require(load(root/"plan.json")==expected,"changed 70B placement plan")
        remaining-=seconds
    with work_time(window):
        result=verify_saved(root,binding,config)
        require(result==load(root/"result.json") and result["status"]=="PASS"
                and result["qualification"] is False,"incomplete G3+ independent replay")
        save(folder/"large-plus-verified.json",dict(sha256=digest(root/"result.json"),qualification=False,
             session_id=binding["session_id"],uuid=binding["uuid"]))
