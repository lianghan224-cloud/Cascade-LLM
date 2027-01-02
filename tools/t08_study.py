"""Compile a data-approved experiment; neither a model alias nor a plan grants device access."""
from importlib import metadata
from pathlib import Path
import sys
import json

from . import DISTRIBUTION_NAME
from .practical_device import require
from .practical_launch import digest
from .t08_protocol import load
from .release_d2_evidence import case_check
from .t07_scenes import ROLES
from .t07_selection import POLICY, digest as pin
from .t08_plan import controls, envelope, evaluation_width, partition, placement, residency, workload
from .t08_topology import normalize


def software(args):
    root=Path(__file__).resolve().parents[1]
    files={p.relative_to(root).as_posix():digest(p) for sub in ("tools","layer_streaming")
           for p in sorted((root/sub).rglob("*.py"))}
    wheel=None
    try:
        dist=metadata.distribution(DISTRIBUTION_NAME)
        origin=dist.read_text("direct_url.json")
        if origin:
            import json
            wheel=json.loads(origin)["archive_info"]["hashes"]["sha256"]
    except (metadata.PackageNotFoundError, KeyError):
        pass
    packages={n:metadata.version(n) for n in ("torch","transformers","tokenizers","safetensors")}
    info=dict(version=pin(files),wheel=wheel or "source-only",software=packages,
              python=sys.version,isolated=bool(sys.flags.isolated))
    if args.kit:
        release=load(args.kit/"release.json")
        import zipfile
        path=args.kit/release["wheel"]
        require(digest(path)==wheel==release["files"][release["wheel"]]["sha256"]
                and sys.flags.isolated,"use the isolated released wheel")
        with zipfile.ZipFile(path) as z:
            import hashlib
            observed={n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()
                      if n.endswith(".py") and n.startswith(("tools/","layer_streaming/"))}
        require(observed==files,"installed code differs from wheel")
        info.update(version=release["src"],release=digest(args.kit/"release.json"))
    return info


def _residency(profile, config):
    selected,policy=residency(config["num_hidden_layers"],profile.get("resident_prefix_layers",0),
                              profile.get("resident_layer_ids"))
    if profile.get("archive") in ("shortlist","T07"):
        require(not selected,"T07 comparison requires zero transformer residency")
    return selected,policy


def timing_scene(profile):
    """Resolve the declared workload once, including during partial replay."""
    enabled=profile.get("performance",False)
    require(type(enabled) is bool and (enabled or "timing_case" not in profile),"ambiguous timing scope")
    if not enabled:
        return None
    names=[c["case_id"] for c in profile["cases"]]
    selected=profile.get("timing_case",names[0] if len(names)==1 else None)
    require(type(selected) is str and selected.strip() and names.count(selected)==1,
            "missing or invalid timed workload")
    return selected


def validate(profile, config):
    fields={"schema","device","model","layer_counts","arm","fusions","depth","max_inflight",
            "joint","cases","scope"}
    optional={"topology","roles","seconds","resident_prefix_layers","resident_layer_ids","workspace_mib",
              "rank_options","pairs","timing_case","performance","selection","large","reference_bytes","archive"}
    require(fields<=set(profile)<=fields|optional and profile["schema"]=="cascade.t08.study.v1"
            and profile["scope"] in ("formal","diagnostic") and profile["device"] in ("cpu","cuda")
            and type(profile["model"]) is str and profile["model"],"unknown study or unsupported scope")
    evaluation_width(config)
    n=config["num_hidden_layers"]
    _residency(profile, config)
    counts=profile["layer_counts"]
    require(type(counts) is list and counts and partition(n,len(counts),counts)==counts,"invalid counts")
    if "topology" in profile:
        topology=normalize(profile["topology"],n)
        require(not topology["local"] and topology["layer_counts"]==counts,"conflicting topology")
    else:
        require(profile["device"]=="cpu","missing approved physical bindings")
    joint=profile["joint"]
    lanes=profile["max_inflight"]
    require(type(joint) is bool and type(lanes) is int and lanes>=1 and
            ((joint and lanes>=2 and len(counts)>1) or (not joint and lanes==1)),"invalid pipeline depth")
    roles=profile.get("roles",list(ROLES))
    require(type(roles) is list and roles and len(set(roles))==len(roles) and set(roles)<=set(ROLES)
            and (roles==list(ROLES) or profile["scope"]=="diagnostic"),"missing or duplicate numerical roles")
    require(type(profile.get("large",False)) is bool and
            (not profile.get("large") or profile["device"]=="cuda"),"offload must be explicitly requested for CUDA")
    require("reference_bytes" not in profile or (type(profile["reference_bytes"]) is int and
            profile["reference_bytes"]>0 and profile["device"]=="cuda"),"invalid reference reservation")
    require(type(profile.get("seconds",900)) is int and profile.get("seconds",900)>600,"missing exit reserve")
    cases=profile["cases"]
    require(cases and len({c["case_id"] for c in cases})==len(cases),"duplicate or missing case")
    for c in cases:
        rows=case_check(c,config["vocab_size"])
        if "max_position_embeddings" in config:
            require(all(len(r["prompt_ids"])+len(r["forced_ids"])+1 <= config["max_position_embeddings"]
                        for r in rows), "study exceeds model context")
        if joint:
            lim=c["limits"]
            require(len(rows)>=4 and lim["max_batch_requests"]>=2 and
                    lim["max_active"]>lim["max_batch_requests"],"no independent multi-request cohorts")
    timing_scene(profile)
    from .t08_plan import rank_budgets
    require(type(profile.get("workspace_mib", 512)) is int and profile.get("workspace_mib", 512) > 0,
            "invalid workspace reservation")
    if "rank_options" in profile:
        rank_budgets(profile["rank_options"], len(counts))
    return roles


def work_plan(checkpoint, manifest, profile, case, actor, role):
    """Generate a role's immutable inputs without opening a checkpoint or device."""
    cfg=manifest["config"]
    width=evaluation_width(cfg)
    counts=profile["layer_counts"]
    split=actor in ("pp","cut")
    layers=counts if split else [sum(counts)]
    cpu=profile["device"]=="cpu"
    local=actor=="cut"
    joint=profile["joint"] and not role.startswith("serial")
    body,expected=workload(case,role)
    selected,policy=_residency(profile,cfg)
    large=profile.get("large",False)
    # Only an explicit large study requests its resource tier. The set of
    # resident layers consumes that budget, it cannot choose a higher tier.
    options=controls(profile["arm"],profile["fusions"],profile["depth"],0,
                     profile.get("workspace_mib",512),large=large)
    options.update(policy)
    if cpu:
        for key in ("gpu_weight_budget_bytes","pinned_budget_bytes","host_budget_bytes",
                    "communication_bytes","safety_margin_bytes"):
            options.pop(key)
    work=dict(body,checkpoint=str(checkpoint),device=profile["device"],layer_counts=layers,
              top_k=width,max_inflight=profile["max_inflight"] if joint else 1,
              timeout_seconds=180,capture_activations=True,options=options,local=local,
              cpu_hold=cpu and joint and actor=="pp" and profile["arm"]=="D")
    # The single control of a split study executes all layers. No one cut
    # can supply that policy. HF has a separate reference reservation.
    if (split or (actor == "single" and len(counts) == 1)) and "rank_options" in profile:
        work["rank_options"]=profile["rank_options"]
    return work,expected,selected,joint


def job(checkpoint, manifest, profile, case, actor, role, installation):
    from .t08_plan import queue_bytes, reference_floor
    from .t08_worker import _layout, _rank_options
    cfg=manifest["config"]
    counts=profile["layer_counts"]
    work,expected,selected,joint=work_plan(checkpoint,manifest,profile,case,actor,role)
    local,layers,cpu,large=work["local"],work["layer_counts"],profile["device"]=="cpu",profile.get("large",False)
    _layout(work)
    for i in range(len(layers)):
        _rank_options(work,i)
    ranks=placement(checkpoint,work)
    tokens=sum(len(r["prompt"])+r["max_new_tokens"]-1 for r in work["requests"])
    evidence=4*tokens*(cfg["vocab_size"]+cfg["hidden_size"]*(len(layers)-1))
    plan=dict(schema="t08.job.v1",mode="pipeline" if not cpu else "cpu",arm=profile["arm"],
              role=role,seconds=profile.get("seconds",900),work=work,expected=expected,precision=POLICY,
              ranks=ranks,joint=joint,inputs=dict(case=pin(case),manifest=pin(manifest),profile=pin(profile)),
              model=profile["model"],scene=case["case_id"],case=case,actor=actor,installation=installation,
              qualification=False)
    if "topology" in profile:
        topo=normalize(profile["topology"],sum(counts))
        if actor!="pp":
            topo=dict(topo,ranks=topo["ranks"][:1],layer_counts=layers,local=local)
        plan["topology"]=normalize(topo,sum(counts))
    if actor=="hf":
        plan.update(reference_case=case,reference_manifest=manifest,reference_sha256=pin(manifest))
    if not cpu:
        actual=tuple(i for r in ranks for i in r["budget"]["resident_layer_ids"])
        require(actual==selected,"actual rank placement differs from study")
        resources=envelope([r["budget"] for r in ranks],evidence=evidence,large=large,offload=large and actor=="hf",local=local,control_bytes=queue_bytes(work))
        if actor=="hf":
            plan["offload"]=large
            resources["device_bytes"]=[max(resources["device_bytes"][0], reference_floor(profile, manifest))]
        plan["resources"]=resources
        if plan.get("offload"):
            from .t08_offload import validate_plan
            validate_plan(plan)
    return json.loads(json.dumps(plan,allow_nan=False))


def scene_roles(profile,case,roles):
    if profile.get("archive")=="shortlist":
        require(roles==["teacher-ordinary","free-ordinary"] and
                [c["case_id"] for c in profile["cases"]]==["p128","concurrent-v1"]
                and timing_scene(profile)=="concurrent-v1","wrong shortlist controls")
        if case["case_id"]!="p128":
            return ["free-ordinary"]
    return roles


def validate_inputs(checkpoint, manifest, profile):
    from .t08_model import validate_trajectories
    roles=validate(profile,manifest["config"])
    if profile.get("performance"):
        require("free-ordinary" in roles,"missing independent ordinary delivery")
    cases=[]
    for case in profile["cases"]:
        current=scene_roles(profile,case,roles)
        cases.append((case["requests"],any(not role.startswith("free") for role in current)))
    validate_trajectories(checkpoint,manifest,cases,require_tokenizer=profile.get("performance",False))
    return roles


def compile_jobs(checkpoint, manifest, profile, installation):
    roles=validate_inputs(checkpoint,manifest,profile)
    actors=["single","cut","pp"] if len(profile["layer_counts"])>1 else ["single"]
    panel=[]
    for case in profile["cases"]:
        current=scene_roles(profile,case,roles)
        order=[("hf",current[0])]+[(a,r) for r in current for a in actors]
        panel.append([job(checkpoint,manifest,profile,case,a,r,installation) for a,r in order])
    return panel
