"""G3+ isolated 70B diagnostics. Every live actor is launched by the rental controller."""
import argparse
import os
from pathlib import Path
import time

from . import l40s_large as g3
from . import t06_large_plan as spec
from .practical_bench import binding_digest
from .practical_device import active, require


def _path(models):
    directory = models.resolve(strict=True)
    path = (directory/g3.MODEL).resolve(strict=True)
    require(path.parent==directory and path.name==g3.MODEL, "unexpected checkpoint directory")
    return path


def _admit(binding, root):
    g3._admit_large(binding)
    grant = binding["diagnostic"]
    require(grant.get("run_large_plus") is True and grant.get("matrix")=="g2"
            and grant.get("factorial") is False and grant.get("compute_compare") is False
            and not root.is_symlink() and root.name=="large-plus"
            and Path(os.environ["CASCADE_DEVICE_BINDING"]).resolve()==(root.parent/"binding.json").resolve()
            and g3._load(root.parent/"binding.json")==binding, "missing explicit G3+ permission or workspace")


def _snapshot(binding, action):
    return dict(action=action, session_id=binding["session_id"], uuid=binding["uuid"], sm=binding["sm"],
                mode=binding["mode"], policy_sha256=binding["policy_sha256"],
                allocation_sha256=binding_digest(binding), qualification=False)


def _files(root, names):
    result = {}
    for name in names:
        file = root/name
        require(file.is_file() and not file.is_symlink() and file.resolve().parent==root.resolve(),
                "foreign or missing G3+ evidence " + name)
        result[name] = g3._digest(file)
    return result


def _common(root, binding, plan, *, create=False):
    """Only the G3 request identifier is removed for the strict HF interface."""
    from layer_streaming.entry_manifest import SCHEMA, SDPA
    origin = root.parent/"large"
    grant = binding["diagnostic"]
    control = Path(grant["plan"])
    require(not origin.is_symlink() and not control.is_symlink() and g3._digest(control)==grant["plan_sha256"]
            and binding_digest(g3._load(control)["large_plus"])==binding_digest(plan)
            and g3._load(root.parent/"large-verified.json")==dict(sha256=g3._digest(origin/"result.json"),
                  qualification=False,session_id=binding["session_id"],uuid=binding["uuid"]),
            "G3+ policy or controller-verified G3 receipt missing")
    g = g3._load(origin/"result.json")
    require(g["session_id"]==binding["session_id"] and g["uuid"]==binding["uuid"]
            and g["policy_sha256"]==binding["policy_sha256"] and g["pins_sha256"]==plan["pins_sha256"]
            and g["plan"]["checkpoint"]==plan["checkpoint"]
            and g["run"]["entry"]["checkpoint_sha256"]==plan["checkpoint_sha256"],
            "G3 request or checkpoint belongs to a different trial")
    g3.verify_saved(origin,g)
    request = g3._load(origin/"request.json")
    config = g3._load(Path(plan["checkpoint"])/"config.json")
    converted = spec.convert(request,config)
    entry = dict(schema=SCHEMA, profile=SDPA, checkpoint=plan["checkpoint"],
                 checkpoint_sha256=plan["checkpoint_sha256"], limits=g3.LIMITS, native=g3.NATIVE)
    require(g3._load(origin/"entry.json")==entry, "different original G3 manifest")
    common = {"plan.json":plan, "requests.json":converted, "headers.json":plan["headers"], "hf-entry.json":entry}
    for arm in spec.ARMS:
        common[arm+"-entry.json"] = dict(entry, limits=spec.controls(arm))
    if create:
        for name, data in common.items():
            g3._save(root/name, data)
    digests = _files(root,common)
    require(all(binding_digest(g3._load(root/n))==binding_digest(v) for n,v in common.items()),
            "changed frozen G3+ policy, headers or request")
    return dict(_snapshot(binding,"prepare"), original=_files(origin,("result.json","request.json","entry.json")),
                request_id=request["request_id"], hf_request_index=0, files=digests,
                original_tokens=[s["token_id"] for s in g["run"]["steps"]])


def _check_prepared(root, binding, path, pins):
    require(not (root/"prepared.json").is_symlink() and not list(root.glob("*-failure.json"))
            and not (root/"result.json").exists(),"failed, finished or foreign G3+ trial")
    ticket = g3._load(root/"prepared.json")
    canonical = _common(root,binding,spec.plan(path,pins,live=True))
    require(binding_digest(ticket)==binding_digest(dict(canonical,pid=ticket["pid"],
            started_ns=ticket["started_ns"],ended_ns=ticket["ended_ns"])),"changed G3+ preparation or controls")
    return ticket


def _run(action, root, binding, path, pins):
    from . import practical_oversize_hf as hf
    from . import t06_large_run as candidate
    from . import t06_large_verify as proof
    started = time.time_ns()
    if action=="prepare":
        plan = spec.plan(path,pins,live=True)
        prepared = _common(root,binding,plan,create=True)
        g3._live(binding)
        g3._save(root/"prepared.json",dict(prepared,pid=os.getpid(),started_ns=started,ended_ns=time.time_ns()))
        return
    ticket = _check_prepared(root,binding,path,pins)
    if action=="grade":
        result = proof.grade(root,binding,path,pins)
        g3._live(binding)
        g3._save(root/"result.json",dict(result,pid=os.getpid(),started_ns=started,ended_ns=time.time_ns()))
        require(result["status"]=="PASS", "G3+ short ordinary comparison failed")
        return
    # Refuse to start a forward after a failed or out-of-order predecessor.
    prior = proof.window(root,binding,"prepare",ticket,path,pins)
    prepared = g3._digest(root/"prepared.json")
    for previous in spec.ACTORS[:spec.ACTORS.index(action)]:
        item = proof.receipt(root,previous,binding,prepared)
        prior = proof.window(root,binding,previous,item,path,pins,prior=prior)
    folder = root/action
    require(all(not (root/a).exists() for a in spec.ACTORS[spec.ACTORS.index(action):])
            and prior<=started/1e9,"overlap or attempted G3+ replay")
    if action=="hf":
        hf.run(root/"hf-entry.json",root/"requests.json",root/"headers.json",folder)
    else:
        folder.mkdir(mode=0o700)
        candidate.run(action,folder,binding,ticket)
    require(_check_prepared(root,binding,path,pins)==ticket and g3._digest(root/"prepared.json")==prepared,
            "G3+ inputs changed during actor")
    files = _files(folder, ("admission.json","reference.json","raw.pt") if action=="hf" else candidate.FILES)
    g3._live(binding)
    g3._save(folder/"complete.json",dict(_snapshot(binding,action),pid=os.getpid(),files=files,
             prepared_sha256=prepared,started_ns=started,ended_ns=time.time_ns()))


def verify_saved(root, binding, config):
    from .t06_large_verify import verify_saved as replay
    return replay(Path(root),binding,config)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("action",choices=("plan","prepare",*spec.ACTORS,"grade"))
    for name in ("models","pins","out","g3"):
        cli.add_argument("--"+name,type=Path,required=name!="g3")
    args = cli.parse_args(argv)
    if args.action!="plan":
        binding = active(os.environ)
        _admit(binding,args.out)
        require(args.g3 is None or args.g3.resolve(strict=True)==(args.out.parent/"large").resolve(strict=True),
                "G3+ must use the sibling G3 evidence")
    path = _path(args.models)
    root = args.out
    if args.action in ("plan","prepare"):
        root.mkdir(mode=0o700,exist_ok=False)
    try:
        if args.action=="plan":
            g3._save(root/"result.json",spec.plan(path,args.pins,live=False))
        else:
            _run(args.action,root,binding,path,args.pins)
    except (Exception,SystemExit) as error:
        failure = root/(args.action+"-failure.json")
        if root.is_dir() and not failure.exists():
            g3._save(failure,dict(status="FAIL",action=args.action,pid=os.getpid(),qualification=False,
                                  error=type(error).__name__,message=str(error)[:2048]))
        raise


if __name__=="__main__":
    main()
