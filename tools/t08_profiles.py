"""Generate the signed-input study content without granting permission or selecting hardware."""
import argparse
import json
from pathlib import Path

from .practical_device import require
from .practical_launch import digest, save
from .t08_protocol import load
from .t07_scenes import MODELS, ORDER, members
from .t07_selection import digest as pin


def archived(suite, model, arm, names):
    require(model in MODELS,"unknown frozen archive; use a separately approved study")
    data=members(suite,digest(suite/"inputs.json"),arm,names)
    return [json.loads(data[f"{model}/{scene}/case.json"]) for scene in ORDER]


def long_case(prompts):
    from .t08_protocol import PERFORMANCE as perf
    length=perf["prompt_tokens"]
    out=perf["output_tokens"]
    active=len(prompts)
    require(active in perf["widths"] and len({tuple(t) for t in prompts})==active
            and all(len(t)==length for t in prompts),"different or repeated timed prompts")
    # These are trajectory placeholders only for free-ordinary. Never used as predictions.
    rows=[dict(id=f"client-{i}",prompt_ids=t,forced_ids=t[:out-1]) for i,t in enumerate(prompts)]
    return dict(schema="cascade.d2.case.v1",case_id="concurrent-v1",panel="boundary",requests=rows,
                limits=dict(max_active=active,max_batch_requests=active,max_batch_tokens=active*length,
                    prefill_chunk_tokens=length,max_context_tokens=length+out,page_size=16,
                    page_count=active*((length+out+15)//16)),assertions={})


def recipe(suite, study):
    rows=archived(suite,study["model"],study["arm"],study["fusions"])
    if study["archive"]=="T07":
        return dict(cases=rows,scope="formal",pairs=[["whole","p128"],["wide7","reorder7"]])
    require(study["archive"]=="shortlist","unrecognized study archive")
    index={r["case_id"]:r for r in rows}
    prompt=index["long1024"]["requests"][0]["prompt_ids"]
    timed=long_case([prompt[i:i+128] for i in range(0,512,128)])
    return dict(cases=[index["p128"],timed],roles=["teacher-ordinary","free-ordinary"],scope="diagnostic",
                timing_case=timed["case_id"],performance=True)


def bind(args, profile, manifest, grant=None):
    if not profile.get("archive"):
        require(not profile.get("selection"),"unconsumed decision")
        return
    require(args.kit and args.root and profile["device"]=="cuda" and not profile["joint"]
            and not profile.get("large") and profile["model"] in MODELS,"invalid archive target")
    release=load(args.kit/"release.json")
    require(load(args.kit/"model-pins.json")[profile["model"]]["name"]==args.checkpoint.name
            and release["target"]=="sm89","wrong frozen target")
    from .t08_deployment import attest
    proof=attest(args.root,args.kit,profile["model"],live=False)
    require(Path(proof["checkpoint"])==args.checkpoint,"unbound model")
    required=recipe(args.root/"suite-sm89",profile)
    require(all(pin(profile.get(k))==pin(v) for k,v in required.items()),"archive requests, controls or timing changed")
    if profile["archive"]=="T07":
        require(not profile.get("performance"),"formal suite cannot collect selection timings")
        require(args.selection and profile["selection"]==pin(load(args.selection)),"missing frozen decision")
        decision=load(args.selection)
        from .t08_select import approve
        approve(args,decision)
        m=profile["model"]
        from .t08_plan import budget_policy
        shape=decision["shapes"][m]
        require(decision["scope"]=="T08_SHORTLIST" and shape["checkpoint"]==pin(manifest)
                and pin(shape["layers"])==pin(profile["layer_counts"]) and pin(shape["topology"])==pin(profile["topology"])
                and pin(shape.get("budgets"))==pin(budget_policy(profile,manifest))
                and decision["context"]["version"]==release["src"]
                and decision["context"]["wheel"]==release["files"][release["wheel"]]["sha256"]
                and all(pin(profile[k])==pin(decision[k]) for k in ("arm","fusions","depth")),
                "wrong selection, split, version or checkpoint")
        if grant:
            require(decision["context"]["devices"]==pin(dict(devices=grant["devices"],ranks=grant["ranks"],
                    node=grant["node"],auth=grant["authorization"])),"different shortlist allocation")
    else:
        require(not profile.get("selection"),"shortlisting cannot depend on prior selection")


def main():
    p=argparse.ArgumentParser(allow_abbrev=False)
    for k in ("root","out","base"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    template=load(a.base)
    require(not {"cases","roles","pairs","performance","scope"}.intersection(template),"duplicate study settings")
    result=dict(template,**recipe(a.root/"suite-sm89",template))
    save(a.out,result)
    print(pin(result))


if __name__=="__main__":
    main()
