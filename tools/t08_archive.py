"""Read an externally pinned completed export without a lease or a checkpoint.

No admission, worker, forward pass, selection, continuation or certificate writer.
Only read externally pinned trusted exports. R7 re-scores archived CPU tensors.
"""
import argparse
import json
from pathlib import Path

from .practical_device import require
from .practical_launch import digest
from .t06_gemm_proof import _fields, _int
from .t07_selection import POLICY, digest as pin
from .t08_campaign import identity, members
from .t08_protocol import load, prefix
from .t08_study import timing_scene, validate, scene_roles, work_plan


def _enrolled(job, profile, manifest, case):
    """An internally consistent actor is not necessarily the enrolled role."""
    from .t08_plan import DIAGNOSTIC_FLAGS, enrolled_flags
    actual=job["work"]
    require(type(actual["checkpoint"]) is str and actual["checkpoint"], "missing recorded checkpoint path")
    expected,schedule,_,joint=work_plan(actual["checkpoint"],manifest,profile,case,job["actor"],job["role"])
    # Older protocols omitted switches that did not yet exist. Explicit
    # observed policies and all other plan fields must still agree exactly.
    recorded=enrolled_flags(actual["options"])
    for k in DIAGNOSTIC_FLAGS:
        if k not in recorded:
            del expected["options"][k]
    _fields(job,dict(schema="t08.job.v1",arm=profile["arm"],model=profile["model"],joint=joint,
                     seconds=profile.get("seconds",900),precision=POLICY), "archive enrolled job")
    require(pin(actual)==pin(expected) and pin(job["expected"])==pin(schedule),
            "archived work or schedule differs from enrolled role")
    if job["actor"]=="hf":
        from .t08_offload import validate_plan
        require(job.get("offload",False) is profile.get("large",False),"wrong offload mode")
        validate_plan(job)
        require(pin(job["reference_case"])==pin(case)
                and pin(job["reference_manifest"])==pin(manifest)==job["reference_sha256"],
                "unbound archived reference")
    return recorded


def _rank(run, spec, job, index, row, uid, pid, *, manifest, physical, result):
    """Receipt identity, stage ownership, drain and optional fusion metadata."""
    from .t08_plan import check_policies
    from .t08_protocol import logical_devices
    from .t08_cli_trace import _entries, _cli_trace, archived_schedule
    from itertools import chain
    start = sum(spec["layer_counts"][:index])
    stop = start + spec["layer_counts"][index]
    planned = job["ranks"][index]
    _fields(planned, dict(rank=index, begin=start, end=stop), "archive rank plan")
    require(_int(pid), "invalid sealed rank PID")
    _fields(row, dict(rank=index, pid=pid, layers=list(range(start, stop)),
                      device="cpu" if spec["device"]=="cpu" else "cuda:0"), "archive rank")
    limits={k:spec[k] for k in ("max_active", "max_batch_size", "prefill_chunk_tokens", "max_context_tokens",
                                "page_size", "page_count", "max_work_item_tokens", "top_k", "max_inflight")}
    path=run / f"rank-{index}.jsonl"
    stream=_cli_trace(_entries(path, uid, index, last_rank=len(spec["layer_counts"])-1), spec, index)
    opened=next(stream,None)
    _fields(opened, dict(event="rank_open", rank=index, pid=pid, session=uid, layer_start=start,
                         logical_device=logical_devices(spec)[index], limits=limits,
                         layer_stop=stop, precision="torch.bfloat16", local_device=row["device"],
                         host_weight_bytes=row["loaded_weight_bytes"], fusions=spec["options"]["fusions"],
                         attention_mode=spec["options"]["attention_mode"],
                         requestwise_linear=spec["options"]["requestwise_linear"]), "archive rank open")
    require(_int(row["loaded_weight_bytes"]) and pin(opened["local_weights"])==planned["weight_roles"],
            "different sealed weight ownership")
    check_policies(opened, spec["options"], legacy=job["mode"]=="cpu")
    if spec["device"]=="cpu":
        _fields(planned,dict(budget=dict(host_weight_bytes=row["loaded_weight_bytes"],storage="cpu_resident")),
                "archive CPU storage")
    try:
        entries = chain((opened,), stream)
        if spec["device"] == "cpu" and not spec["options"]["fusions"]:
            from .t08_archive_cpu import checked_cpu_entries
            from .t08_model import _geometry
            _fields(manifest, dict(geometry=_geometry(manifest["config"])), "CPU manifest geometry")
            from .t08_kv_receipts import checked_cpu_pages
            entries = checked_cpu_pages(checked_cpu_entries(entries, spec, manifest), limits)
        archived_schedule(entries,spec,index,physical,result,manifest["config"],limits)
    except (KeyError, IndexError, StopIteration, TypeError) as error:
        raise ValueError("incomplete archived CLI evidence") from error
    if spec["options"]["fusions"] or spec["device"]=="cuda":
        from .t08_archive_physical import check_rank
        check_rank(run, spec, manifest, planned, row)


def _actor(path,job,report,seen,*,manifest=None):
    from .t08_actors import claim_session
    from .t08_plan import ordinary_controls
    require(pin(load(path/"actor.json"))==pin(job) and job.get("qualification") is False
            and report.get("qualification") is False, "different sealed actor or qualification")
    ordinary_controls(job["work"])
    uid=claim_session(path,job,seen)
    cpu=job["mode"]=="cpu"
    base=path if cpu else path/"session"
    actor,role=job["actor"],job["role"]
    pids=None
    if cpu and actor=="hf":
        require((path/"hf.pt").is_file() and pin(load(path/"hf.provenance.json"))==report["provenance"],
                "missing sealed CPU reference")
        return
    spec=load(base/"job.json")
    require(spec["session"] == uid, "changed sealed session")
    if cpu:
        require(pin(spec)==pin(dict(job["work"],output=spec["output"],session=uid)),
                "different CPU work")
    else:
        from .t08_replay import inspect_identity
        policies=report["service_grant" if actor=="service" else "session_grants"]
        _,pids=inspect_identity(path,job,permit_sha256=policies[uid])
        if actor=="hf":
            require(pin(load(base/"hf.provenance.json"))==report["provenance"],"foreign reference")
            return
    run=base/"run"
    if actor=="service":
        from .t08_client import validate as receipts
        from .t08_timing_trace import bind_service
        bind_service(job, manifest)
        result=receipts(run,spec,expected=job["expected_tokens"],requests=job["clients"],pids=pids,
                        manifest=manifest)
        require(pin(result)==pin(report["timing"]),"different timing receipts")
        return
    physical=report["physical"][actor][role]
    ranks=physical["ranks"]
    count=len(spec["layer_counts"])
    result=load(run/"result.json")
    from .t08_event_fields import validate_result
    validate_result(result, False)
    _fields(physical, dict(session=uid, passed=True, qualification=False, rank_count=count,
                           steps=result["steps"], microbatches=result["microbatches"]), "archive physical report")
    require(result["session"]==uid and result["drained"] is True and _int(result["steps"])
            and _int(result["microbatches"]) and len(ranks)==len(job["ranks"])==count,
            "incomplete role or drain")
    if cpu and count>1 and not spec.get("local"):
        from .t08_event_fields import validate_group
        pids = validate_group(load(run/"group.json"), uid, count)
    require({f.name for f in run.glob("rank-*.jsonl")} == {f"rank-{i}.jsonl" for i in range(count)},
            "wrong sealed rank set")
    for i,row in enumerate(ranks):
        _rank(run, spec, job, i, row, uid, row["pid"] if pids is None else pids[i],
              manifest=manifest, physical=physical, result=result)


def _service_expected(target, jobs, report, actor):
    """Bind loopback expectations to the separately sealed free-ordinary actor."""
    from .t08_actors import raw_dir
    role="free-ordinary"
    job=next(j for j in jobs if (j["actor"],j["role"])==(actor,role))
    scored=report["pairs"][role]["hf_"+actor]
    _fields(scored,dict(passed=True,practical=True),"archive free-ordinary score")
    _fields(scored["service"],dict(eligible=True,status="PASS"),"archive service eligibility")
    requests=job["case"]["requests"]
    actual=load(raw_dir(target,job)/"result.json")["requests"]
    require(type(actual) is list and len(actual)==len(requests) and all(_int(r["id"]) for r in actual)
            and {r["id"] for r in actual}==set(range(1,len(requests)+1))
            and set(scored["deliveries"])=={r["id"] for r in requests},
            "missing archived free-ordinary owner")
    by_id={r["id"]:r for r in actual}
    expected=[]
    for i,request in enumerate(requests,1):
        delivery=scored["deliveries"][request["id"]]
        tokens=delivery["candidate_tokens"]
        require(type(tokens) is list and len(tokens)==1+len(request["forced_ids"])
                and all(_int(token,0) for token in tokens) and delivery["stop"]=="finished",
                "missing archived candidate trajectory")
        _fields(by_id[i],dict(status="finished",tokens=tokens),"archive free-ordinary result")
        expected.append(tokens)
    return expected


def _rescore(target, jobs, report, manifest):
    """A consistent index cannot turn a failed numerical scene into a success."""
    import torch
    from .practical_score import check_reference
    from .t08_actors import folder, raw_dir
    from .t08_review import assess
    from .t08_score import extract
    from .t08_policy import require_panel
    hf_job=jobs[0]
    case=hf_job["case"]
    vocab=manifest["config"]["vocab_size"]
    require_panel(report,case)
    base=folder(target,hf_job)
    if hf_job["mode"]!="cpu":
        base=base/"session"
    require((base/"hf.pt").is_file() and not (base/"hf.pt").is_symlink(), "missing HF record")
    raw=torch.load(base/"hf.pt",map_location="cpu",weights_only=True)
    check_reference(raw,{r["id"]:r for r in case["requests"]},vocab)
    paths={}
    caps={}
    for job in jobs[1:]:
        key,role=job["actor"],job["role"]
        spec=job["work"]
        require((key,role) not in paths,"duplicate archived role")
        path=paths[key,role]=raw_dir(target,job)
        caps.setdefault(key,{})[role]=extract(path,case,role,spec["layer_counts"],vocab,
                                             transport=not spec["local"],joint=job["joint"])
    actual=assess(case,raw,caps,report["physical"],paths)
    require(pin(actual)==pin({k:report.get(k) for k in actual}),"raw scores differ from archived verdict")


def quality_case(row, page, chunk):
    prompt, labels = row["prompt"], row["labels"]
    require(len(labels) >= 2 and prompt, "short trajectory needs both phases")
    context = len(prompt) + len(labels)
    chunk = min(chunk, context)
    return dict(schema="cascade.d2.case.v1", case_id="l3-" + row["key"], panel="boundary",
                requests=[dict(id=row["key"], prompt_ids=prompt, forced_ids=labels[:-1])],
                limits=dict(max_active=1, max_batch_requests=1, max_batch_tokens=chunk,
                            prefill_chunk_tokens=chunk, page_size=page,
                            page_count=(context + page - 1)//page, max_context_tokens=context))


QUALITY = "cascade.t08.quality.v2"


def quality_reader():
    """Use identical code at registration and in the independently installed reader."""
    from .t08_l3_replay import identity as scoring_identity
    # The reader uses lazy imports, including the wheel and registration checks.
    # Seal the tools package by relative name so moving an intact install is safe.
    package = Path(__file__).resolve().parent
    readers = {}
    for path in sorted(package.rglob("*.py")):
        require(path.is_file() and not path.is_symlink(), "invalid reader source")
        readers[path.relative_to(package).as_posix()] = digest(path)
    return pin(dict(scoring=scoring_identity(), readers=readers))


def _hex(value, width=64):
    return type(value) is str and len(value) == width and all(c in "0123456789abcdef" for c in value)


def _anchored(path, expected):
    require(_hex(expected) and path.is_file() and not path.is_symlink()
            and digest(path) == expected, "untrusted quality input " + path.name)
    data = load(path)
    require(digest(path) == expected, "quality input changed " + path.name)
    return data


def quality_sources(script, panel, panel_sha256, release, release_sha256, model_pins):
    """Verify original bytes. No dependency on paths under the original installation."""
    from .t08_l3 import panel as validate_panel
    doc = _anchored(release, release_sha256)
    key = doc["files"]["model-pins.json"]
    locks = _anchored(model_pins, key["sha256"])
    require(model_pins.stat().st_size == key["bytes"] and script.is_file()
            and not script.is_symlink(), "untrusted script or model lock")
    return dict(script_sha256=digest(script), panel=validate_panel(_anchored(panel, panel_sha256)),
                panel_sha256=panel_sha256, release=doc, release_sha256=release_sha256,
                lock=locks, lock_sha256=key["sha256"])


def check_enrollment(binding, profile, manifest, *, panel, script_sha256, panel_sha256,
                     release, release_sha256, lock, lock_sha256):
    """Cross-check the pinned registration, release records and full input identity."""
    from .t08_deployment import wheel_name
    require(binding.get("schema") == QUALITY and binding["qualification"] is False
            and binding["quality_decision"] is None and binding["reader"] == quality_reader()
            and binding["script"] == script_sha256 and binding["panel"] == panel_sha256,
            "quality script, reader or panel changed")
    v = release["src"]
    wheel = release["files"][wheel_name(release)]["sha256"]
    require(type(v) is list and len(v) == 2 and all(_hex(value, 40) for value in v)
            and all(_hex(x) for x in (wheel, release_sha256, script_sha256, panel_sha256, lock_sha256))
            and release["files"]["model-pins.json"]["sha256"] == lock_sha256, "incomplete deployment pins")
    proof = binding["kit"]
    require(set(proof) == {"version","release","wheel","software","checkpoint","model_lock"}
            and proof["release"] == release_sha256 and proof["version"] == v and proof["wheel"] == wheel
            and type(proof["software"]) is dict and type(proof["software"].get("python")) is str
            and proof["software"]["python"].strip(), "registration release mismatch")
    model = lock[profile["model"]]
    require(proof["model_lock"] == pin(model) and Path(proof["checkpoint"]).name == model["name"]
            and binding["model"] == pin(manifest) and binding["profile"] == pin(profile)
            and set(model["files"]) == set(manifest["files"]) and model["files"]
            and all((p["bytes"],p["sha256"]) == (manifest["files"][n]["bytes"],
                    manifest["files"][n]["sha256"]) for n,p in model["files"].items()),
            "unbound model, checkpoint or profile")
    cfg = manifest["config"]
    require(profile["device"] == "cuda" and profile["scope"] == "diagnostic"
            and len(profile["layer_counts"]) == len(profile["cases"]) == len(profile["topology"]["devices"]) == 1
            and validate(profile,cfg) == ["teacher-ordinary","free-ordinary"], "wrong quality scope")
    tok = manifest["tokenizer"]
    template = tok["template_sha256"]
    stops = (manifest["generation_config"] or {}).get("eos_token_id", cfg.get("eos_token_id"))
    stops = stops if type(stops) is list else [stops]
    require(tok["mode"] == "local" and _hex(binding["template"])
            and (tok["external_templates"] or template == binding["template"])
            and binding["eos"] == stops and stops, "template or EOS mismatch")
    encoded = binding["encoded"]
    ids = list(stops)
    for row, task in zip(encoded, panel["items"], strict=True):
        labels = row["labels"]
        require(row["key"] == task["id"] and row["task"] == task["kind"]
                and row["expected"] == task["target"] and row["prompt"]
                and row["limit"] == task.get("max_new_tokens",panel["max_new_tokens"])
                and len(labels) >= 2 and labels[-1] in stops and not set(stops).intersection(labels[:-1]),
                "quality task or label mismatch")
        ids.extend(row["prompt"] + labels)
    enrolled = binding["tokenizer"]
    require(type(enrolled["tokenizer"]) is str and enrolled["tokenizer"] and _hex(enrolled["vocab_sha256"])
            and all(type(i) is int and 0 <= i < cfg["vocab_size"] for i in ids)
            and 0 < enrolled["size"] <= cfg["vocab_size"] and enrolled["tokens"] == len(ids)
            and enrolled["ids_sha256"] == pin(ids), "tokenizer receipt mismatch")
    row = binding["item"]
    case, = profile["cases"]
    require(sum(pin(item) == pin(row) for item in encoded) == 1
            and pin(case) == pin(quality_case(row, panel["page_size"], panel["prefill_chunk_tokens"])), "wrong selected task")
    return proof


def check_registration(binding, profile, manifest, plan, ident, **sources):
    proof = check_enrollment(binding, profile, manifest, **sources)
    require(type(plan) is list and len(plan) == len(profile["cases"]), "wrong plan length")
    for jobs,case in zip(plan,profile["cases"],strict=True):
        roles = profile["roles"]
        require([(j["actor"], j["role"]) for j in jobs] ==
                [("hf",roles[0])] + [("single",r) for r in roles], "incomplete quality role set")
        for job in jobs:
            installed = job.get("installation")
            require(type(installed) is dict
                    and set(installed) == {"version","release","wheel","software","python","isolated"}
                    and all(pin(installed[k]) == pin(proof[k])
                    for k in ("version","release","wheel","software")), "unregistered role installation")
            require(pin(installed) == ident["environment"] and installed["isolated"] is True
                    and installed["python"] == proof["software"]["python"]
                    and job["work"]["checkpoint"] == proof["checkpoint"]
                    and job["scene"] == case["case_id"] and pin(job["case"]) == pin(case)
                    and job["model"] == profile["model"] and job["mode"] == "pipeline"
                    and job["inputs"] == dict(case=pin(case),profile=pin(profile),manifest=pin(manifest)),
                    "unbound quality actor or environment")
    _check_campaign(profile,manifest,plan,ident)


def _check_campaign(profile,manifest,panel,ident):
    require(panel and all(panel), "empty campaign scene")
    binding=identity(profile,manifest,{},panel[0][0]["installation"])
    binding["authorization"]=ident["authorization"]
    if profile.get("archive")=="shortlist":
        binding["registry"]=ident["registry"]
    if profile["device"]=="cpu":
        require(binding["authorization"]==pin(dict(scope="CPU_ONLY",profile=pin(profile))),
                "foreign CPU study")
    require(pin(binding)==pin(ident) and len(panel)==len(profile["cases"]),"changed campaign")


def audit(root,*,identity_sha256,tip_sha256):
    """Both hashes must be obtained independently of the evidence being checked."""
    from .t08_actors import folder, service_template
    root=Path(root).resolve(strict=True)
    def header(name):
        path=root/(name+".json")
        require(path.is_file() and not path.is_symlink(),"missing or linked archive header")
        return load(path)
    ident=header("identity")
    status=header("summary")
    require(identity_sha256==pin(ident)==status["identity"] and tip_sha256==status["tip"],
            "untrusted archive anchors")
    profile,manifest,panel=header("profile"),header("manifest"),header("plan")
    require(not any((root/n).exists() for n in ("paired-stop.json","comparison-loss.json","numerical-loss.json")),
            "failed panel is not a completed archive")
    roles=validate(profile,manifest["config"])
    _check_campaign(profile,manifest,panel,ident)
    scope="T08_FORMAL" if profile["scope"]=="formal" else "T08_DIAGNOSTIC"
    order=ident["input_order"]
    timed=timing_scene(profile)
    expected={c["case_id"]:scene_roles(profile,c,roles) for c in profile["cases"]}
    actors=["single","cut","pp"] if len(ident["layer_counts"])>1 else ["single"]
    checked=[]
    seen=set()
    generations=set()
    def scene(base,identity_row,cert):
        index=len(checked)
        jobs=panel[index]
        case=profile["cases"][index]
        key=order[index]
        target=base/cert["attempt"]
        require(cert["plan"]==pin(jobs) and cert["files"]==members(base,target),
                "changed plan or unsealed attempt")
        report=load(target/"report.json")
        require(set(report["physical"]) == set(actors)
                and all(set(group)==set(expected[key]) for group in report["physical"].values()),
                "unrelated archived role")
        require(pin(report)==cert["result"] and report["passed"] is True and report["qualification"] is False and
                pin({k:v for k,v in report.items() if k not in ("timing","service_grant")})==
                pin(load(target/"numerical.json")),"incomplete or inconsistent numerical seal")
        assignment=[("hf",expected[key][0])]+[(a,r) for r in expected[key] for a in actors]
        require([(j["actor"],j["role"]) for j in jobs]==assignment,"role order changed")
        for job in jobs:
            require(job["scene"]==key and pin(job["case"])==pin(case) and
                    pin(job["installation"])==identity_row["environment"] and
                    job["mode"]==("cpu" if profile["device"]=="cpu" else "pipeline") and
                    job["inputs"]==dict(case=pin(case),profile=pin(profile),manifest=pin(manifest)),
                    "unrelated panel input")
            generations.add(_enrolled(job,profile,manifest,case))
            require(len(generations)==1, "mixed archived policy generations")
            _actor(folder(target,job),job,report,seen,manifest=manifest)
        _rescore(target,jobs,report,manifest)
        require(("timing" in report)==(target/"timing").exists()==(key==timed),
                "missing or unexpected service")
        if key==timed:
            actor,template=service_template(jobs)
            tokens=_service_expected(target,jobs,report,actor)
            _actor(target/"timing",dict(template,expected_tokens=tokens),report,seen,
                   manifest=manifest)
        checked.append(pin(cert))
        return True
    n=prefix(root,ident,order,scene,scope=scope,roles=expected)
    require(n==len(order) and checked[-1]==tip_sha256 and pin(status)==pin(dict(
            scope=scope,device=ident["mode"],cases=n,requests=sum(len(c["requests"]) for c in profile["cases"]),
            roles=sum(map(len,expected.values())),qualification=False,identity=identity_sha256,tip=tip_sha256)),
            "unsealed archive summary")
    return dict(scope="READ_ONLY_RECEIPTS",identity=identity_sha256,tip=tip_sha256,cases=n,
                sessions=len(seen),timed=timed,numerical_reexecution=False,raw_scores_recomputed=True,
                numerical_policy=ident["numerical_policy"],qualification=False)


def main():
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("root",type=Path)
    p.add_argument("--identity-sha256",required=True)
    p.add_argument("--tip-sha256",required=True)
    print(json.dumps(audit(**vars(p.parse_args()))))


if __name__=="__main__":
    main()
