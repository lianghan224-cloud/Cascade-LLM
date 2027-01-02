"""Non-admitting forensic copy of ONE closed T08 attempt. Never imports a checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from uuid import uuid4
from zipfile import ZIP_STORED, ZipFile

from .practical_device import require
from .practical_launch import digest
from .t07_selection import digest as pin
from .t07_scenes import ROLES
from .t08_model import _unique
from .t08_policy import decision, VERSION

LEGACY = "cascade.t08.incident.v1"
SCHEMA = "cascade.t08.incident.v2"
SESSION = ("job.json","plan.json","started.json","failure.json","drain.json","completed.json")
OBSERVATION = "cascade.t08.incident.observation.v1"
OVERHEAD = 1 << 20  # bounded receipt, inventory and ZIP directory; no tensor payload
ROOT = ("profile.json", "manifest.json", "plan.json", "identity.json", "summary.json")
ATTEMPT = ("numerical.json", "report.json")
ROLES_FILES = ("actor.json", "run.log", "hf.provenance.json", "hf.pt", "run/result.json",
               "session/hf.provenance.json", "session/hf.pt", "session/run/result.json")


def _read(data):
    def reject(_):
        raise ValueError("non-finite incident data")
    return json.loads(data, object_pairs_hook=_unique, parse_constant=reject)


def _seal(data):
    return hashlib.sha256(data).hexdigest()


def _hex(value):
    return type(value) is str and re.fullmatch("[a-f0-9]{64}", value)


def _receipt(data):
    row = _read(data)
    require(type(row) is dict and set(row) == {"schema","attempt","phase","exit_code","elapsed_ns","cleanup"}
            and row["schema"] == OBSERVATION and type(row["attempt"]) is str
            and re.fullmatch("attempt-[0-9a-f]{32}",row["attempt"])
            and row["phase"] in ("actor","numerical","review","export","cleanup","unknown")
            and row["cleanup"] in ("confirmed","failed","unknown")
            and (row["elapsed_ns"] is None or type(row["elapsed_ns"]) is int and row["elapsed_ns"] >= 0),
            "invalid incident receipt")
    code = row["exit_code"]
    require((code is None and row["cleanup"] == "unknown") or type(code) is int and code != 0,
            "no observed failure or unconfirmed cleanup")
    return row


def _score(data):
    """Replay recorded score decisions, not inference, service provenance or L1."""
    report = _read(data)
    keys = {"scope","qualification","case","controls","pairs","r7","strict","passed"}
    require(type(report) is dict and keys <= report.keys() <= keys | {
        "edges","physical","provenance","session_grants"} and report["qualification"] is False,
        "not a public T08 numerical record")
    def fields(obj):
        if type(obj) is dict:
            for key, value in obj.items():
                require(not re.search(r"(?i)(authorization|permit|secret|credential|password|private_key|"
                                      r"access_token|api_key|evidence_sha256|allow_direct|unmanaged_host)",key),
                        "sensitive field in numerical evidence")
                fields(value)
        elif type(obj) is list:
            for value in obj:
                fields(value)
    fields(report)
    gate = report["r7"]
    roles = set(report["pairs"])
    arms = report["controls"].keys()
    require(roles and roles <= set(ROLES) and gate["version"] == VERSION and _hex(gate["case"])
            and sorted(roles) == gate["roles"] and arms in ({"single"}, {"single","pp"}),
            "invalid comparison scope")
    comparisons, failed = {}, []
    def check(name, item, role, reference, exact):
        verdict = decision(item["rows"], role=role, reference=reference, exact=exact,
                           case_sha256=gate["case"], service=item.get("service"),
                           different_prefix=item["different_prefix"])
        require(pin(verdict) == pin(item["r7"]) and verdict["passed"] is item["passed"],
                "different recorded verdict")
        comparisons[name] = pin(verdict)
        if not verdict["passed"]:
            failed.append(name)
    pairs = {"hf_single": ("Hf",False)}
    if "pp" in arms:
        pairs.update(hf_pp=("Hf",False), single_pp=("single",True))
    for role, group in report["pairs"].items():
        require(group.keys() == pairs.keys(), "incomplete role")
        for label, result in group.items():
            check(role+"/"+label, result, role, *pairs[label])
    controls = {}
    if {"serial", "serial2"} <= roles:
        controls["repeat"] = ("serial2","serial",True)
    if {"serial", "teacher"} <= roles:
        controls["batch"] = ("teacher","serial",False)
    for role in ("free","teacher"):
        if {role,role+"-ordinary"} <= roles:
            controls["projection_"+role] = (role+"-ordinary","diagnostic",False)
    for arm, record in report["controls"].items():
        require(record["comparisons"].keys() == controls.keys(), "incomplete controls")
        for label, result in record["comparisons"].items():
            check(arm+"/"+label, result, *controls[label])
    full = roles == set(ROLES)
    require(gate["scope"] == ("full" if full else "subset")
            and report["scope"] == ("NUMERICAL_ONLY" if full else "NUMERICAL_SUBSET"), "wrong scope")
    require(comparisons == gate["comparisons"] and sorted(failed) == gate["failed"]
            and gate["passed"] is report["passed"] is (not failed), "wrong recorded gate")
    return dict(scope="recorded-decision-only", failed=sorted(failed), comparisons=comparisons)


def _locations(name):
    for group in ("hf", "single", "cut", "pp"):
        for role in ROLES:
            yield name+"/"+group+"/"+role, group, role
    # A timed service is launched after the numerical gate, outside the actor tree.
    yield name+"/timing", "service", "free-ordinary"


def _members(name, legacy=False):
    names = list(ROOT) + [name+"/"+key for key in ATTEMPT]
    for prefix, actor, _ in _locations(name):
        if legacy and actor == "service":
            continue
        names.extend(prefix+"/"+item for item in ROLES_FILES)
        if not legacy:
            names.extend(prefix+"/session/"+item for item in SESSION)
    return names


def _files(root, name):
    """An allowlist prevents even traversing unrelated attempts or private directories."""
    result = {}
    for key in _members(name):
        p = root
        for part in key.split("/"):
            p /= part
            require(not p.is_symlink(), "linked evidence")
            if not p.exists():
                break
        else:
            require(p.is_file() and p.resolve().is_relative_to(root), "non-regular evidence")
            result[key] = dict(bytes=p.stat().st_size, sha256=digest(p))
    return result


def _session_id(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{32}",value)


def _evidence(root, row, files):
    """Reduce before export. Never copy exception strings, grants, process maps or worker inputs."""
    def document(name):
        if name not in files:
            return {}
        data = (root/name).read_bytes()
        require(_seal(data)==files[name]["sha256"], "changed session record")
        try:
            value = _read(data)
            return value if type(value) is dict else {}
        except (ValueError, UnicodeError, RecursionError):
            return {}

    def owners(value, ranks):
        return (type(value) is dict and set(value) <= set(ranks) and
                all(type(pid) is int and pid>1 for pid in value.values()) and
                len(set(value.values()))==len(value))

    evidence = {}
    profile = document("profile.json")
    for path, actor, role in _locations(row["attempt"]):
        if not (root/path).is_dir() and not any(k.startswith(path+"/") for k in files):
            continue
        job = document(path+"/actor.json")
        spec, plan, starts, fail, drain, finish = (
            document(path+"/session/"+key) for key in SESSION)
        work = job.get("work")
        mode = job.get("mode")
        device = {"cpu":"cpu","pipeline":"cuda"}.get(mode) if type(mode) is str else None
        if not (device and job.get("actor")==actor and job.get("role")==role and
                job.get("schema")=="t08.job.v1" and job.get("qualification") is False and
                type(work) is dict and work.get("device")==device and
                ("profile.json" not in files or profile.get("device")==device) and
                (mode!="cpu" or not (root/path/"session").exists())):
            mode = "invalid"
        topo = job.get("topology")
        ranks = topo.get("ranks") if type(topo) is dict else None
        if not (type(ranks) is list and ranks and all(type(uid) is str and uid for uid in ranks)
                and len(set(ranks))==len(ranks)):
            ranks = []
        def uid(data):
            value = data.get("session")
            return _seal(value.encode()) if _session_id(value) else None
        bound = False
        if mode=="pipeline" and uid(spec) and type(spec.get("output")) is str:
            original = Path(spec["output"])
            suffix = Path(path)/"session"/"run"
            bound = (original.is_absolute() and ".." not in original.parts and
                     original.parts[-len(suffix.parts):]==suffix.parts and
                     spec.get("init_method")== (original.parent/"rendezvous").as_uri() and
                     pin(spec)==pin(dict(work,device="cuda",session=spec["session"],
                                         output=spec["output"],init_method=spec["init_method"])))
        began = bool(ranks and starts and owners(starts,ranks) and set(starts)==set(ranks))
        rejected = (set(fail)=={"session","error","started"} and type(fail["error"]) is str and
                    owners(fail["started"],ranks) and bool(ranks))
        closed = (set(finish)=={"session","plan_sha256","mode","ranks","devices","qualification"} and
                  finish["mode"]=="pipeline" and finish["plan_sha256"]==pin(job) and
                  finish["ranks"]==ranks and type(finish["devices"]) is dict and
                  set(ranks)<=set(finish["devices"]) and finish["qualification"] is False)
        clean = (set(drain)=={"session","faults"} and type(drain["faults"]) is list and
                 all(type(x) is str for x in drain["faults"]))
        evidence[path]=dict(mode=mode,job=uid(spec) if bound else None,
                            plan=bool(job and pin(plan)==pin(job)),
                            started=pin(starts) if began else None,
                            failure=uid(fail) if rejected else None,
                            owners=pin(fail["started"]) if rejected else None,
                            completed=uid(finish) if closed else None,
                            drain=uid(drain) if clean else None,
                            faults=len(drain["faults"]) if clean else None)
    return evidence


def _sessions(row, files, receipt_sha, evidence):
    """Derive the disposition again from typed facts, never from the operator alone."""
    allowed={path for path,_,_ in _locations(row["attempt"])}
    expected={path for path in allowed if any(k.startswith(path+"/") for k in files)}
    require(type(evidence) is dict and expected<=evidence.keys()<=allowed, "missing incident session")
    sessions, seen, duplicates = {}, set(), set()
    for v in evidence.values():
        require(type(v) is dict and (v.get("job") is None or _hex(v["job"])), "bad incident job")
        if v.get("job") is not None:
            if v["job"] in seen:
                duplicates.add(v["job"])
            seen.add(v["job"])
    for path,v in evidence.items():
        keys={"job","drain","failure","completed","owners","started"}
        require(set(v)==keys | {"mode","plan","faults"} and
                all(v[k] is None or _hex(v[k]) for k in keys) and
                type(v["plan"]) is bool and v["mode"] in ("cpu","pipeline","invalid") and
                (v["faults"] is None or type(v["faults"]) is int and v["faults"]>=0),
                "bad incident facts")
        prefix=path+"/session/"
        sources={k:f for k,f in files.items() if k.startswith(path+"/")}
        has=lambda key:prefix+key+".json" in sources
        require(all(not v[k] or has(k) for k in ("job","plan","started","failure","completed","drain"))
                and (v["mode"]=="invalid" or path+"/actor.json" in sources)
                and (v["faults"] is None or has("drain")) and (not v["owners"] or has("failure")),
                "unbacked session fact")
        uid = v["job"]
        reasons = []
        state = "unknown"
        if v["mode"]=="cpu":
            if any(k.startswith(prefix) for k in sources):
                reasons.append("unexpected CPU session")
            else:
                state = "cpu"
        elif v["mode"]!="pipeline":
            reasons.append("missing or invalid actor or device")
        else:
            if not uid or not v["plan"]:
                reasons.append("invalid job, path or actor binding")
            if uid in duplicates:
                reasons.append("session reused")
            for key in ("job","plan","drain"):
                if not has(key):
                    reasons.append(key+" absent at capture")
            if not v["drain"] or v["drain"]!=uid or v["faults"] is None:
                reasons.append("drain invalid or unrelated")
            if has("failure")==has("completed"):
                reasons.append("missing or conflicting terminal record")
            if has("failure"):
                if not v["failure"] or v["failure"]!=uid or not v["owners"]:
                    reasons.append("failure invalid or unrelated")
                if has("started") and (not v["started"] or v["owners"]!=v["started"]):
                    reasons.append("inconsistent started map")
                if not has("started") and v["owners"]!=pin({}):
                    reasons.append("partial launch or missing started map")
            if has("completed") and (not v["completed"] or v["completed"]!=uid or not v["started"]):
                reasons.append("completion invalid, unrelated or missing starts")
            if v["faults"]:
                reasons.append("supervisor reported drain faults")
                state="drain_failed"
            elif not reasons:
                state=("completed_drained" if has("completed") else
                       "not_started" if v["owners"]==pin({}) else "failed_drained")
        sessions[path]=dict(state=state,reasons=reasons,session_sha256=uid,
            absent=[key for key in SESSION if prefix+key not in sources],
            binding=pin(dict(location=path,observation=receipt_sha,sources=sources,facts=v)))
    return sessions


def _exit(row, sessions, *, legacy):
    states={item["state"] for item in sessions.values()}
    device="unknown"
    if states=={"cpu"}:
        device="not_applicable"
    elif "drain_failed" in states:
        device="failed"
    elif states=={"not_started"}:
        device="not_started"
    elif states and states<={"completed_drained","failed_drained","not_started"} and row["cleanup"]=="confirmed":
        device="confirmed"
    return dict(process_exit="observed" if row["exit_code"] is not None else "unknown",
                exit_code=row["exit_code"],device_drain=device,provider_billing="unknown",
                declared_cleanup=row["cleanup"],legacy_observation_only=legacy,
                cleanup_conflict=row["cleanup"]=="confirmed" and device in ("failed","unknown"),
                retry="new_plan_and_admission_required",automatic_retry=False)


def _index(row, files, receipt_sha, public, *, evidence=None):
    name = row["attempt"]
    required = [*ROOT, *(name+"/"+n for n in ATTEMPT)]
    legacy = evidence is None
    allowed = set(_members(name,legacy))
    require(set(files) <= allowed and all(set(v) == {"bytes","sha256"} and type(v["bytes"]) is int
            and v["bytes"] >= 0 and _hex(v["sha256"]) for v in files.values()), "bad source inventory")
    numerical = files.get(name+"/numerical.json")
    require(public is None or (_hex(public) and numerical and numerical["sha256"] == public),
            "public numerical source missing or changed")
    missing = {key:"absent at capture" for key in required if key not in files}
    index=dict(schema=LEGACY if legacy else SCHEMA, qualification=False, success_certificate=False,
               observation_sha256=receipt_sha,source=files, missing=missing, numerical_sha256=public,
               scope="failure-only; source hashes are not exported payloads")
    if not legacy:
        sessions = _sessions(row,files,receipt_sha,evidence)
        index.update(evidence=evidence,sessions=sessions,exit_state=_exit(row,sessions,legacy=False))
    return index


def review(path, expected):
    """Re-open without the source tree. Only a separately recorded archive hash is admissible."""
    require(_hex(expected) and not path.is_symlink() and digest(path) == expected, "untrusted incident")
    with ZipFile(path) as z:
        names = z.namelist()
        require(names in (["observation.json","index.json"],["observation.json","index.json","numerical.json"])
                and all(i.compress_type == ZIP_STORED for i in z.infolist())
                and sum(i.file_size for i in z.infolist()[:2]) <= OVERHEAD, "wrong incident members")
        receipt = z.read("observation.json")
        row = _receipt(receipt)
        catalog = _read(z.read("index.json"))
        data = z.read("numerical.json") if len(names)==3 else None
        public = _seal(data) if data is not None else None
        legacy=catalog.get("schema")==LEGACY
        evidence=None if legacy else catalog["evidence"]
        require(pin(catalog) == pin(_index(row, catalog["source"], _seal(receipt), public,
                                            evidence=evidence)),
                "changed incident catalog")
        if data is not None:
            require(catalog["source"][row["attempt"]+"/numerical.json"]["bytes"] == len(data),
                    "wrong numerical length")
        scores = _score(data) if data is not None else None
        if row["phase"] == "numerical" and scores is not None:
            require(scores["failed"], "no failure in numerical decision")
    require(digest(path) == expected, "incident changed during review")
    return dict(schema=catalog["schema"], sha256=expected, observation=row, missing=catalog["missing"],
                sessions={} if legacy else catalog["sessions"],
                exit_state=_exit(row,{},legacy=True) if legacy else catalog["exit_state"],
                recorded_scores=scores, qualification=False, success_certificate=False)


def capture(root, receipt, expected, out, *, public_numerical_sha256=None):
    """Copy only typed observation bytes and an explicitly cleared public score original."""
    require(not root.is_symlink() and not receipt.is_symlink() and not out.is_symlink()
            and not out.exists() and not out.resolve().is_relative_to(root.resolve())
            and receipt.stat().st_size <= OVERHEAD, "independent new destination required")
    root = root.resolve(strict=True)
    raw = receipt.read_bytes()
    require(_seal(raw) == expected, "untrusted observation")
    row = _receipt(raw)
    name = row["attempt"]
    attempt = root/name
    require(attempt.is_dir() and not attempt.is_symlink(), "missing attempt")
    files = _files(root,name)
    index = _index(row, files, expected, public_numerical_sha256, evidence=_evidence(root,row,files))
    blob = json.dumps(index,indent=2,allow_nan=False).encode()
    data = None
    if public_numerical_sha256 is not None:
        data = (attempt/"numerical.json").read_bytes()
        require(_seal(data) == public_numerical_sha256, "public record drift")
        _score(data)
    budget = OVERHEAD + (len(data) if data is not None else 0)
    require(len(raw)+len(blob)+4096 <= OVERHEAD and shutil.disk_usage(out.parent).free > budget,
            "insufficient incident reserve")
    tmp = out.with_name(".incident-"+uuid4().hex)
    try:
        with ZipFile(tmp, "x", ZIP_STORED) as z:
            z.writestr("observation.json",raw)
            z.writestr("index.json",blob)
            if data is not None:
                z.writestr("numerical.json",data)
        with tmp.open("r+b") as f:
            os.fsync(f.fileno())
        require(tmp.stat().st_size <= budget and _files(root,name) == files and
                {path for path,_,_ in _locations(name) if (root/path).is_dir()}==index["evidence"].keys()
                and digest(receipt) == expected,
                "source changed during capture")
        result = review(tmp,digest(tmp))
        os.link(tmp,out)
        return result
    finally:
        tmp.unlink(missing_ok=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cmds=cli.add_subparsers(dest="command",required=True)
    take=cmds.add_parser("capture",allow_abbrev=False)
    for arg in ("root","receipt","out"):
        take.add_argument("--"+arg,type=Path,required=True)
    take.add_argument("--receipt-sha256",required=True)
    take.add_argument("--public-numerical-sha256")
    check=cmds.add_parser("review",allow_abbrev=False)
    check.add_argument("--archive",type=Path,required=True)
    check.add_argument("--sha256",required=True)
    a=cli.parse_args()
    if a.command=="capture":
        from .t08_campaign import lock
        require(not (a.root/".owner").is_symlink(), "linked owner lock")
        with lock(a.root):
            result=capture(a.root,a.receipt,a.receipt_sha256,a.out,
                           public_numerical_sha256=a.public_numerical_sha256)
    else:
        result=review(a.archive,a.sha256)
    print(json.dumps(result,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
