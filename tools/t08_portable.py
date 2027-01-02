"""Move one diagnostic's externally anchored evidence. No launch or numerical approval."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
from zipfile import ZipFile, BadZipFile

from .practical_device import require
from .practical_launch import digest
from .t07_selection import digest as pin
from . import t08_archive as archive
from . import t08_incident as incident
from .t08_protocol import load
from .t08_policy import VERSION


HEADERS = ("profile", "manifest", "plan", "identity")
COMMON = ("binding", "script", "panel", "release", "model", "profile", "plan", "identity", "archive")
GUIDE = b"""T08 internal evidence. Keep the independent anchors outside this directory.
On a trusted machine use the same installed release and tools.t08_portable verify
with the original anchors, their independent SHA256 and the package digest.
Never execute the copied script before independent verification.
For a success export use --extract NEW_DIR, then t08_archive and quality8.py review.
For a failure retain the private original separately and review the incident only.
Integrity does not certify numerical results, cleanup, authorization or billing.
"""


def _file(path):
    require(path.is_file() and not path.is_symlink() and path.absolute() == path.resolve(),
            "missing or linked evidence " + path.name)
    return path


def _meta(path):
    return dict(sha256=digest(_file(path)), bytes=path.stat().st_size)


def _names(failed):
    return {k+".json" for k in HEADERS} | {"profile.original.json", "binding.json", "quality8.py",
            "panel.json", "release.json", "model-pins.json", "README.txt"} | (
            {"incident.zip", "observation.json"} if failed else {"success.zip"})


def _paths(bundle, failed):
    require(bundle.is_dir() and bundle.absolute() == bundle.resolve() and
            {p.name for p in bundle.iterdir()} == _names(failed), "wrong portable members")
    return {n:bundle/n for n in sorted(_names(failed))}


def _pins(path, expected, bundle):
    require(not path.resolve().is_relative_to(bundle.resolve()), "keep anchors separate")
    values = archive._anchored(_file(path), expected)
    keys = set(COMMON) | ({"observation"} if "observation" in values else {"tip"})
    require(type(values) is dict and set(values) == keys and all(archive._hex(v) for v in values.values()),
            "missing, mixed or invalid portable anchors")
    return values


def _registered(bundle, pins):
    proof = archive._anchored(bundle["binding.json"], pins["binding"])
    require(digest(bundle["quality8.py"]) == pins["script"], "unapproved script")
    kw = archive.quality_sources(bundle["quality8.py"],bundle["panel.json"],pins["panel"],
                                 bundle["release.json"],pins["release"],bundle["model-pins.json"])
    profile,manifest,plan,ident = [load(bundle[name+".json"]) for name in HEADERS]
    require(pin(profile) == pins["profile"] == pin(load(bundle["profile.original.json"]))
            and pin(manifest) == pins["model"] and pin(plan) == pins["plan"]
            and pin(ident) == pins["identity"], "wrong portable campaign headers")
    archive.check_registration(proof,profile,manifest,plan,ident,**kw)
    return profile,plan


def _failure(bundle, pins, inventory):
    zpath = bundle["incident.zip"]
    result = incident.review(zpath,pins["archive"])
    receipt = bundle["observation.json"]
    require(digest(receipt) == pins["observation"], "wrong external observation")
    with ZipFile(zpath) as z:
        require(z.read("observation.json") == receipt.read_bytes(), "unrelated incident observation")
        index = incident._read(z.read("index.json"))
    for name in HEADERS:
        n = name+".json"
        require(index["source"].get(n) == inventory[n], "incident campaign mismatch " + n)
    return dict(exit_state=result["exit_state"], attempt=result["observation"]["attempt"],
                recorded_scores=result["recorded_scores"] is not None,success_certificate=False)


def _scene_member(name, attempt, jobs):
    parts = name.split("/")
    require(parts[0] == attempt and all(p and p not in (".","..") and "\\" not in p and ":" not in p
                                        for p in parts), "invalid scene path")
    if len(parts) == 2:
        return parts[-1] in ("report.json","numerical.json")
    if len(parts) < 4 or tuple(parts[1:3]) not in {(j["actor"],j["role"]) for j in jobs}:
        return False
    if len(parts) == 4:
        return parts[-1] == "actor.json"
    if parts[3] != "session":
        return False
    if len(parts) == 5:
        return (parts[-1] in ("job.json","plan.json","monitor.jsonl","started.json",
                              "completed.json","drain.json","rendezvous")
                or (parts[1] == "hf" and parts[-1] in ("hf.pt","hf.json","hf.provenance.json"))
                or re.fullmatch(r"rank-\d+\.(?:binding|log|(?:complete|precision|memory|peak)\.json)",parts[-1]))
    return (len(parts)==6 and parts[4]=="run" and parts[1]=="single" and
            (parts[5]=="result.json" or re.fullmatch(r"rank-\d+\.jsonl|logits-\d+\.pt",parts[5])))


def _safe_document(value, *, rank=False):
    """No grant document, key material or authorization evidence in a transport."""
    if type(value) is dict:
        for k,v in value.items():
            require(k.lower() not in {"password","private_key","secret","credential","credentials",
                                       "api_key","access_token","permit"}, "private record")
            if k.lower() == "evidence":
                # A numerical decision contains only the digest of the compared rows.
                require(k == "evidence" and archive._hex(v) and value.get("version") == VERSION
                        and {"case","role","phases","reference"} <= value.keys(),
                        "private evidence or invalid numerical digest")
            if k == "authorization" and type(v) is dict:
                # A sealed rank policy excludes the evidence file and its location.
                require(rank and set(v) <= {"basis","target","uuids","host_memory_mib","starts_at",
                        "expires_at","allow_direct","unmanaged_host","evidence_sha256"}, "private authorization")
            _safe_document(v)
    elif type(value) is list:
        for v in value:
            _safe_document(v)


def _success(bundle, pins, inventory, profile, plan, extract):
    zpath = bundle["success.zip"]
    require(inventory["success.zip"]["sha256"] == pins["archive"], "wrong export bytes")
    with ZipFile(zpath) as z:
        cert_name = "000000.certificate.json"
        cert = incident._read(z.read(cert_name))
        summary = incident._read(z.read("summary.json"))
        jobs, = plan
        attempt = cert["attempt"]
        require(pin(cert) == pins["tip"] == summary["tip"]
                and pins["identity"] == cert["identity"] == summary["identity"] == cert["previous"]
                and cert["plan"] == pin(jobs) and cert["drained"] is True
                and cert["case"] == profile["cases"][0]["case_id"]
                and cert["roles"] == profile["roles"] and summary["qualification"] is False
                and cert["scope"] == summary["scope"] == "T08_DIAGNOSTIC"
                and re.fullmatch("attempt-[0-9a-f]{32}",attempt), "wrong final scene")
        seals = cert["files"]
        headers = {k+".json" for k in HEADERS}
        expected = headers | {cert_name,"summary.json"} | set(seals)
        require(sorted(expected) == sorted(z.namelist()) and all(
                _scene_member(n, attempt, jobs) for n in seals), "unexpected export members")
        for j in jobs:
            key = "/".join((attempt,j["actor"],j["role"],"actor.json"))
            require(pin(incident._read(z.read(key))) == pin(j), "unrelated sealed actor")
        require(pin(incident._read(z.read(attempt+"/report.json"))) == cert["result"], "changed report")
        if extract is not None:
            require(not extract.resolve().is_relative_to(zpath.parent.resolve()) and not extract.is_symlink()
                    and shutil.disk_usage(extract.parent).free > sum(i.file_size for i in z.infolist()),
                    "new independent extraction space required")
            extract.mkdir(mode=0o700)
        for name in sorted(expected):
            info = z.getinfo(name)
            require(((info.external_attr >> 16) & 0o170000) in (0,0o100000), "non-file member")
            if name.endswith((".json",".binding")):
                _safe_document(incident._read(z.read(name)), rank=name.endswith(".binding"))
            h = sha256()
            with z.open(name) as stream:
                for block in iter(lambda: stream.read(4<<20),b""):
                    h.update(block)
            if name in headers or name in seals:
                raw = inventory[name]["sha256"] if name in headers else seals[name]
                require(h.hexdigest() == raw, "changed ZIP member " + name)
            if extract is not None:
                dst = extract/name
                dst.parent.mkdir(parents=True,mode=0o700,exist_ok=True)
                with z.open(name) as src, dst.open("xb") as out:
                    shutil.copyfileobj(src,out,length=4<<20)
                require(digest(dst) == h.hexdigest(), "changed extraction")
    return dict(attempt=attempt,tip=pins["tip"],roles=len(jobs),numerical_review_required=True)


def _check(paths, pins, inventory, extract=None):
    for name,path in paths.items():
        if name.endswith(".json"):
            _safe_document(load(path))
    profile,plan = _registered(paths,pins)
    if "observation" in pins:
        require(extract is None, "no success extraction for an incident")
        evidence = _failure(paths,pins,inventory)
    else:
        evidence = _success(paths,pins,inventory,profile,plan,extract)
    require(all(_meta(path) == inventory[n] for n,path in paths.items()), "evidence changed during review")
    return dict(scope="transport-only",qualification=False,numerical_approval=False,
                evidence=evidence,bundle_sha256=pin(inventory),members=inventory)


def pack(a):
    """Validate sources before writing to a new, independent destination."""
    pins = _pins(a.anchors,a.anchors_sha256,a.out)
    failed = "observation" in pins
    require(failed == (a.observation is not None), "wrong incident inputs")
    files = {"binding.json":a.registration/"binding.json",
             "profile.original.json":a.registration/"profile.json",
             "quality8.py":a.script, "panel.json":a.panel,
             "release.json":a.kit/"release.json","model-pins.json":a.kit/"model-pins.json"}
    files.update({k+".json":a.work/(k+".json") for k in HEADERS})
    if failed:
        files.update({"observation.json":a.observation,"incident.zip":a.archive})
    else:
        files["success.zip"] = a.archive
    require(not a.out.exists() and a.out.absolute()==a.out.resolve()
            and all(not a.out.resolve().is_relative_to(p.resolve()) for p in
                    (a.work,a.registration,a.kit)), "use a new separate package directory")
    inv = {n:_meta(path) for n,path in files.items()}
    inv["README.txt"] = dict(bytes=len(GUIDE),sha256=sha256(GUIDE).hexdigest())
    result = _check(files,pins,inv)
    require(shutil.disk_usage(a.out.parent).free > sum(v["bytes"] for v in inv.values()),
            "insufficient package destination space")
    a.out.mkdir(mode=0o700)
    for name,path in files.items():
        with _file(path).open("rb") as src, (a.out/name).open("xb") as dst:
            shutil.copyfileobj(src,dst,length=4<<20)
    with (a.out/"README.txt").open("xb") as f:
        f.write(GUIDE)
    paths = _paths(a.out,failed)
    require({n:_meta(p) for n,p in paths.items()} == inv and
            digest(_file(a.anchors)) == a.anchors_sha256, "changed during packaging")
    return result


def verify(a):
    """Check all raw bytes against an external package pin before any extraction."""
    pins = _pins(a.anchors,a.anchors_sha256,a.bundle)
    paths = _paths(a.bundle,"observation" in pins)
    inv = {n:_meta(p) for n,p in paths.items()}
    require(pin(inv) == a.bundle_sha256 and paths["README.txt"].read_bytes() == GUIDE,
            "package digest mismatch")
    result = _check(paths,pins,inv,a.extract)
    require(_paths(a.bundle,"observation" in pins)==paths and
            digest(_file(a.anchors)) == a.anchors_sha256, "portable inputs changed")
    return result


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    subs = cli.add_subparsers(dest="command",required=True)
    for action in ("pack","verify"):
        sub = subs.add_parser(action,allow_abbrev=False)
        sub.add_argument("--anchors",type=Path,required=True)
        sub.add_argument("--anchors-sha256",required=True)
        if action == "pack":
            for key in ("registration","panel","script","kit","work","archive","out"):
                sub.add_argument("--"+key,type=Path,required=True)
            sub.add_argument("--observation",type=Path)
        else:
            sub.add_argument("--bundle",type=Path,required=True)
            sub.add_argument("--bundle-sha256",required=True)
            sub.add_argument("--extract",type=Path)
    a = cli.parse_args(argv)
    try:
        result = (pack if a.command == "pack" else verify)(a)
    except (ValueError,TypeError,KeyError,OSError,AttributeError,IndexError,RuntimeError,BadZipFile) as e:
        cli.error("portable evidence refused: "+str(e))
    print(json.dumps(result,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
