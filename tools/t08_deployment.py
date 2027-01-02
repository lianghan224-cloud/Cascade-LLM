"""Verify the frozen install and model before any device inspection."""
import base64
import configparser
import csv
from email.parser import BytesParser
import hashlib
from importlib.metadata import version
import io
from pathlib import Path
import os
import re
import subprocess
import sys
import zipfile

from . import DISTRIBUTION_NAME
from .practical_device import require
from .practical_launch import digest
from .t08_protocol import load
from .t07_campaign_plan import software
from .t07_selection import digest as fingerprint


def verify_files(checkpoint, files):
    """Check the pinned physical files. This is only one part of deployment attestation."""
    for name,meta in files.items():
        p=checkpoint/name
        require(type(meta["bytes"]) is int and p.is_file() and not p.is_symlink()
                and p.resolve().is_relative_to(checkpoint.resolve())
                and p.stat().st_size==meta["bytes"] and digest(p)==meta["sha256"],
                "unverified model member "+name)


LOCKS = {"dependencies.json", "requirements.lock", "model-pins.json"}
BOOTSTRAP = {"kit.py", "site.template.json", "permit.template.json"}


_WHEEL_PREFIX = DISTRIBUTION_NAME.replace("-", "_") + "-"


def wheel_name(info):
    name = info["wheel"]
    require(type(name) is str and re.fullmatch(
        re.escape(_WHEEL_PREFIX) + r"[0-9][a-zA-Z0-9._+]*-py3-none-any\.whl", name
    ), "bad kit wheel")
    return name


def wheel_contract(wh, read_source, python_files, name, *, archived=False):
    """Reconcile the distribution with the approved source, without importing the wheel."""
    try:
        import tomllib
    except ImportError:  # Python 3.10, pip 24.3.1 from the locked dependency set
        from pip._vendor import tomli as tomllib
    proj = tomllib.loads(read_source("pyproject.toml").decode())
    versions = read_source("deployment/docker/versions.env").decode().splitlines()
    release, = [s.split("=", 1)[1].strip() for s in versions if s.startswith("CASCADE_VERSION=")]
    # Only a digest-bound historical inventory can review the former distribution.
    # Current installs and new receipts always require the current project name.
    project_name = proj["project"]["name"]
    require(project_name == DISTRIBUTION_NAME or (archived and project_name == "cascade-llm"),
            "unexpected project distribution")
    stem = project_name.replace("-", "_") + "-" + release
    require(name == stem+"-py3-none-any.whl", "source and wheel versions disagree")
    dist = stem+".dist-info/"
    entries = wh.namelist()
    payload = set(python_files)
    for package, files in proj["tool"]["setuptools"]["package-data"].items():
        payload.update(package.replace(".", "/")+"/"+key for key in files)
    required = {"METADATA", "RECORD", "WHEEL", "entry_points.txt"}
    # Earlier snapshots do not declare notices. Never accept arbitrary dist-info files.
    notices = proj["tool"]["setuptools"].get("license-files", [])
    require(notices in ([], ["NOTICE"]), "unsupported wheel notice policy")
    required.update(notices)
    actual = {key[len(dist):] for key in entries if key.startswith(dist)}
    require(required <= actual <= required | {"top_level.txt"} and python_files
            and len(entries) == len(set(entries)) and set(entries) == payload | {dist+k for k in actual},
            "wheel package member drift")
    metadata = BytesParser().parsebytes(wh.read(dist+"METADATA"))
    require(metadata.get_all("License-File", []) == notices, "wheel notice metadata drift")
    if notices:
        statement = proj["project"]["license"]["text"]
        require(statement.strip() and metadata.get_all("License") == [statement],
                "wheel rights statement drift")
        for notice in notices:
            data = read_source(notice)
            require(data.strip() and wh.read(dist+notice) == data, "wheel notice drift")
    wheel = BytesParser().parsebytes(wh.read(dist+"WHEEL"))
    require(metadata.get_all("Name") == [project_name]
            and metadata.get_all("Version") == [release] and wheel.get_all("Tag") == ["py3-none-any"]
            and wheel.get_all("Root-Is-Purelib") == ["true"], "wheel version or ABI drift")
    points = configparser.ConfigParser(interpolation=None)
    points.optionxform = str
    points.read_string(wh.read(dist+"entry_points.txt").decode())
    expected = dict(proj["project"].get("entry-points", {}), console_scripts=proj["project"]["scripts"])
    require(not points.defaults() and {k: dict(points[k]) for k in points.sections()} == expected,
            "wheel entry point drift")
    record = dist+"RECORD"
    rows = list(csv.reader(io.StringIO(wh.read(record).decode())))
    require(len(rows) == len(entries) and {row[0] for row in rows} == set(entries), "incomplete wheel RECORD")
    for key, seal, size in rows:
        if key == record:
            require(not seal and not size, "invalid RECORD self-entry")
            continue
        data = wh.read(key)
        sha = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        require(size == str(len(data)) and seal == "sha256="+sha, "incorrect wheel RECORD "+key)
        if key in payload:
            require(read_source(key) == data, "source/wheel drift "+key)
    return payload


def release_members(kit):
    """Same closed set as deployment/l40s/kit.py:release, before using the install."""
    require(not (kit/"release.json").is_symlink(), "linked release")
    release = load(kit/"release.json")
    require(release["schema"] == "cascade.rental.kit.v1" and release["target"] == "sm89", "unknown release")
    fixed = LOCKS | BOOTSTRAP | {"source.bundle", wheel_name(release)}
    suite = kit/"suite-sm89"
    require(not suite.is_symlink() and not any(p.is_symlink() for p in suite.rglob("*")), "linked suite")
    members = {p.relative_to(kit).as_posix() for p in suite.rglob("*") if p.is_file()}
    require(len(members) == 110 and set(release["files"]) == fixed | members, "incomplete release")
    verify_files(kit, release["files"])
    require(digest(suite/"inputs.json") == release["suite_sha256"], "unbound inputs")
    return release


def clean_checkout(path, expected):
    require(not path.is_symlink() and (path/".git").exists(), "missing checkout "+path.name)
    def git(*args):
        return subprocess.check_output(["git","--no-optional-locks","-C",path,*args],text=True).splitlines()
    require(git("rev-parse","HEAD","HEAD^{tree}")==expected and
            not git("status","--porcelain","--ignored","--untracked-files=all"),
            "dirty source or unbound tree "+path.name)


def attest(root, kit, model, *, live):
    root,kit=root.resolve(),kit.resolve()
    release=release_members(kit)
    require(not (root/"installed.json").is_symlink() and
            load(root/"installed.json")==dict(release=digest(kit/"release.json")),"unknown installation")
    for name in ("src","c8"):
        clean_checkout(root/name, release[name])
    for name in LOCKS | BOOTSTRAP:
        require(digest(root/"src"/"deployment/l40s"/name) == release["files"][name]["sha256"],
                "kit differs from frozen source "+name)
    installed=Path(__file__).resolve().parents[1]
    require(sys.flags.isolated and Path(sys.prefix)==root/"venv" and
            installed.is_relative_to(root/"venv"),"use the isolated installed interpreter")
    wheel=kit/release["wheel"]
    with zipfile.ZipFile(wheel) as wh:
        actual={p.relative_to(installed).as_posix() for sub in ("tools","layer_streaming")
                for p in (installed/sub).rglob("*.py")}
        src=root/"src"
        expected={p.relative_to(src).as_posix() for sub in ("tools","layer_streaming")
                  for p in (src/sub).rglob("*.py")}
        payload=wheel_contract(wh, lambda key: (src/key).read_bytes(), expected, wheel.name)
        payload.update(name for name in wh.namelist() if ".dist-info/" in name and not name.endswith("/RECORD"))
        require(expected==actual and all(not (installed/s).is_symlink() and
                (installed/s).read_bytes()==wh.read(s) for s in payload),"installed wheel drift")
    stack=software(live=live)
    if live:
        for package,pin in load(kit/"dependencies.json").items():
            require(version(package)==pin["version"],"different installed dependency "+package)
    if model is None:
        return dict(version=release["src"],release=digest(kit/"release.json"),wheel=digest(wheel),software=stack)
    # Regenerate the expected bound manifest independently of the local suite.
    import tempfile
    from .l40s_suite import bind, verify
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        expected=bind(kit/"suite-sm89",release["suite_sha256"],root/"models",Path(tmp)/"bound",template=True)
        require(expected==digest(root/"suite-sm89"/"inputs.json"),"unsealed suite")
        verify(root/"suite-sm89", expected)
    pin=load(kit/"model-pins.json")[model]
    checkpoint=root/"models"/pin["name"]
    require(checkpoint.resolve()==checkpoint,"unbound checkpoint directory")
    verify_files(checkpoint,pin["files"])
    return dict(version=release["src"], release=digest(kit/"release.json"),wheel=digest(wheel),
                checkpoint=str(checkpoint),model_lock=fingerprint(pin),software=stack)


def receipt(root):
    """Export relative digests only, excluding credentials and any model artifacts."""
    allowed={".json",".jsonl",".log",".pt",".binding"}
    result={}
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(),"linked evidence")
        if path==root/"run"/"stop" and not path.stat().st_size:
            continue
        if path.name=="rendezvous":
            continue  # FileStore may survive abnormal teardown. Never reuse it.
        if path.is_file():
            require(path.suffix in allowed and path.name not in {"permit.json","site.json"},"unexpected member")
            result[path.relative_to(root).as_posix()]=dict(bytes=path.stat().st_size,sha256=digest(path))
    require(result,"empty evidence")
    return result
