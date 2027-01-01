"""Read-only T08 deployment audit. A candidate gap report always exits nonzero."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from .practical_device import require
from .practical_launch import digest
from .t08_deployment import BOOTSTRAP, LOCKS, attest, release_members, verify_files, wheel_contract, wheel_name
from .t08_protocol import load


def anchored(path, expected):
    require(not path.is_symlink() and digest(path) == expected, "untrusted "+path.name)
    return load(path)


def dependencies(kit):
    pins = load(kit/"dependencies.json")
    require(pins and len(pins) == len({p["filename"] for p in pins.values()}), "dependency inventory")
    expected = set()
    for name, item in pins.items():
        require(re.fullmatch(r"[\w.+-]+\.whl", item["filename"]) and item["url"].startswith("https://")
                and item["filename"].lower().replace("_", "-").startswith(
                    (name+"-"+item["version"]+"-").lower().replace("_", "-"))
                and re.fullmatch("[0-9a-f]{64}", item["sha256"])
                and type(item["bytes"]) is int and item["bytes"] > 0, "invalid dependency "+name)
        expected.add(name+"=="+item["version"]+" --hash=sha256:"+item["sha256"])
    actual = (kit/"requirements.lock").read_text(encoding="utf8").splitlines()
    require(len(actual) == len(expected) and set(actual) == expected, "inconsistent dependency lock")
    return pins


def candidate(kit, expected):
    """Read only a pinned development candidate and its sibling source snapshot."""
    info = anchored(kit/"candidate.json", expected)
    wheel = wheel_name(info)
    require(info["qualification"] is False and info["status"] == "UNCOMMITTED_NOT_FROZEN"
            and all(re.fullmatch("[0-9a-f]{40}", info[k]) for k in ("base", "tree"))
            and type(info["count"]) is type(info["python_files"]) is int
            and set(info["files"]) == LOCKS | {wheel}, "unexpected candidate contract")
    verify_files(kit, info["files"])
    deps = dependencies(kit)
    src = kit.parent
    inventory = anchored(src/"content.json", info["content"])
    require(digest(src/"source.zip") == info["snapshot"] and digest(src/"changes.patch") == info["patch"],
            "wrong candidate source or patch")
    with ZipFile(src/"source.zip") as z, ZipFile(kit/wheel) as wh:
        require(len(z.namelist()) == len(inventory) == info["count"] and set(z.namelist()) == set(inventory)
                and len(wh.namelist()) == len(set(wh.namelist())), "candidate file inventory")
        for key, pin in inventory.items():
            data = z.read(key)
            require(type(pin["bytes"]) is int and len(data)==pin["bytes"]
                    and hashlib.sha256(data).hexdigest()==pin["sha256"],
                    "changed source "+key)
        for key in LOCKS:
            require((kit/key).read_bytes() == z.read("deployment/l40s/"+key), "different source lock "+key)
        modules = ("tools/", "layer_streaming/")
        code = {n for n in inventory if n.startswith(modules) and n.endswith(".py")}
        require(len(code) == info["python_files"], "incorrect module count")
        wheel_contract(wh, z.read, code, wheel)
        source_only = sorted(name for name in BOOTSTRAP if "deployment/l40s/"+name in inventory)
    require(digest(kit/"candidate.json") == expected, "candidate changed")
    required = BOOTSTRAP | {"release.json", "source.bundle"}
    return dict(scope="candidate", qualification=False, deployment_ready=False, candidate_sha256=expected,
                base=info["base"], tree=info["tree"], snapshot=info["snapshot"], wheel=info["files"][wheel],
                checked_files=sorted(info["files"]), python_files=len(code), dependency_pins=len(deps),
                bootstrap_in_snapshot=source_only, missing=sorted(n for n in required if not (kit/n).is_file()),
                suite_files_present=sum(p.is_file() for p in (kit/"suite-sm89").rglob("*")), suite_required=110,
                not_proven=["trusted release", "source.bundle", "clean src and c8", "offline wheelhouse",
                            "installed.json", "isolated released installation", "bound suite", "models", "lease"])


def source_bundle(root, kit, release):
    # Neither checkout proves that the transported bundle can supply both trees.
    # C8 may be an ancestor of an advertised head. No worktree or ref is created.
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        git = ["git", "--no-optional-locks", "-C", tmp]
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        subprocess.run([*git, "init", "-q", "--bare"], check=True, env=env)
        for command in ("verify", "unbundle"):
            subprocess.run([*git, "bundle", command, kit/"source.bundle"], check=True,
                           capture_output=True, env=env)
        for name in ("src", "c8"):
            commit, tree = release[name]
            actual = subprocess.check_output([*git, "rev-parse", "--verify", commit+"^{tree}"], text=True, env=env)
            require(actual.strip() == tree, "bundle tree differs from checkout "+name)


def offline(root, kit, expected):
    """Verify a provisioned offline install. No discovery, downloads, edits or grant."""
    from .l40s_suite import verify
    from .t08_study import software
    root, kit = root.resolve(strict=True), kit.resolve(strict=True)
    anchored(kit/"release.json", expected)
    release = release_members(kit)
    verify(kit/"suite-sm89", release["suite_sha256"])
    deps = dependencies(kit)
    verify_files(root/"wheelhouse", {p["filename"]: p for p in deps.values()})
    checked = attest(root, kit, None, live=True)
    require(checked["release"] == expected == software(argparse.Namespace(kit=kit))["release"],
            "installation release changed")
    source_bundle(root, kit, release)
    anchored(kit/"release.json", expected)
    return dict(scope="offline-install", qualification=False, release_sha256=expected,
                src=release["src"], c8=release["c8"], wheel=checked["wheel"], files=len(release["files"]),
                dependency_pins=len(deps), not_proven=["models and tokenizer", "bound suite", "lease", "live host"])


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--kit", required=True, type=Path)
    pins = cli.add_mutually_exclusive_group(required=True)
    pins.add_argument("--candidate-sha256")
    pins.add_argument("--release-sha256")
    args = cli.parse_args()
    if args.candidate_sha256 is not None:
        print(json.dumps(candidate(args.kit, args.candidate_sha256)))
        return 2
    require(args.root is not None, "missing installation root")
    print(json.dumps(offline(args.root, args.kit, args.release_sha256)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
