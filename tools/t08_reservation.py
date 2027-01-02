"""Joint gate for one or two explicitly approved, sequential short 8B diagnostics."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import time

from . import practical_launch, t08_campaign, t08_lease
from .practical_device import require
from .t07_selection import digest as pin
from .t08_deploy_check import anchored
from .t08_deployment import attest
from .t08_preflight import check_sequence
from .t08_protocol import MODELS, load


def permit(path, plan, expected):
    """Inspect the actual grant against the registered panel. No hardware access."""
    grant = load(path)
    t08_lease.validate_scope(grant, os.environ)
    panel = load(plan)
    require(expected == pin(panel) and grant.get("mode") == "pipeline" and type(panel) is list and panel,
            "expected a pinned T08 campaign panel")
    t08_lease.authorize(grant, path.parent, os.environ, time.time(), expected)
    for jobs in panel:
        require(jobs and jobs[-1]["topology"]["ranks"] == grant["ranks"], "unbound rank order")
        for job in jobs:
            ranks = job["topology"]["ranks"]
            require(ranks in (grant["ranks"], grant["ranks"][:1]), "unbound actor")
            t08_lease.bind_topology(dict(grant, ranks=ranks), job)
    return dict(scope="permit-only", tasks=sum(map(len, panel)), physical_checked=False, qualification=False)


def _path(name):
    require(type(name) is str and Path(name).is_absolute() and not Path(name).is_symlink()
            and Path(name).resolve() == Path(name),
            "absolute unlinked paths required")
    return Path(name).resolve()


def _inputs(spec):
    require(set(spec) == {"schema", "kit", "root", "release_sha256", "deadline", "cleanup_seconds", "studies"}
            and spec["schema"] == "cascade.t08.reservation.v1" and type(spec["studies"]) is list
            and 1 <= len(spec["studies"]) <= 2, "invalid reservation")
    root, kit = _path(spec["root"]), _path(spec["kit"])
    anchored(kit/"release.json", spec["release_sha256"])
    entries, paths, families = [], set(), set()
    for row in spec["studies"]:
        require(set(row) == {"model", "binding", "binding_sha256", "out", "pin", "plan_sha256",
                             "permit", "permit_sha256", "destination"}
                and row["model"] in MODELS and row["model"] not in families,
                "unknown, duplicate or incomplete study")
        families.add(row["model"])
        binding = _path(row["binding"])
        reg = anchored(binding, row["binding_sha256"])
        out, dest = _path(row["out"]), _path(row["destination"])
        require(out.is_dir() and dest.parent.is_dir() and not dest.exists()
                and all(out != p and dest != p and p not in out.parents and p not in dest.parents
                        and out not in p.parents and dest not in p.parents for p in paths)
                and out != dest and out not in dest.parents, "ambiguous output or existing export")
        incident = dest.with_name(dest.name + ".incident.zip")
        require(not os.path.lexists(incident) and incident != out
                and all(p != incident and incident not in p.parents and p not in incident.parents
                        for p in paths), "ambiguous incident export")
        paths.update([out, dest, incident])
        require({p.name for p in out.iterdir()} <= {".owner", "profile.json", "manifest.json", "plan.json"}
                and all(not p.is_symlink() and p.is_file() for p in out.iterdir()), "expected an unstarted plan")
        grant = _path(row["permit"])
        anchored(grant, row["permit_sha256"])
        args = argparse.Namespace(action="run", root=root, kit=kit, out=out, profile=binding.parent/"profile.json",
                                  permit=grant, checkpoint=_path(reg["kit"]["checkpoint"]), pin=row["pin"],
                                  destination=dest, selection=None, approval=None, registry=None, stop_after=None,
                                  interrupt_after_actor=None)
        entries.append((args, row, reg))
    return entries


def _pending(args, row, reg):
    profile, panel, grant = t08_campaign.study(args, preflight_only=True)
    require(pin(panel) == row["plan_sha256"] and grant["plan_sha256"] == pin(panel)
            and pin(profile) == reg["profile"] and profile["model"] == row["model"]
            and reg["model"] == pin(load(args.out/"manifest.json")), "registration or panel drift")
    require(profile["scope"] == "diagnostic" and not profile.get("archive") and not profile.get("large")
            and not profile.get("performance") and not profile["joint"] and profile["max_inflight"] == 1
            and profile["arm"] == "A" and not profile["fusions"] and profile["depth"] == 0
            and not profile.get("resident_prefix_layers") and not profile.get("resident_layer_ids")
            and len(profile["layer_counts"]) == 1 and not profile["topology"]["local"]
            and len(panel) == len(profile["cases"]) == 1
            and [(job["actor"], job["role"]) for job in panel[0]] ==
            [("hf", "teacher-ordinary"), ("single", "teacher-ordinary"), ("single", "free-ordinary")],
            "not a first short single-rank study")
    item = reg["item"]
    require(len(item["labels"]) >= 2 and profile["cases"][0]["requests"] == [
        dict(id=item["key"], prompt_ids=item["prompt"], forced_ids=item["labels"][:-1])]
        and profile["reference_bytes"] == reg["budget"]["hf_gpu_requested"], "quality input or budget drift")
    checked = attest(args.root, args.kit, row["model"], live=True)
    require(pin(checked) == pin(reg["kit"]) and Path(checked["checkpoint"]) == args.checkpoint,
            "unbound model installation")
    return args, profile, panel, grant


def _check_files(spec, entries):
    anchored(entries[0][0].kit/"release.json", spec["release_sha256"])
    for args, row, _ in entries:
        anchored(args.permit, row["permit_sha256"])
        anchored(Path(row["binding"]), row["binding_sha256"])
        require(pin(load(args.out/"plan.json")) == row["plan_sha256"], "campaign plan changed")


def _dispatch(groups, spec, check):
    # Each actor still goes through campaign.check_group, lease supervision,
    # the complete inventory, live host and post-binding resource checks.
    for i, (args, _, panel, grant) in enumerate(groups):
        remaining = list(panel[0])

        def before_actor(job, actual):
            check()
            require(remaining and pin(job) == pin(remaining[0]) and pin(actual) == pin(grant),
                    "campaign changed since joint preflight")
            end = time.time() + t08_lease.EXIT_RESERVE
            for _, _, pending, approved in groups[i:]:
                jobs = remaining if approved is grant else pending[0]
                end += sum(j["seconds"] for j in jobs) + spec["cleanup_seconds"]
                require(end < min(spec["deadline"], approved["authorization"]["expires_at"]),
                        "insufficient remaining reservation")
            remaining.pop(0)

        args._reservation_check = before_actor
        for action in ("run", "review", "export"):
            check()
            args.action = action
            t08_campaign.study(args)
            require(not remaining, "incomplete registration")


def _link_probe(parent, *, check_lock):
    """Probe the actual target directory. Never link across two volumes."""
    import fcntl
    import tempfile
    from uuid import uuid4

    with tempfile.NamedTemporaryFile(dir=parent, prefix=".probe-", delete=False) as stream:
        src = Path(stream.name)
        try:
            stream.write(b"probe")
            stream.flush()
            os.fsync(stream.fileno())
            if check_lock:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with src.open("r+b") as other:
                    try:
                        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        pass
                    else:
                        raise ValueError("concurrent work locks allowed")
            dst = parent / (".probe-link-" + uuid4().hex)
            os.link(src, dst)
            try:
                require(src.samefile(dst) and dst.read_bytes() == b"probe", "bad hard link")
                try:
                    os.link(src, dst)
                except FileExistsError:
                    pass
                else:
                    raise ValueError("exclusive link failed")
            finally:
                dst.unlink()
            require(not os.path.lexists(dst), "link cleanup failed")
        finally:
            src.unlink()
    require(not os.path.lexists(src), "temporary cleanup failed")
    return parent.stat().st_dev


def probe_storage(args):
    """Success and incident are alternative exports, staged beside each other."""
    from .t08_actors import narrowed_file
    out, dest = args.out, args.destination
    failure = dest.with_name(dest.name + ".incident.zip")
    for path in (out, args.permit, dest, failure):
        require(path.is_absolute() and not path.is_symlink() and path.resolve() == path,
                "linked or nonphysical staging path")
    require(not os.path.lexists(dest) and not os.path.lexists(failure), "existing export")
    with narrowed_file(args.permit.parent, {}) as probe:
        require(load(probe) == {}, "unreadable temporary scope")
    return dict(permit_volume=args.permit.parent.stat().st_dev,
                work_volume=_link_probe(out, check_lock=True),
                export_volume=_link_probe(dest.parent, check_lock=False),
                incident_volume=_link_probe(failure.parent, check_lock=False),
                incident_destination=str(failure))


def gate(spec, entries, *, execute):
    groups = [_pending(*entry) for entry in entries]
    def check():
        _check_files(spec, entries)
    check()
    report = check_sequence(groups, cleanup_seconds=spec["cleanup_seconds"], now=time.time(),
                            deadline=spec["deadline"])
    report["storage"] = [probe_storage(args) for args, _, _, _ in groups]
    check()
    # First physical observation only AFTER checking every task and approval.
    devices, readings = practical_launch.sample()
    for _, _, _, grant in groups:
        t08_lease.check_sample(grant, devices, readings)
    report.update(physical_checked=True, scope="short-reservation-preflight")
    print(json.dumps(report), flush=True)
    if execute:
        _dispatch(groups, spec, check)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cmds = cli.add_subparsers(dest="command", required=True)
    inspect = cmds.add_parser("permit", allow_abbrev=False)
    for name in ("permit", "plan"):
        inspect.add_argument("--"+name, type=Path, required=True)
    inspect.add_argument("--plan-sha256", required=True)
    for name in ("preflight", "run"):
        cmd = cmds.add_parser(name, allow_abbrev=False)
        cmd.add_argument("--reservation", type=Path, required=True)
        cmd.add_argument("--sha256", required=True)
    args = cli.parse_args()
    if args.command == "permit":
        print(json.dumps(permit(args.permit, args.plan, args.plan_sha256)))
        return
    spec = anchored(args.reservation, args.sha256)
    entries = _inputs(spec)
    with ExitStack() as stack:
        for out in sorted(a.out for a, _, _ in entries):
            stack.enter_context(t08_campaign.lock(out))
        gate(spec, entries, execute=args.command == "run")


if __name__ == "__main__":
    main()
