"""Cross-build change gate for externally pinned, replayed T08 evidence.

Producers must verify captures (including L1) before signing a receipt. The
reviewer pins the plan, the baseline and the candidate independently. Like
the per-run review, this does not authorize deployment or performance claims.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

from .practical_device import require
from .practical_quality import PHASES, summarize
from .t07_selection import digest
from .t08_policy import VERSION, limits, row_check
from .t08_dependencies import inheritance_changes, inventory_proof

SCHEMA = "cascade.t08.regression.v1"
IDENTITY = {"model", "input", "entry", "scenario", "request", "generation",
            "phase", "trajectory", "comparison"}
BUILD = {"source", "wheel", "device", "environment", "files"}
CONTRACT = {"identity", "expect", "reference", "rows", "routes", "budget",
            "dependencies", "exact", "new", "target"}
RECEIPT = {"identity", "policy", "contract", "build", "reference", "outcome", "route",
           "issued", "delivered", "released", "eligible", "peak", "elapsed_ns",
           "rows", "capture", "evidence", "status", "run"}
ROW_FIELDS = set(("candidate hf top5_hits kl cosine bitwise ordered_top10 stable_top10 max_abs "
                  "outside first_outside vocab outside64 first_outside64 reference_sha256 "
                  "candidate_sha256 position policy phase prefix").split())
FLAGS = ("issued", "delivered", "released", "eligible")


def _fields(value, names, label):
    require(type(value) is dict and set(value) == names, "invalid fields in "+label)


def _hash(value):
    require(type(value) is str and re.fullmatch("[a-f0-9]{64}", value), "invalid digest")
    return value


def _name(value):
    require(type(value) is str and value.strip() == value and value, "empty identifier")
    return value


def _count(n):
    require(type(n) is int and n >= 0, "invalid count")
    return n


def _list(items):
    require(type(items) is list and items and len(set(map(_name, items))) == len(items),
            "empty or duplicate registration")


def _case(case):
    _fields(case, CONTRACT, "case")
    key = case["identity"]
    _fields(key, IDENTITY, "identity")
    for k, value in key.items():
        if k == "generation":
            _count(value)
        else:
            _name(value)
    _hash(key["model"])
    _hash(key["input"])
    _hash(case["reference"])
    _name(case["target"])
    _list(case["dependencies"])
    _list(case["routes"])
    _count(case["budget"])
    require(type(case["new"]) is bool and type(case["exact"]) is bool, "invalid contract")
    require(case["expect"] in ("execute", "reject") and type(case["rows"]) is list,
            "invalid expectation")
    rows = case["rows"]
    require((key["phase"] in PHASES) == bool(rows), "missing numerical obligation")
    require(key["phase"] in (*PHASES, "admission", "execution"), "unknown phase")
    require(case["expect"] != "reject" or key["phase"] == "admission", "invalid rejection scope")
    require(not case["exact"] or rows, "missing exact evidence")
    previous = -1
    for row in rows:
        _fields(row, {"position", "prefix", "reference_sha256", "vocab"}, "row plan")
        require(_count(row["vocab"]) >= 10, "invalid vocabulary")
        _hash(row["prefix"])
        _hash(row["reference_sha256"])
        require(_count(row["position"]) > previous, "unordered or duplicated position")
        previous = row["position"]


def _side(side):
    _fields(side, {"build", "cases"}, "run")
    build = side["build"]
    _fields(build, BUILD, "build")
    for k in BUILD - {"files"}:
        _hash(build[k])
    require(type(build["files"]) is dict and build["files"] and type(side["cases"]) is dict,
            "missing source map or runs")
    for path, value in build["files"].items():
        _name(path)
        _hash(value)
    return digest(build)


def _evidence(case, record, build):
    _fields(record, RECEIPT, "receipt")
    require(record["policy"] == VERSION and record["contract"] == digest(case),
            "policy or contract changed")
    require(digest(record["identity"]) == digest(case["identity"]), "foreign case")
    require(record["reference"] == case["reference"], "reference changed")
    require(record["build"] == build, "foreign build or device")
    require(record["status"] == "complete", "not completed: "+str(record["status"]))
    _hash(record["capture"])
    require(record["evidence"] == digest({k: v for k, v in record.items() if k != "evidence"}),
            "unbound capture, case or scores")
    _name(record["run"])
    _name(record["route"])
    _count(record["peak"])
    _count(record["elapsed_ns"])
    for k in FLAGS:
        require(type(record[k]) is bool, "invalid "+k)
    require(record["outcome"] in ("execute", "reject", "error"), "invalid outcome")
    require(type(record["rows"]) is list, "invalid rows")
    errors = []
    if record["outcome"] != case["expect"]:
        errors.append("unexpected_"+record["outcome"])
    if record["route"] not in case["routes"]:
        errors.append("unapproved_route")
    if not record["released"]:
        errors.append("not_released")
    if record["peak"] > case["budget"]:
        errors.append("over_budget")
    run = case["expect"] == "execute"
    for k in ("issued", "delivered", "eligible"):
        if record[k] != run:
            errors.append("wrong_"+k)
    rows = record["rows"]
    stats = None
    if record["outcome"] == case["expect"]:
        require(len(rows) == len(case["rows"]), "denominator changed")
        for rule, row in zip(case["rows"], rows):
            _fields(row, ROW_FIELDS, "row")
            row_check(row)
            if row["stable_top10"]:
                require(row["hf"] == row["candidate"] and row["top5_hits"] == 5,
                        "conflicting stable ranks")
            for field in ("outside", "outside64"):
                if row[field]:
                    require(row["first_"+field] + row[field] <= row["vocab"],
                            "element count exceeds remaining vocabulary")
            if not row["max_abs"]:
                require(not row["outside"] and not row["outside64"] and row["top5_hits"] == 5
                        and row["hf"] == row["candidate"] and row["stable_top10"]
                        and not row["kl"], "conflicting equal logits")
            if row["outside64"] or row["outside"]:
                require(row["max_abs"] >= .05, "inconsistent element evidence")
            require(type(row["position"]) is int and row["phase"] == case["identity"]["phase"]
                    and all(row[k] == rule[k] for k in rule), "prefix, reference or row changed")
        if rows:
            require(len({r["vocab"] for r in rows}) == 1, "vocabulary changed")
            stats = summarize(rows)
            outside = sum(r["outside64"] for r in rows)
            errors.extend(limits(stats, outside))
            stats.update(outside64=outside, bitwise=sum(r["bitwise"] for r in rows),
                         ordered_top10=sum(r["ordered_top10"] for r in rows),
                         stable_top10=sum(r["stable_top10"] for r in rows),
                         max_abs=max(r["max_abs"] for r in rows))
            if case["exact"] and stats["bitwise"] != len(rows):
                errors.append("non_exact")
    return dict(ok=not errors, reasons=errors, stats=stats, run=record["run"],
                evidence=record["evidence"], route=record["route"], peak=record["peak"],
                elapsed_ns=record["elapsed_ns"], receipt=digest(record))


def _read(case, value, build):
    try:
        return _evidence(case, value, build)
    except (ValueError, TypeError, KeyError, OverflowError) as error:
        return dict(ok=None, reasons=[str(error)])


def compare(plan, before, after, *, before_source=None, before_wheel=None,
            after_source=None, after_wheel=None):
    """Match by immutable registration, never by version, path or summary count."""
    for obj in (plan, before, after):
        digest(obj)
    _fields(plan, {"schema", "policy", "baseline", "cases"}, "registration")
    require(plan["schema"] == SCHEMA and plan["policy"] == VERSION, "unknown policy")
    left, right = _side(before), _side(after)
    require(plan["baseline"] == left, "unregistered baseline")
    cases = plan["cases"]
    require(type(cases) is dict and cases, "no cases")
    seen, vocabs = set(), {}
    for label, case in cases.items():
        _name(label)
        _case(case)
        key = digest(case["identity"])
        require(key not in seen, "duplicate identity "+label)
        seen.add(key)
        for row in case["rows"]:
            require(vocabs.setdefault(case["identity"]["model"], row["vocab"]) == row["vocab"],
                    "same model with different vocabulary")
    unregistered = sorted((before["cases"].keys() | after["cases"].keys()) - cases.keys())
    blocked, results = {}, {}
    # A capture addresses the original run AND the exact request/phase slice.
    # A container can be shared, never a slice. Explicit inheritance has no new capture.
    captures, derived, conflicts = {}, {}, set()
    def bind(key, item, label):
        previous, owner = derived.setdefault(key, (item, label))
        if previous != item:
            conflicts.update((owner, label))

    for side in (before, after):
        for label, value in side["cases"].items():
            if type(value) is dict and type(value.get("capture")) is str:
                captures.setdefault(value["capture"], []).append(label)
                if type(value.get("rows")) is list:
                    for row in value["rows"]:
                        if type(row) is not dict or set(row) != ROW_FIELDS:
                            continue
                        ref, out = row["reference_sha256"], row["candidate_sha256"]
                        if type(ref) is str and type(out) is str:
                            bind(ref, (row["vocab"], row["hf"]), label)
                            bind(out, (row["vocab"], row["candidate"]), label)
                            metrics = ROW_FIELDS - {"policy", "phase", "position", "prefix"}
                            bind((ref, out), {k: row[k] for k in metrics}, label)
    old, new = before["build"], after["build"]
    inventory, inheritance_issues, snapshots = {}, [], []
    if any(type(item) is dict and set(item) == {"inherit"} for item in after["cases"].values()):
        policies = []
        for key, build, src, wh in (("before", old, before_source, before_wheel),
                                    ("after", new, after_source, after_wheel)):
            audit, policy = inventory_proof(build, src, wh, snapshots=snapshots)
            inventory[key] = audit
            if not audit["verified"]:
                inheritance_issues.append(key+" inventory unverified")
            policies.append(policy)
        if not inheritance_issues and policies[0] != policies[1]:
            inheritance_issues.append("packaging rules or requirements changed")
    for label, case in cases.items():
        a, b = before["cases"].get(label), after["cases"].get(label)
        x = _read(case, a, left) if not case["new"] else None
        changed = [k for k in case["dependencies"] if k not in old["files"] or
                   old["files"][k] != new["files"].get(k)]
        issues = [k+" changed" for k in ("environment", "device") if old[k] != new[k]]
        if any(k not in new["files"] or (not case["new"] and k not in old["files"])
               for k in case["dependencies"]):
            issues.append("missing dependency")
        if case["new"] and label in before["cases"]:
            issues.append("addition shadows baseline")
        inherited = type(b) is dict and set(b) == {"inherit"}
        if inherited:
            issues.extend(inheritance_issues)
            if all(item["verified"] for item in inventory.values()):
                changed = inheritance_changes(case, old["files"], new["files"], snapshots=snapshots)
            # Inheritance carries no fresh dispatch observation. A plan with
            # multiple allowed routes cannot prove which one ran on this build.
            if (not x or x["ok"] is not True or b["inherit"] != digest(a)
                    or changed or case["routes"] != [x["route"]]):
                issues.append("unproven inheritance")
            y = x if not issues else None
        else:
            y = _read(case, b, right)
            if x and y and x.get("receipt") and y.get("receipt"):
                if x["run"] == y["run"] or x["evidence"] == y["evidence"]:
                    issues.append("reused run without inheritance")
                if x["stats"] and y["stats"] and a["rows"][0]["vocab"] != b["rows"][0]["vocab"]:
                    issues.append("vocabulary changed")
        if label in conflicts:
            issues.append("conflicting scores for identical logits")
        for record in (a, b):
            if (type(record) is dict and type(record.get("capture")) is str
                    and len(captures[record["capture"]]) > 1):
                issues.append("duplicate evidence slice")
        if issues or not y or y["ok"] is None or (x and x["ok"] is None):
            state = "missing"
        elif not y["ok"]:
            state = "regression" if x and x["ok"] else ("still_failed" if x else "new_failed")
        elif not x:
            state = "added"
        else:
            state = "kept" if x["ok"] else "fixed"
        if state not in {"kept", "fixed", "added"}:
            blocked.setdefault(case["target"], []).append(label)
        delta = {}
        if x and y and not inherited and x.get("receipt") and y.get("receipt") and not issues:
            delta = {k: y[k]-x[k] for k in ("elapsed_ns", "peak")}
        results[label] = dict(identity=case["identity"], target=case["target"], state=state,
                              changed=changed, inherited=inherited, issues=issues,
                              inheritance_accepted=inherited and state == "kept",
                              before=x, after=y, delta=delta)
    return dict(schema=SCHEMA, policy=VERSION, plan=digest(plan), before=left, after=right,
                unregistered=unregistered, blocked=blocked, cases=results, inventory=inventory,
                passed=not blocked and not unregistered, qualification=False)


def load(path, expected):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate JSON key")
        return obj
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == _hash(expected), "external digest mismatch")
    obj = json.loads(data, object_pairs_hook=unique)
    digest(obj)  # Reject non-finite numbers, including overflowing exponents.
    return obj


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("plan", "before", "after"):
        parser.add_argument("--"+name, type=Path, required=True)
        parser.add_argument("--"+name+"-sha256", required=True)
    for side in ("before", "after"):
        for kind in ("source", "wheel"):
            parser.add_argument("--"+side+"-"+kind, type=Path,
                                help="physical "+kind+" archive, required only for explicit inheritance")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        verdict = compare(*(load(getattr(args, k), getattr(args, k+"_sha256"))
                            for k in ("plan", "before", "after")),
                          before_source=args.before_source, before_wheel=args.before_wheel,
                          after_source=args.after_source, after_wheel=args.after_wheel)
    except (OSError, ValueError, TypeError, OverflowError, KeyError) as error:
        verdict = dict(passed=False, qualification=False, invalid=str(error))
    with args.output.open("x", encoding="utf8") as output:
        json.dump(verdict, output, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in verdict.items() if k != "cases"}, ensure_ascii=True))
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
